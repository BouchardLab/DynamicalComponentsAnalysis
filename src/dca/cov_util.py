import numpy as np
import scipy as sp
import torch
from functools import lru_cache
from typing import NamedTuple, Optional, Tuple, Union
from numpy.lib.stride_tricks import as_strided

from sklearn.utils.extmath import randomized_svd
from sklearn.utils import check_random_state


def form_lag_matrix(X, T, stride=1, stride_tricks=True, rng=None, writeable=False):
    """Form the data matrix with `T` lags.

    Parameters
    ----------
    X : ndarray (n_time, N)
        Timeseries with no lags.
    T : int
        Number of lags.
    stride : int or float
        If stride is an `int`, it defines the stride between lagged samples used
        to estimate the cross covariance matrix. Setting stride > 1 can speed up the
        calculation, but may lead to a loss in accuracy. Setting stride to a `float`
        greater than 0 and less than 1 will random subselect samples.
    rng : NumPy random state
        Only used if `stride` is a float.
    stride_tricks : bool
        Whether to use numpy stride tricks to form the lagged matrix or create
        a new array. Using numpy stride tricks can can lower memory usage, especially for
        large `T`. If `False`, a new array is created.
    writeable : bool
        For testing. You should not need to set this to True. This function uses stride tricks
        to form the lag matrix which means writing to the array will have confusing behavior.
        If `stride_tricks` is `False`, this flag does nothing.

    Returns
    -------
    X_with_lags : ndarray (n_lagged_time, N * T)
        Timeseries with lags.
    """
    return _form_lag_matrix(X, T, stride, stride_tricks, rng, writeable)


def _form_lag_matrix(X, T, stride=1, stride_tricks=True, rng=None, writeable=False,
                     *, return_starts=False):
    if not isinstance(stride, int) or stride < 1:
        if not isinstance(stride, float) or stride <= 0. or stride >= 1.:
            raise ValueError('stride should be an int and greater than or equal to 1 or a float ' +
                             'between 0 and 1.')
    N = X.shape[1]
    frac = None
    if isinstance(stride, float):
        frac = stride
        stride = 1
    n_lagged_samples = (len(X) - T) // stride + 1
    if n_lagged_samples < 1:
        raise ValueError('T is too long for a timeseries of length {}.'.format(len(X)))
    if stride_tricks:
        X = np.asarray(X, dtype=float, order='C')
        shape = (n_lagged_samples, N * T)
        strides = (X.strides[0] * stride,) + (X.strides[-1],)
        X_with_lags = as_strided(X, shape=shape, strides=strides, writeable=writeable)
    else:
        X_with_lags = np.zeros((n_lagged_samples, T * N))
        for i in range(n_lagged_samples):
            X_with_lags[i, :] = X[i * stride:i * stride + T, :].flatten()
    if frac is not None:
        rng = check_random_state(rng)
        idxs = np.sort(rng.choice(n_lagged_samples, size=int(np.ceil(n_lagged_samples * frac)),
                                  replace=False))
        X_with_lags = X_with_lags[idxs]
    if return_starts:
        starts = idxs if frac is not None else np.arange(n_lagged_samples) * stride
        return X_with_lags, starts

    return X_with_lags


def _min_eigenvalue(cov):
    return sp.linalg.eigvalsh(cov, subset_by_index=(0, 0))[0]


def offset_spectrum(cov, floor=1e-6):
    """Shift all eigenvalues equally, just enough to bring the smallest up to the floor."""
    cov.flat[::len(cov) + 1] += max(0., floor - _min_eigenvalue(cov))


def _clip_factor(cov, floor):
    """Return F such that adding F @ F.T raises eigenvalues below the floor to it."""
    values, vectors = sp.linalg.eigh(cov, subset_by_value=(-np.inf, floor))
    return vectors * np.sqrt(np.maximum(floor - values, 0.))


def clip_spectrum_and_toeplitz(cov, T, N, floor=1e-6):
    """Find a block-Toeplitz covariance with all eigenvalues at or above the floor."""
    if _min_eigenvalue(cov) >= floor:
        return cov

    scale = max(np.linalg.norm(cov), floor)
    tol = 1e-7 * scale
    rounding = 10 * np.finfo(float).eps * scale
    previous, correction = cov, np.zeros_like(cov)
    iterate, dual = previous, correction
    age = 0
    for _ in range(3000):
        # The second Dykstra correction is orthogonal to the Toeplitz subspace.
        shifted = iterate - dual
        # Floor negative and small eigenvalues before imposing Toeplitz structure again.
        factor = _clip_factor(shifted, floor)
        updated_correction = factor @ factor.T
        shifted += updated_correction
        updated = toeplitzify(shifted, T, N)
        if (np.linalg.norm(updated - previous) <= tol
                and np.linalg.norm(updated - shifted) <= tol):
            deficit = _clip_factor(updated, floor + rounding)
            if not deficit.shape[1]:
                return updated
            # Summing all zero-padded shifts of the PSD deficit preserves Toeplitz
            # structure and includes the unshifted repair. Stay within the convergence tolerance.
            lags = calc_cross_cov_mats_from_cov(deficit @ deficit.T, T, N)
            repair = calc_cov_from_cross_cov_mats(lags * np.arange(T, 0, -1)[:, None, None])
            if np.linalg.norm(repair) <= tol:
                return updated + repair

        # Accelerate the dual projected-gradient iteration and restart on overshoot.
        step = updated_correction - correction
        if np.vdot(dual - updated_correction, step) > 0:
            age = 0
        momentum = age / (age + 3)
        iterate = updated + momentum * (updated - previous)
        dual = updated_correction + momentum * step
        previous, correction = updated, updated_correction
        age += 1
    raise RuntimeError('Toeplitz spectrum repair did not converge; try clip_spectrum.')


def _mask_covariance(lags, mask, ridge):
    if mask == 'none':
        return lags
    T, N, _ = lags.shape
    diag = np.arange(N)
    if mask == 'emergence':
        return lags * np.eye(N)
    if mask != 'cross_only':
        raise ValueError('covariance_mask must be none, emergence, or cross_only.')
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('cross_only_lambda must be finite and nonnegative.')
    if T == 1 or N == 1:
        lags = lags.copy()
        lags[1:, diag, diag] = 0
        return lags
    # Bartlett weighting makes the spectrum of the unregularized sample covariance PSD.
    weights = 1 - np.arange(T) / T
    weighted = lags * weights[:, None, None]
    n_fft = sp.fft.next_fast_len(4 * T)
    sequence = np.zeros((n_fft, N, N))
    sequence[:T] = weighted
    sequence[1 - T:] = weighted[:0:-1].transpose(0, 2, 1)
    spectrum = np.fft.rfft(sequence, axis=0)
    eigenvalues, vectors = np.linalg.eigh(spectrum)
    power = spectrum.diagonal(axis1=1, axis2=2).real
    # Scale the ridge by mean spectral power. Increase it if the spectrum is indefinite.
    minimum = np.finfo(float).eps * np.maximum(np.max(abs(eigenvalues), axis=1), 1.) * N
    penalty = np.maximum(ridge * power.mean(axis=1), minimum - eigenvalues[:, 0])
    # The Schur complement gives the auto-spectrum predicted by the other features.
    # The diagonal of one inverse yields all these predictions at each frequency.
    inverse_diag = np.einsum('fij,fj->fi', abs(vectors) ** 2,
                             1 / (eigenvalues + penalty[:, None]))
    shared = np.maximum(power + penalty[:, None] - 1 / inverse_diag, 0.)
    lags = lags.copy()
    lags[1:, diag, diag] = np.fft.irfft(shared, n=n_fft, axis=0)[1:T] / weights[1:, None]
    return lags


def toeplitzify(cov, T, N, symmetrize=True):
    """Make a matrix block-Toeplitz by averaging along the block diagonal.

    Parameters
    ----------
    cov : ndarray (T*N, T*N)
        Covariance matrix to make block toeplitz.
    T : int
        Number of blocks.
    N : int
        Number of features per block.
    symmetrize : bool
        Whether to ensure that the whole matrix is symmetric.
        Optional (default=True).

    Returns
    -------
    cov_toep : ndarray (T*N, T*N)
        Toeplitzified matrix.
    """
    cov_toep = np.empty((T * N, T * N))
    blocks = cov.reshape(T, N, T, N).transpose(0, 2, 1, 3)
    result = cov_toep.reshape(T, N, T, N).transpose(0, 2, 1, 3)
    for lag in range(T):
        i = np.arange(T - lag)
        avg_lower = blocks[i + lag, i].mean(axis=0, dtype=float)
        avg_upper = blocks[i, i + lag].mean(axis=0, dtype=float)
        if symmetrize:
            avg_lower = 0.5 * (avg_lower + avg_upper.T)
            avg_upper = avg_lower.T
        result[i + lag, i] = avg_lower
        result[i, i + lag] = avg_upper
    return cov_toep


def calc_chunked_cov(X, T, stride, chunks, cov_est=None, rng=None, stride_tricks=True):
    """Calculate an unormalized (by sample count) lagged covariance matrix
    in chunks to save memory.

    Parameters
    ----------
    X : np.ndarray, shape (# time-steps, N)
        The N-dimensional time series data from which the cross-covariance
        matrices are computed.
    T : int
        The number of time lags.
    stride : int
        The number of time-points to skip between samples.
    chunks : int
        Number of chunks to break the data into when calculating the lagged cross
        covariance. More chunks will mean less memory used
    cov_est : ndarray
        Current estimate of unnormalized cov_est to be added to.

    Return
    ------
    cov_est : ndarray
        Current covariance estimate.
    n_samples
        How many samples were used.
    """
    if cov_est is None:
        cov_est = 0.
    n_samples = 0
    if X.shape[0] < T * chunks:
        raise ValueError('Time series is too short to chunk for cov estimation.')
    ends = np.linspace(0, X.shape[0], chunks + 1, dtype=int)[1:]
    start = 0
    for chunk in range(chunks):
        X_with_lags = form_lag_matrix(X[start:ends[chunk]], T, stride=stride,
                                      rng=rng, stride_tricks=stride_tricks)
        start = ends[chunk] - T + 1
        ni_samples = X_with_lags.shape[0]
        cov_est += np.dot(X_with_lags.T, X_with_lags)
        n_samples += ni_samples
    return cov_est, n_samples


def calc_cross_cov_mats_from_data(X, T, mean=None, chunks=None, stride=1,
                                  rng=None, regularization=None, reg_ops=None,
                                  stride_tricks=True, logger=None, method='toeplitzify', *,
                                  spectrum_repair='clip_spectrum_and_toeplitz', clip_floor=1e-6):
    """Compute the N-by-N cross-covariance matrix, where N is the data dimensionality,
    for each time lag up to T-1.

    Use :func:`estimate_covariance` to support non-Toeplitz estimates.

    Parameters
    ----------
    X : np.ndarray, shape (# time-steps, N)
        The N-dimensional time series data from which the cross-covariance
        matrices are computed.
    T : int
        The number of time lags.
    chunks : int
        Number of chunks to break the data into when calculating the lagged cross
        covariance. More chunks will mean less memory used
    stride : int or float
        If stride is an `int`, it defines the stride between lagged samples used
        to estimate the cross covariance matrix. Setting stride > 1 can speed up the
        calculation, but may lead to a loss in accuracy. Setting stride to a `float`
        greater than 0 and less than 1 will random subselect samples.
    rng : NumPy random state
        Only used if `stride` is a float.
    regularization : string
        Regularization method for computing the spatiotemporal covariance matrix.
    reg_ops : dict
        Paramters for regularization.
    stride_tricks : bool
        Whether to use numpy stride tricks in form_lag_matrix. True will use less
        memory for large T.
    logger : logger
        Logger.
    method : str
        'ML' for EM-based maximum likelihood block toeplitz estimation, 'toeplitzify' for naive
        block averaging.
    spectrum_repair : {'clip_spectrum_and_toeplitz', 'offset_spectrum'}
        Repair must preserve block-Toeplitz structure for a result stored as lag blocks.
    clip_floor : float or callable
        Positive eigenvalue floor. Pass a function of the lag-zero covariance matrix
        to set the floor from its spectrum.

    Returns
    -------
    cross_cov_mats : np.ndarray, shape (T, N, N), float
        Cross-covariance matrices. cross_cov_mats[dt] is the cross-covariance between
        X(t) and X(t+dt), where X(t) is an N-dimensional vector.
    """
    if spectrum_repair == 'clip_spectrum':
        raise ValueError('Use estimate_covariance for clip_spectrum, which can produce a non-Toeplitz result.')
    return estimate_covariance(
        X, T, mean=mean, chunks=chunks, stride=stride, rng=rng,
        regularization=regularization, reg_ops=reg_ops, stride_tricks=stride_tricks,
        method=method, spectrum_repair=spectrum_repair, clip_floor=clip_floor).lag_blocks


def estimate_covariance(X, T, *, mean=None, chunks=None, stride=1, rng=None,
                        regularization=None, reg_ops=None, stride_tricks=True,
                        method='toeplitzify', kron_params=None, covariance_mask='none',
                        cross_only_lambda=0.1, spectrum_repair='clip_spectrum',
                        clip_floor=1e-6):
    """Estimate the covariance of windows of ``T`` bins from a series or separate trials.

    Center all time bins using ``mean``, or the pooled feature mean if omitted,
    before forming lag windows.

    ``T`` is the full window length (``2 * model.T`` for DCA). With
    ``regularization='kron'``, pass fitted ``kron_params`` to reuse them. Otherwise
    the estimator tunes them on ``X``, centering each fold at its training mean
    unless ``mean`` was supplied. The covariance mask is applied before
    spectrum repair. To set ``clip_floor`` from the spectrum of the lag-zero
    covariance matrix, pass a function that takes that matrix and returns a
    positive scalar.

    Returns a :class:`CovarianceEstimate`. The default ``'clip_spectrum'`` can
    yield a non-Toeplitz result. Use ``.to_dense()`` for the full covariance or
    ``.to_dense(proj)`` to materialize it in a projected space.

    Parameters
    ----------
    X : ndarray or list of ndarrays
        A (time, features) series, or separate trials as a list of 2-D arrays or
        a 3-D array. Lag windows stay within each trial.
    T : int
        Full window length in bins. Every series must be longer than ``T``.
    mean : ndarray, shape (1, N), optional
        Mean subtracted from every bin. Default is the pooled feature mean.
    chunks : int, optional
        Average covariances over this many chunks of each series to save memory.
        Not available with regularization.
    stride : int or float
        Stride between lagged samples, or a fraction in (0, 1) of samples to
        select at random.
    rng : numpy.random.RandomState, optional
        Random state for a fractional stride.
    regularization : None or 'kron'
        Kronecker (rank, taper, shrinkage) regularization of the window covariance.
    reg_ops : dict, optional
        Regularization options. ``num_folds`` sets the cross-validation folds
        used to tune ``kron_params`` (default 5).
    stride_tricks : bool
        Form lag windows as strided views rather than copies.
    method : {'toeplitzify', 'ML'}
        Average lag blocks ('toeplitzify') or fit a maximum likelihood block-Toeplitz
        covariance ('ML'). Only used without regularization.
    kron_params : tuple of (int, float, float), optional
        Fitted ``(rank, taper, shrinkage)`` to reuse instead of tuning on ``X``.
    covariance_mask : {'none', 'emergence', 'cross_only'}
        Keep the full lag blocks, keep only each feature's own autocovariance, or
        replace lagged autocovariance with the part other features predict.
    cross_only_lambda : float
        Ridge scale for the ``'cross_only'`` mask, relative to the mean spectral
        power at each frequency.
    spectrum_repair : {'clip_spectrum', 'clip_spectrum_and_toeplitz', 'offset_spectrum'}
        How to make the window covariance positive definite.
    clip_floor : float or callable
        Positive eigenvalue floor, or a function of the lag-zero covariance that
        returns one.

    Returns
    -------
    estimate : CovarianceEstimate
        Lag blocks of shape (T, N, N), an optional low-rank correction, and the
        Kronecker parameters used.
    """
    reg_ops = {} if reg_ops is None else reg_ops
    if chunks is not None and regularization is not None:
        raise ValueError('Kronecker regularization requires unchunked lag windows.')

    trialized = isinstance(X, list) or X.ndim == 3
    series = X if trialized else [X]
    if any(len(trial) <= T for trial in series):
        raise ValueError('T must be shorter than the shortest time series '
                         '(use 2 * model.T as the window length for DCA).')
    tune_mean = regularization == 'kron' and kron_params is None and mean is None
    if mean is None:
        mean = (np.concatenate(X) if trialized else X).mean(axis=0, keepdims=True)
    N = series[0].shape[-1]
    lag_options = dict(stride=stride, stride_tricks=stride_tricks, rng=rng)

    segment_lengths = None
    window_starts = None
    if chunks is None and (not trialized or regularization == 'kron'):
        if tune_mean:
            windows, starts = zip(*(_form_lag_matrix(trial, T, **lag_options, return_starts=True)
                                    for trial in series))
            segment_lengths = [len(block) for block in windows]
            X_with_lags = np.concatenate(windows) if trialized else windows[0]
            offsets = np.cumsum([0] + [len(trial) for trial in series[:-1]])
            window_starts = np.concatenate([start + offset for start, offset in zip(starts, offsets)])
            centered = X_with_lags - np.tile(mean, T)
        elif trialized:
            windows = [form_lag_matrix(trial - mean, T, **lag_options) for trial in series]
            segment_lengths = [len(block) for block in windows]
            X_with_lags = centered = np.concatenate(windows)
        else:
            X_with_lags = centered = form_lag_matrix(X - mean, T, **lag_options)
        cov_est = np.dot(centered.T, centered) / (len(centered) - 1.)
    else:
        # Pool second moments around the common mean without stacking lag windows.
        cov_est = np.zeros((N * T, N * T))
        n_samples = 0
        for trial in series:
            if chunks is None:
                windows = form_lag_matrix(trial - mean, T, **lag_options)
                cov_est += np.dot(windows.T, windows)
                n_samples += len(windows)
            else:
                cov_est, count = calc_chunked_cov(trial - mean, T, chunks=chunks,
                                                  cov_est=cov_est, **lag_options)
                n_samples += count
        cov_est /= n_samples - 1.

    if regularization is None:
        if method == 'ML':
            cov_est = block_toeplitz_covariance(X=None, S_X=cov_est, T=T)
        elif method != 'toeplitzify':
            raise ValueError('`method` should be "toeplitzify" or "ML".')
    elif regularization == 'kron':
        if kron_params is None:
            r_vals = np.arange(1, min(2 * T, N**2 + 1))
            sigma_vals = np.concatenate([np.linspace(1, 4 * T + 1, 10), [100. * T]])
            alpha_vals = np.concatenate([[0.], np.logspace(-2, -1, 10)])
            _, (ri, si, ai) = cv_toeplitz(X_with_lags, T, N, r_vals, sigma_vals, alpha_vals,
                                         num_folds=reg_ops.get('num_folds', 5),
                                         segment_lengths=segment_lengths,
                                         window_starts=window_starts, mean=None if tune_mean else 0.)
            kron_params = (r_vals[ri], sigma_vals[si], alpha_vals[ai])
        cov_est = toeplitz_reg_taper_shrink(cov_est, T, N, *kron_params)
    else:
        raise ValueError('regularization must be None or kron.')

    # Extracting lag blocks already performs the block-Toeplitz averaging.
    lags = calc_cross_cov_mats_from_cov(cov_est, T, N)
    floor = clip_floor(lags[0]) if callable(clip_floor) else clip_floor
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError('clip_floor must be finite and positive.')
    lags = _mask_covariance(lags, covariance_mask, cross_only_lambda)
    cov_est = calc_cov_from_cross_cov_mats(lags)
    # The estimate can have negative eigenvalues. Enforce a positive eigenvalue floor
    # to make the full window covariance positive semidefinite before projection.
    factor = None
    if spectrum_repair == 'clip_spectrum':
        clipped = _clip_factor(cov_est, floor)
        if clipped.shape[1]:
            factor = clipped.reshape(T, N, -1)
    elif spectrum_repair == 'offset_spectrum':
        offset_spectrum(cov_est, floor)
        lags[0] = cov_est[:N, :N]
    elif spectrum_repair == 'clip_spectrum_and_toeplitz':
        repaired = clip_spectrum_and_toeplitz(cov_est, T, N, floor)
        if repaired is not cov_est:
            lags = repaired[:, :N].reshape(T, N, N).copy()
    else:
        raise ValueError('Unknown spectrum_repair: {!r}'.format(spectrum_repair))
    return CovarianceEstimate(lags, factor, kron_params)


def null_covariances(X, estimator, *, null, seed, draw_indices):
    """Yield (draw_index, estimate) for separately seeded null draws of one split.

    X is an array of time by feature, an array of equal-length trials, or a
    list of trial arrays. The estimator takes a surrogate in the same layout.
    The shuffle presets permute bins across the split and restore its trial
    boundaries before estimating lags. 'shuffle' uses one permutation for
    all features and 'feature_shuffle' uses an independent one per feature.
    A custom null takes (X, rng) and returns a surrogate of the same layout.
    Each draw uses a NumPy Generator seeded with (seed, draw_index).

    Parameters
    ----------
    X : ndarray or list of ndarrays
        The split's samples: a (time, features) series, a 3-D array of trials, or
        a list of 2-D trials.
    estimator : callable
        Maps a surrogate, in the layout of ``X``, to a covariance estimate.
    null : {'shuffle', 'feature_shuffle'} or callable
        A preset, or ``null(X, rng)`` returning a surrogate of the same layout.
    seed : int
        Base seed of the null stream.
    draw_indices : iterable of int
        The draws to produce, in the order to yield them.

    Yields
    ------
    draw_index : int
        The index of the draw.
    estimate
        ``estimator`` applied to that draw's surrogate.
    """
    if not callable(null) and null not in ('shuffle', 'feature_shuffle'):
        raise ValueError("null must be 'shuffle', 'feature_shuffle', or a callable.")
    if callable(null):
        draw = lambda rng: null(X, rng)
    else:
        ragged = isinstance(X, list)
        flat = np.concatenate(X) if ragged else X.reshape(-1, X.shape[-1])
        boundaries = np.cumsum([len(trial) for trial in X])[:-1] if ragged else None

        def draw(rng):
            sample = (flat[rng.permutation(len(flat))] if null == 'shuffle'
                      else np.column_stack([rng.permutation(feature) for feature in flat.T]))
            return np.split(sample, boundaries) if ragged else sample.reshape(X.shape)

    for j in draw_indices:
        yield j, estimator(draw(np.random.default_rng([seed, j])))


def calc_cross_cov_mats_from_cov(cov, T, N):
    """Calculates T N-by-N cross-covariance matrices given
    a N*T-by-N*T spatiotemporal covariance matrix by
    averaging over off-diagonal cross-covariance blocks with
    constant `|t1-t2|`.
    Parameters
    ----------
    N : int
        Numbner of spatial dimensions.
    T: int
        Number of time-lags.
    cov : ndarray or torch.Tensor, shape (N*T, N*T)
        Spatiotemporal covariance matrix.
    Returns
    -------
    cross_cov_mats : ndarray or torch.Tensor, shape (T, N, N)
        Cross-covariance matrices. Floating-point tensors keep their dtype and device.
    """

    if isinstance(cov, torch.Tensor):
        dtype = cov.dtype if cov.is_floating_point() or cov.is_complex() else torch.get_default_dtype()
        cross_cov_mats = cov.new_empty((T, N, N), dtype=dtype)
        time = torch.arange(T, device=cov.device)
    else:
        dtype = float
        cross_cov_mats = np.empty((T, N, N), dtype=dtype)
        time = np.arange(T)

    blocks = cov.reshape(T, N, T, N).swapaxes(1, 2)
    for lag in range(T):
        i = time[:T - lag]
        lower = blocks[i + lag, i].mean(axis=0, dtype=dtype)
        upper = blocks[i, i + lag].mean(axis=0, dtype=dtype)
        cross_cov_mats[lag] = 0.5 * (lower + upper.T)
    return cross_cov_mats


def calc_cov_from_cross_cov_mats(cross_cov_mats):
    """Calculates the N*T-by-N*T spatiotemporal covariance matrix based on
    T N-by-N cross-covariance matrices.

    Parameters
    ----------
    cross_cov_mats : ndarray or torch.Tensor, shape (T, N, N)
        Cross-covariance matrices: cross_cov_mats[dt] is the
        cross-covariance between X(t) and X(t+dt), where each
        of X(t) and X(t+dt) is a N-dimensional vector.

    Returns
    -------
    cov : ndarray or torch.Tensor, shape (N*T, N*T)
        Big covariance matrix, stationary in time by construction.
    """

    T, N, _ = cross_cov_mats.shape
    zero = cross_cov_mats[:1].swapaxes(-1, -2)
    positive = cross_cov_mats[1:]
    if isinstance(cross_cov_mats, torch.Tensor):
        time = torch.arange(T, device=cross_cov_mats.device)
        lags = torch.cat((zero, positive, positive.flip((0,)).swapaxes(-1, -2)))
    else:
        time = np.arange(T)
        lags = np.concatenate((zero, positive, positive[::-1].swapaxes(-1, -2)))
    blocks = lags[time[:, None] - time[None, :]]
    return blocks.swapaxes(1, 2).reshape(T * N, T * N)


def calc_pi_from_data(X, T, proj=None, stride=1, rng=None, *,
                      spectrum_repair='clip_spectrum', clip_floor=1e-6):
    """Calculates the Gaussian Predictive Information between variables
    {1,...,T_pi} and {T_pi+1,...,2*T_pi}..

    Parameters
    ----------
    X : ndarray or torch tensor (time, features) or (batches, time, features)
        Data used to calculate the PI.
    T : int
        This T should be 2 * T_pi. This T sets the joint window length not the
        past or future window length.
    proj : ndarray or torch tensor
        Projection matrix for data (optional). If `proj` is not given, the PI of
        the dataset is given.
    stride : int or float
        If stride is an `int`, it defines the stride between lagged samples used
        to estimate the cross covariance matrix. Setting stride > 1 can speed up the
        calculation, but may lead to a loss in accuracy. Setting stride to a `float`
        greater than 0 and less than 1 will random subselect samples.
    rng : NumPy random state
        Only used if `stride` is a float.
    spectrum_repair : {'clip_spectrum', 'clip_spectrum_and_toeplitz', 'offset_spectrum'}
        Repair applied to the full window covariance before projection.
    clip_floor : float or callable
        Positive eigenvalue floor. Pass a function of the lag-zero covariance matrix
        to set the floor from its spectrum.

    Returns
    -------
    PI : float
        Mutual information in nats.
    """
    if T % 2 != 0:
        raise ValueError('T must be even (This T sets the joint window length,'
                         ' not the past or future length')

    estimate = estimate_covariance(X, T, stride=stride, rng=rng,
                                   spectrum_repair=spectrum_repair, clip_floor=clip_floor)
    return estimate.predictive_information(proj)


def calc_pi_from_cov(cov_2_T_pi, *, equal_marginals=False):
    """Calculates the Gaussian Predictive Information between variables
    {1,...,T_pi} and {T_pi+1,...,2*T_pi} with covariance matrix cov_2_T_pi.

    Parameters
    ----------
    cov_2_T_pi : np.ndarray, shape (2*T_pi, 2*T_pi)
        Covariance matrix.
    equal_marginals : bool
        Reuse the past log determinant when the past and future covariances are equal.

    Returns
    -------
    PI : float
        Mutual information in nats.
    """

    if cov_2_T_pi.shape[0] % 2 != 0:
        raise ValueError('cov_2_T_pi must have even shape')

    T_pi = cov_2_T_pi.shape[0] // 2

    slogdet = torch.slogdet if isinstance(cov_2_T_pi, torch.Tensor) else np.linalg.slogdet
    past = slogdet(cov_2_T_pi[:T_pi, :T_pi])[1]
    future = past if equal_marginals else slogdet(cov_2_T_pi[T_pi:, T_pi:])[1]
    return .5 * (past + future - slogdet(cov_2_T_pi)[1])


def project_cross_cov_mats(cross_cov_mats, proj):
    """Projects the cross covariance matrices.

    Parameters
    ----------
    cross_cov_mats : ndarray or torch.Tensor, shape (T, N, N)
        Cross-covariance matrices: cross_cov_mats[dt] is the
        cross-covariance between X(t) and X(t+dt), where each
        of X(t) and X(t+dt) is a N-dimensional vector.
    proj : ndarray or torch.Tensor, shape (N, d)
        Columns of the projection basis.

    Returns
    -------
    cross_cov_mats_proj : ndarray or torch.Tensor, shape (T, d, d)
        Projected cross-covariance matrices.
    """
    if isinstance(cross_cov_mats, (list, tuple)):
        stack = torch.stack if isinstance(cross_cov_mats[0], torch.Tensor) else np.stack
        cross_cov_mats = stack(cross_cov_mats)

    if isinstance(cross_cov_mats, torch.Tensor):
        proj = torch.as_tensor(proj, device=cross_cov_mats.device, dtype=cross_cov_mats.dtype)
    else:
        proj = np.asarray(proj)
    return proj.T @ (cross_cov_mats @ proj)


def calc_pi_from_cross_cov_mats(cross_cov_mats, proj=None):
    """Calculates predictive information for a spatiotemporal Gaussian
    process with T-1 N-by-N cross-covariance matrices.

    Parameters
    ----------
    cross_cov_mats : np.ndarray, shape (T, N, N)
        Cross-covariance matrices: cross_cov_mats[dt] is the
        cross-covariance between X(t) and X(t+dt), where each
        of X(t) and X(t+dt) is a N-dimensional vector.
    proj: np.ndarray, shape (N, d), optional
        If provided, the N-dimensional data are projected onto a d-dimensional
        basis given by the columns of proj. Then, the mutual information is
        computed for this d-dimensional timeseries.

    Returns
    -------
    PI : float
        Mutual information in nats.
    """

    if len(cross_cov_mats) % 2 != 0:
        raise ValueError('number of cross covariance matrices provided must be even'
                         '(equal to joint window length)')

    if proj is not None:
        cross_cov_mats_proj = project_cross_cov_mats(cross_cov_mats, proj)
    else:
        cross_cov_mats_proj = cross_cov_mats

    cov_2_T_pi = calc_cov_from_cross_cov_mats(cross_cov_mats_proj)
    PI = calc_pi_from_cov(cov_2_T_pi, equal_marginals=True)

    return PI


def calc_block_toeplitz_logdets(cross_cov_mats, proj=None):
    """Calculates logdets which can be used to calculate predictive information or entropy
    for a spatiotemporal Gaussian process with T N-by-N cross-covariance matrices using
    the block-Toeplitz algorithm.

    Based on:
    Sowell, Fallaw. "A decomposition of block toeplitz matrices with applications
    to vector time series." 1989a). Unpublished manuscript (1989).

    Parameters
    ----------
    cross_cov_mats : np.ndarray, shape (T, N, N)
        Cross-covariance matrices: cross_cov_mats[dt] is the
        cross-covariance between X(t) and X(t+dt), where each
        of X(t) and X(t+dt) is a N-dimensional vector.
    proj: np.ndarray, shape (N, d), optional
        If provided, the N-dimensional data are projected onto a d-dimensional
        basis given by the columns of proj. Then, the mutual information is
        computed for this d-dimensional timeseries.

    Returns
    -------
    lodgets : list
        T logdets.
    """
    use_torch = isinstance(cross_cov_mats, torch.Tensor)
    if proj is not None:
        ccms = project_cross_cov_mats(cross_cov_mats, proj)
    else:
        ccms = cross_cov_mats
    T, d, d = ccms.shape
    A = dict()
    Ab = dict()

    if use_torch:
        v = ccms[0]
        vb = [ccms[0]]
        D = ccms[1]
        for ii in range(1, T):
            if ii > 1:
                As = torch.stack([A[ii - 2, ii - jj - 1] for jj in range(1, ii)])
                D = ccms[ii] - torch.matmul(As, ccms[1:ii]).sum(dim=0)
            A[(ii - 1, ii - 1)] = torch.linalg.solve(vb[ii - 1].t(), D.t()).t()
            Ab[(ii - 1, ii - 1)] = torch.linalg.solve(v.t(), D).t()

            for kk in range(1, ii):
                A[(ii - 1, kk - 1)] = (A[(ii - 2, kk - 1)]
                                       - A[(ii - 1, ii - 1)].mm(Ab[(ii - 2, ii - kk - 1)]))
                Ab[(ii - 1, kk - 1)] = (Ab[(ii - 2, kk - 1)]
                                        - Ab[(ii - 1, ii - 1)].mm(A[(ii - 2, ii - kk - 1)]))

            if ii < T - 1:
                As = torch.stack([A[(ii - 1, jj - 1)] for jj in range(1, ii + 1)])
                if ii == 1:
                    cs = ccms[[1]]
                else:
                    cs = ccms[1: ii + 1]
                v = ccms[0] - torch.matmul(As, torch.transpose(cs, 1, 2)).sum(dim=0)
            Abs = torch.stack([Ab[(ii - 1, jj - 1)] for jj in range(1, ii + 1)])
            if ii == 1:
                cs = ccms[[1]]
            else:
                cs = ccms[1: ii + 1]
            vb.append(ccms[0] - torch.matmul(Abs, cs).sum(dim=0))
        logdets = [torch.slogdet(vb[ii])[1] for ii in range(T)]
    else:
        vb = np.zeros((T, d, d))
        v = ccms[0]
        vb[0] = ccms[0]
        D = ccms[1]
        for ii in range(1, T):
            if ii > 1:
                D = ccms[ii] - sum([A[ii - 2, ii - jj - 1].dot(ccms[jj])
                                    for jj in range(1, ii)])
            A[(ii - 1, ii - 1)] = np.linalg.solve(vb[ii - 1].T, D.T).T
            Ab[(ii - 1, ii - 1)] = np.linalg.solve(v.T, D).T
            for kk in range(1, ii):
                if ii < T - 1:
                    A[(ii - 1, kk - 1)] = (A[(ii - 2, kk - 1)]
                                           - A[(ii - 1, ii - 1)].dot(Ab[(ii - 2, ii - kk - 1)]))
                Ab[(ii - 1, kk - 1)] = (Ab[(ii - 2, kk - 1)]
                                        - Ab[(ii - 1, ii - 1)].dot(A[(ii - 2, ii - kk - 1)]))
            if ii < T - 1:
                v = ccms[0] - sum([A[(ii - 1, jj - 1)].dot(ccms[jj].T) for jj in range(1, ii + 1)])
            vb[ii] = ccms[0] - sum([Ab[(ii - 1, jj - 1)].dot(ccms[jj]) for jj in range(1, ii + 1)])
        logdets = [np.linalg.slogdet(vb[ii])[1] for ii in range(T)]
    return logdets


def calc_pi_from_cross_cov_mats_block_toeplitz(cross_cov_mats, proj=None):
    """Calculates predictive information for a spatiotemporal Gaussian
    process with T-1 N-by-N cross-covariance matrices using the block-Toeplitz
    algorithm.

    Based on:
    Sowell, Fallaw. "A decomposition of block toeplitz matrices with applications
    to vector time series." 1989a). Unpublished manuscript (1989).

    Parameters
    ----------
    cross_cov_mats : np.ndarray, shape (T, N, N)
        Cross-covariance matrices: cross_cov_mats[dt] is the
        cross-covariance between X(t) and X(t+dt), where each
        of X(t) and X(t+dt) is a N-dimensional vector.
    proj: np.ndarray, shape (N, d), optional
        If provided, the N-dimensional data are projected onto a d-dimensional
        basis given by the columns of proj. Then, the mutual information is
        computed for this d-dimensional timeseries.

    Returns
    -------
    PI : float
        Mutual information in nats.
    """
    T = cross_cov_mats.shape[0]
    logdets = calc_block_toeplitz_logdets(cross_cov_mats, proj)
    return sum(logdets[:T // 2]) - 0.5 * sum(logdets)


class CovarianceEstimate(NamedTuple):
    """Lag blocks plus an optional correction of the form ``F @ F.T``.

    ``lag_blocks`` has shape ``(T, N, N)``. ``clip_factor``, when present,
    has shape ``(T, N, rank)`` and is flattened over time and features to form
    ``F``. ``kron_params`` stores the fitted ``(rank, taper, shrinkage)`` settings.
    """

    lag_blocks: Union[np.ndarray, torch.Tensor]
    clip_factor: Optional[Union[np.ndarray, torch.Tensor]] = None
    kron_params: Optional[Tuple[int, float, float]] = None

    def window(self, T):
        """Restrict the estimate to the leading ``T`` time bins.

        Parameters
        ----------
        T : int
            Window length, between 1 and the estimated window length.

        Returns
        -------
        estimate : CovarianceEstimate
        """
        if not 1 <= T <= len(self.lag_blocks):
            raise ValueError('T must be between 1 and the estimated window length.')
        factor = None if self.clip_factor is None else self.clip_factor[:T]
        return CovarianceEstimate(self.lag_blocks[:T], factor, self.kron_params)

    def _projection(self, proj):
        if proj is None:
            return None
        if isinstance(self.lag_blocks, torch.Tensor):
            return torch.as_tensor(proj, device=self.lag_blocks.device, dtype=self.lag_blocks.dtype)
        return np.asarray(proj)

    def to_dense(self, proj=None):
        """Materialize the exact covariance, optionally after feature projection.

        Parameters
        ----------
        proj : ndarray or torch.Tensor, shape (N, d), optional
            Feature projection applied to every time bin.

        Returns
        -------
        cov : ndarray or torch.Tensor, shape (T * N, T * N) or (T * d, T * d)
            The window covariance, including any low-rank correction.
        """
        proj = self._projection(proj)
        lags = self.lag_blocks
        if proj is not None:
            lags = proj.T @ lags @ proj
        cov = calc_cov_from_cross_cov_mats(lags)
        if self.clip_factor is None:
            return cov
        factor = self.clip_factor if proj is None else proj.T @ self.clip_factor
        factor = factor.reshape(cov.shape[0], -1)
        return cov + factor @ factor.T

    def predictive_information(self, proj=None, *, block_toeplitz=False):
        """Compute Gaussian predictive information between the two window halves.

        Parameters
        ----------
        proj : ndarray or torch.Tensor, shape (N, d), optional
            Feature projection. Default is all features.
        block_toeplitz : bool
            Use the block-Toeplitz log determinant algorithm. Ignored when the
            estimate has a low-rank correction.

        Returns
        -------
        PI : float or torch.Tensor
            Predictive information in nats.
        """
        if len(self.lag_blocks) % 2:
            raise ValueError('Predictive information requires an even window length.')
        if self.clip_factor is not None:
            return calc_pi_from_cov(self.to_dense(proj))
        pi = (calc_pi_from_cross_cov_mats_block_toeplitz if block_toeplitz
              else calc_pi_from_cross_cov_mats)
        return pi(self.lag_blocks, self._projection(proj))


def extract_diag_blocks(cov, Q):
    """Extract the diagonal blocks from a matrix.

    Parameters
    ----------
    cov : ndarray (Q*P, Q*P)
        Matrix to extract diagonal blocks from.
    Q : int
        The number of blocks.
    """
    P = cov.shape[0] // Q
    blocks = []
    start = 0
    for ii in range(Q):
        start = ii * P
        blocks.append(cov[start:start + P, start:start + P])
    return blocks


def one_step(S_X, R_X, R_Y, A, A_R_Y, Q):
    """Perform one EM step for ML block toeplitz covariance estimation.

    Parameters
    ----------
    S_X : ndarray
        Sample covariance matrix.
    R_X : ndarray
        Observed covariance matrix.
    R_Y : ndarray
        Latent covariance matrix.
    A : ndarray
        Projection from latent to observed variables.
    A_R_Y : ndarray
        Precomputed A @ R_Y.
    """
    R_X_inv_A_R_Y = np.linalg.solve(R_X, A_R_Y)
    R_Y = (R_Y + A_R_Y.T.conj() @ ((np.linalg.solve(R_X, S_X) @ R_X_inv_A_R_Y) - R_X_inv_A_R_Y))
    blocks = extract_diag_blocks(R_Y, Q)
    R_Y = sp.linalg.block_diag(*blocks)
    A_R_Y = A @ R_Y
    R_X = (A_R_Y @ A.T.conj()).real
    return R_X, R_Y, A_R_Y


def block_toeplitz_covariance(X, S_X, T, max_iter=100, tol=1e-6):
    """Estimate the ML block toeplitz covariance matrix using:

    Fuhrmann, Daniel R., and T. A. Barton.
    "Estimation of block-Toeplitz covariance matrices."
    1990 Conference Record Twenty-Fourth Asilomar Conference on Signals, Systems and Computers.

    Parameters
    ----------
    X : ndarray (time, features) or (batches, time, features)
        Data used to calculate the PI. Can be None if S_X is given.
    S_X : ndarray
        Sample covariance matrix. Can be None if X is given.
    T : int
        This T should be 2 * T_pi. This T sets the joint window length not the
        past or future window length.
    max_iter : int
        Maximum number of EM iterations.
    tol : int
        LL tolerance for stopping EM iterations.
    """
    N = T
    if X is not None:
        P = X.shape[1]
        X_N = form_lag_matrix(X, N)
        S_X = np.cov(X_N.T)
    else:
        P = S_X.shape[0] // N

    factor = _clip_factor(S_X, 1e-6)
    if factor.shape[1]:
        S_X = S_X + factor @ factor.T
    Q = 4 * N
    NP = N * P
    QP = Q * P

    I_NP = np.eye(NP)
    I_P = np.eye(P)
    W_Q = sp.linalg.dft(Q, scale='sqrtn')
    I_NP_0 = np.concatenate([I_NP, np.zeros((NP, QP - NP))], axis=1)
    W_Q_I_P = np.kron(W_Q, I_P)
    A = I_NP_0 @ W_Q_I_P

    R_Y = np.eye(QP)
    A_R_Y = A @ R_Y
    R_X = np.eye(NP)
    if X is not None:
        ll = sp.stats.multivariate_normal.logpdf(X_N, mean=np.zeros(NP), cov=R_X).mean()
    else:
        d = S_X.shape[0]
        tr = np.trace(np.linalg.solve(R_X, S_X))
        logdets = np.linalg.slogdet(R_X)[1] - np.linalg.slogdet(S_X)[1]
        ll = -.5 * (tr + logdets - d)

    for ii in range(max_iter):
        R_X, R_Y, A_R_Y = one_step(S_X, R_X, R_Y, A, A_R_Y, Q)
        if X is not None:
            new_ll = sp.stats.multivariate_normal.logpdf(X_N, mean=np.zeros(NP), cov=R_X).mean()
        else:
            d = S_X.shape[0]
            tr = np.trace(np.linalg.solve(R_X, S_X))
            logdets = np.linalg.slogdet(R_X)[1] - np.linalg.slogdet(S_X)[1]
            new_ll = -.5 * (tr + logdets - d)
        if abs(new_ll - ll) / max([1., abs(new_ll), abs(ll)]) < tol:
            break
        ll = new_ll
    return R_X


"""
====================================================================================================
====================================================================================================
===================================                                  ===============================
===================================     KronPCA-related methods      ===============================
===================================                                  ===============================
====================================================================================================
====================================================================================================
"""


@lru_cache(maxsize=None)
def pv_permutation(T, N):
    A = np.arange((T * N)**2, dtype=int).reshape((T * N, T * N))
    A_perm = np.zeros((T**2, N**2), dtype=int)
    for i in range(T):
        for j in range(T):
            row_idx = i * T + j
            A_block = A[i * N:(i + 1) * N, j * N:(j + 1) * N]
            A_perm[row_idx, :] = A_block.T.reshape((N**2,))  # equivalent to I_block.vectorize
    perm = A_perm.ravel()
    perm_inv = perm.argsort()
    return perm, perm_inv


def pv_rearrange(C, T, N):
    perm, _ = pv_permutation(T, N)
    C_prime = C.ravel()[perm].reshape((T**2, N**2))
    return C_prime


def pv_rearrange_inv(C, T, N):
    _, perm_inv = pv_permutation(T, N)
    C_prime = C.ravel()[perm_inv].reshape((T * N, T * N))
    return C_prime


def build_P(T):
    P = np.zeros((2 * T - 1, T**2))
    idx = np.arange(T**2).reshape((T, T)).T + 1
    for offset in range(-T + 1, T):
        diag_idx = np.diagonal(idx, offset=offset)
        P[offset + T - 1, diag_idx - 1] = 1. / np.sqrt(T - np.abs(offset))
    return P


def toeplitz_reg(cov, T, N, r):
    R_C = pv_rearrange(cov, T, N)
    P = build_P(T)
    to_svd = P.dot(R_C)
    if r == min(to_svd.shape):
        return pv_rearrange_inv(P.T.dot(to_svd), T, N)
    U, s, Vt = randomized_svd(to_svd, n_components=r + 1, n_iter=40, random_state=42)
    trunc_svd = U[:, :-1].dot(np.diag(s[:-1] - s[-1])).dot(Vt[:-1, :])
    cov_reg = pv_rearrange_inv(P.T.dot(trunc_svd), T, N)
    return cov_reg


def toeplitz_reg_taper_shrink(cov, T, N, r, sigma, alpha):
    cov_reg = toeplitz_reg(cov, T, N, r)
    cov_reg_taper = taper_cov(cov_reg, T, N, sigma)
    cov_reg_taper_shrink = (1. - alpha) * cov_reg_taper + alpha * np.eye(T * N)
    return cov_reg_taper_shrink


def gaussian_log_likelihood(cov, sample_cov, num_samples):
    try:
        factor = sp.linalg.cho_factor(cov)
    except np.linalg.LinAlgError:
        return -np.inf
    to_trace = sp.linalg.cho_solve(factor, sample_cov)
    log_det_cov = 2 * np.log(factor[0].diagonal()).sum()
    d = cov.shape[1]
    log_likelihood = -0.5 * num_samples * (d * np.log(2. * np.pi) +
                                           log_det_cov + np.trace(to_trace))
    return log_likelihood


def taper_cov(cov, T, N, sigma):
    t = np.arange(T).reshape((T, 1))
    delta_t = t - t.T
    temporal_kernel = np.exp(-(delta_t / sigma)**2)
    full_kernel = np.kron(temporal_kernel, np.ones((N, N)))
    result = full_kernel * cov
    return result


def cv_toeplitz(X_with_lags, T, N, r_vals, sigma_vals, alpha_vals, num_folds=10, verbose=False,
                *, segment_lengths=None, window_starts=None, mean=None):
    if not 2 <= num_folds <= len(X_with_lags) // 2:
        raise ValueError('Kronecker CV needs at least two folds of two lag windows each.')
    P = build_P(T)
    ll_vals = np.zeros((num_folds, len(r_vals), len(sigma_vals), len(alpha_vals)))
    if segment_lengths is None:
        segment_lengths = [len(X_with_lags)]
    boundaries = np.r_[0, np.cumsum(segment_lengths)]
    if mean is None and window_starts is None:
        window_starts = np.arange(len(X_with_lags)) + np.repeat(
            np.arange(len(segment_lengths)) * (T - 1), segment_lengths)

    for cv_iter, test in enumerate(np.array_split(np.arange(len(X_with_lags)), num_folds)):
        if verbose:
            print("fold =", cv_iter + 1)

        # Neighboring lag windows may share observations with the held-out windows.
        left, right = np.searchsorted(boundaries, test[[0, -1]], side='right')
        start = max(boundaries[left - 1], test[0] - T + 1)
        stop = min(boundaries[right], test[-1] + T)
        X_train = np.concatenate((X_with_lags[:start], X_with_lags[stop:]), axis=0)
        if len(X_train) < 2:
            raise ValueError('Too few training lag windows for Kronecker CV.')
        X_test = X_with_lags[test]
        num_samples = len(X_test)
        if mean is None:
            train_starts = np.r_[window_starts[:start], window_starts[stop:]]
            # Count each training bin once, including when retained windows overlap.
            new_bins = np.diff(train_starts, prepend=train_starts[0] - T)
            unique_bins = np.arange(T) >= (T - new_bins[:, None])
            fold_mean = X_train.reshape(-1, T, N)[unique_bins].mean(axis=0)
        else:
            fold_mean = mean
        center = np.broadcast_to(fold_mean, (T, N)).reshape(-1)
        X_train = X_train - center
        X_test = X_test - center
        cov_train = np.dot(X_train.T, X_train) / (len(X_train) - 1)
        cov_test = np.dot(X_test.T, X_test) / num_samples

        R_C = pv_rearrange(cov_train, T, N)
        to_svd = P.dot(R_C)
        U, s, Vt = randomized_svd(to_svd, n_components=np.max(r_vals), n_iter=40, random_state=42)

        for r_idx in range(len(r_vals)):
            r = r_vals[r_idx]
            if verbose:
                print("r =", r)
            if r_idx == len(r_vals) - 1:
                trunc_svd = to_svd
            else:
                trunc_svd = U[:, :r].dot(np.diag(s[:r] - s[r])).dot(Vt[:r, :])
            cov_kron = pv_rearrange_inv(P.T.dot(trunc_svd), T, N)
            for sigma_idx in range(len(sigma_vals)):
                sigma = sigma_vals[sigma_idx]
                cov_kron_taper = taper_cov(cov_kron, T, N, sigma)
                for alpha_idx in range(len(alpha_vals)):
                    alpha = alpha_vals[alpha_idx]
                    cov_kron_taper_shrunk = ((1. - alpha) * cov_kron_taper + alpha * np.eye(T * N))
                    ll = gaussian_log_likelihood(cov_kron_taper_shrunk, cov_test, num_samples)
                    ll_vals[cv_iter, r_idx, sigma_idx, alpha_idx] = ll

    mean_ll = ll_vals.mean(axis=0)
    if not np.isfinite(mean_ll).any():
        raise ValueError('No positive-definite Kronecker covariance candidate across folds.')
    opt_idx = np.unravel_index(mean_ll.argmax(), mean_ll.shape)
    return ll_vals, opt_idx
