import time
import numpy as np
import scipy.linalg
from scipy.optimize import minimize
from scipy.signal.windows import hann
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state

import torch
import torch.fft
import torch.nn.functional as F

from .base import SingleProjectionComponentsAnalysis, ortho_reg_fn, init_coef
from .cov_util import CovarianceEstimate, estimate_covariance, null_covariances

__all__ = ['DynamicalComponentsAnalysis',
           'DynamicalComponentsAnalysisFFT',
           'build_loss']


def build_loss(cross_cov_mats, d, ortho_lambda=1., block_toeplitz=False, *, clip_factor=None):
    """Constructs a loss function which gives the (negative) predictive
    information in the projection of multidimensional timeseries data X onto a
    d-dimensional basis, where predictive information is computed using a
    stationary Gaussian process approximation.

    Parameters
    ----------
    cross_cov_mats : CovarianceEstimate or array
        Covariance estimate or Toeplitz lag blocks used to compute PI.
    d: int
        Number of basis vectors onto which the data X are projected.
    ortho_lambda : float
        Regularization hyperparameter.
    Returns
    -------
    loss : function
       Loss function which accepts a (flattened) N-by-d matrix, whose
       columns are basis vectors, and outputs the negative predictive information
       corresponding to that projection (plus regularization term).
    """
    covariance = (cross_cov_mats if isinstance(cross_cov_mats, CovarianceEstimate)
                  else CovarianceEstimate(cross_cov_mats, clip_factor))

    def loss(V_flat):
        V = V_flat.reshape(covariance.lag_blocks.shape[1], d)
        pi = covariance.predictive_information(V, block_toeplitz=block_toeplitz)
        return -pi + ortho_reg_fn(ortho_lambda, V)

    return loss


class DynamicalComponentsAnalysis(SingleProjectionComponentsAnalysis, BaseEstimator):
    """Dynamical Components Analysis.

    Runs DCA on multidimensional timeseries data X to discover a projection
    onto a d-dimensional subspace of an N-dimensional space which maximizes the complexity, as
    defined by the Gaussian Predictive Information (PI) of the d-dimensional dynamics over windows
    of length T.

    Parameters
    ----------
    d : int
        Number of basis vectors onto which the data X are projected.
    T : int
        Size of time windows across which to compute mutual information. Total window length will be
        `2 * T`. When fitting a model, the length of the shortest timeseries must be greater than
        `2 * T` and for good performance should be much greater than `2 * T`.
    init : str or ndarray
        Use "random_ortho", "random", "uniform", or an array of initial coefficients.
    n_init : int
        Number of random initializations. Default is 1.
    stride : int
        Number of samples to skip when estimating cross covariance matrices. Settings stride > 1
        will speedup covariance estimation but may reduce the quality of the covariance estimate
        for small datasets.
    chunk_cov_estimate : None or int
        If `None`, cov is estimated from entire time series. If an `int`, cov is estimated
        by chunking up time series and averaging covariances from chucks. This can use less memory
        and be faster for long timeseries. Requires that the length of the shortest timeseries
        in the batch is longer than `2 * T * chunk_cov_estimate`.
    tol : float
        Tolerance for stopping optimization. Default is 1e-6.
    ortho_lambda : float
        Coefficient on term that keeps V close to orthonormal.
    verbose : bool
        Verbosity during optimization.
    block_toeplitz : bool or None
        Use the block-Toeplitz log determinant algorithm when the covariance
        has no low-rank correction. By default, use it for fits with
        `T > 10` and `d > 40`.
    method : str
        'toeplitzify' for naive averaging to compute the covariance, which is faster but less
        accurate for very small datasets. 'ML' for maximum likelihood block toeplitz covariance
        estimation which can be very slow for large datasets.
    device : str
        What device to run the computation on in Pytorch.
    dtype : pytorch.dtype
        What dtype to use for computation.
    rng_or_seed : None, int, or NumPy RandomState
        Random number generator or seed.
    spectrum_repair : {'clip_spectrum', 'clip_spectrum_and_toeplitz', 'offset_spectrum'}
        Makes the full window covariance positive semidefinite before projection. The default
        raises negative and small eigenvalues to ``clip_floor``, stores the change as a low-rank
        correction, and uses the general Gaussian PI formula. Select
        ``'clip_spectrum_and_toeplitz'`` to enforce block-Toeplitz structure as well.
    clip_floor : float or callable
        Positive eigenvalue floor. Defaults to 1e-6. To set the floor from the spectrum
        of the lag-zero covariance matrix, pass a function that takes that matrix and
        returns a positive scalar.
    init_aggregation : {'best', 'projector_mean'}
        Keep the restart with highest PI (default), or average the fitted subspace projectors.
    covariance : None or 'precomputed'
        With 'precomputed', fit accepts a CovarianceEstimate. With None, fit
        estimates the covariance from a time series or separate trials.

    Attributes
    ----------
    T : int
        Default T used for PI.
    T_fit : int
        PI half-window used for the last projection fit.
    d : int
        Default d used for fitting the projection.
    d_fit : int
        d used for last projection fit.
    covariance_ : CovarianceEstimate
        Full covariance estimate used by DCA. Use ``to_dense()`` to include the clipping
        correction when present.
    cross_covs : torch tensor
        Just a convenience alias for ``covariance_.lag_blocks``.
    coef_ : ndarray (N, d)
        Projection matrix from fit.
    restarts_ : list of (ndarray, float)
        Projection and training PI for each initialization, in draw order.
    T_cov_ : int
        PI half-window configured when the training covariance was loaded.
    """
    def __init__(self, d=None, T=None, init="random_ortho", n_init=1, stride=1,
                 chunk_cov_estimate=None, tol=1e-6, ortho_lambda=10., verbose=False,
                 block_toeplitz=None, method='toeplitzify', device="cpu", dtype=torch.float64,
                 rng_or_seed=None, *, spectrum_repair='clip_spectrum',
                 clip_floor=1e-6, init_aggregation='best', covariance=None):

        super().__init__(d=d, T=T, init=init, n_init=n_init, stride=stride,
                         chunk_cov_estimate=chunk_cov_estimate, tol=tol, verbose=verbose,
                         device=device, dtype=dtype, rng_or_seed=rng_or_seed)

        self.ortho_lambda = ortho_lambda
        self.block_toeplitz = block_toeplitz
        self.rng_or_seed = rng_or_seed
        self.covariance = covariance
        self.covariance_ = None
        self._reset_fit()
        self.method = method
        self.spectrum_repair = spectrum_repair
        self.clip_floor = clip_floor
        self.init_aggregation = init_aggregation

    @property
    def cross_covs(self):
        """Convenience alias for ``covariance_.lag_blocks``."""
        return None if self.covariance_ is None else self.covariance_.lag_blocks

    @cross_covs.setter
    def cross_covs(self, lags):
        if lags is None:
            self.covariance_ = None
            self._reset_fit()
        else:
            self._set_covariance(CovarianceEstimate(lags))

    def fit(self, X, y=None, *, d=None, T=None, n_init=None, regularization=None, reg_ops=None,
            covariance_mask=None, cross_only_lambda=None, mean=None):
        """Fit a projection to samples or to a precomputed CovarianceEstimate.

        Set ``regularization='kron'`` to tune a Kronecker covariance estimate.
        ``covariance_mask`` is ``'none'``, ``'emergence'`` (keep each lag block's diagonal),
        or ``'cross_only'`` (replace lagged diagonals with cross-predictable autocovariance).
        ``cross_only_lambda`` scales the ridge by mean spectral power at each frequency
        to stabilize prediction from correlated features.
        Supply ``mean`` in precomputed mode when transform() should center samples.

        Parameters
        ----------
        X : ndarray, list of ndarrays, or CovarianceEstimate
            With ``covariance=None``: a (time, features) series, or separate trials
            as a list of 2-D arrays or a 3-D array. Lag windows stay within each
            trial. With ``covariance='precomputed'``: a CovarianceEstimate with at
            least ``2 * T`` lag blocks.
        y : None
            Ignored. Present for scikit-learn compatibility.
        d : int, optional
            Dimensionality of the projection. Default is ``self.d``.
        T : int, optional
            PI half-window. Default is ``self.T``.
        n_init : int, optional
            Number of random restarts. Default is ``self.n_init``.
        regularization : None or 'kron', optional
            Sample input only. Covariance regularization.
        reg_ops : dict, optional
            Sample input only. Options for the regularization, such as ``num_folds``.
        covariance_mask : {'none', 'emergence', 'cross_only'}, optional
            Sample input only. Default is ``'none'``.
        cross_only_lambda : float, optional
            Sample input only. Ridge scale for the ``'cross_only'`` mask. Default is 0.1.
        mean : array-like, shape (N,) or (1, N), optional
            Precomputed input only. Training mean used by ``transform``.

        Returns
        -------
        self : DynamicalComponentsAnalysis
        """
        if self.covariance == 'precomputed':
            if not isinstance(X, CovarianceEstimate):
                raise TypeError("covariance='precomputed' requires a CovarianceEstimate.")
            if any(value is not None for value in (regularization, reg_ops, covariance_mask, cross_only_lambda)):
                raise ValueError('Covariance estimation options apply to sample input. Apply them when computing the estimate.')
            self._set_covariance(X, T=T, mean=mean)
            self.rng = check_random_state(self.rng_or_seed)
        elif self.covariance is None:
            if isinstance(X, CovarianceEstimate):
                raise TypeError("Use covariance='precomputed' to fit a CovarianceEstimate.")
            if mean is not None:
                raise ValueError('fit computes the training mean from samples. Supply mean for precomputed input.')
            self.rng = check_random_state(self.rng_or_seed)
            self.estimate_data_statistics(
                X, T=T, regularization=regularization, reg_ops=reg_ops,
                covariance_mask='none' if covariance_mask is None else covariance_mask,
                cross_only_lambda=0.1 if cross_only_lambda is None else cross_only_lambda)
        else:
            raise ValueError("covariance must be None or 'precomputed'.")
        self.fit_projection(d=d, n_init=n_init)
        return self

    def fit_transform(self, X, y=None, **fit_params):
        """Fit on samples and project them after subtracting their training mean.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            Training samples, as for ``fit`` with ``covariance=None``.
        y : None
            Ignored. Present for scikit-learn compatibility.
        fit_params
            Keyword arguments for ``fit``.

        Returns
        -------
        Y : ndarray or list of ndarrays
            The projected samples, in the layout of ``X``.
        """
        if self.covariance == 'precomputed':
            raise ValueError('Use fit(estimate) and transform(samples) in precomputed mode.')
        return self.fit(X, y, **fit_params).transform(X)

    def __sklearn_is_fitted__(self):
        return self.coef_ is not None

    def estimate_data_statistics(self, X, T=None, regularization=None, reg_ops=None, *,
                                 covariance_mask='none', cross_only_lambda=0.1):
        """Estimate and store window covariance from samples or independent trials.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            A (time, features) series, or separate trials as a list of 2-D arrays
            or a 3-D array.
        T : int, optional
            PI half-window. The estimate covers ``2 * T`` bins. Default is ``self.T``.
        regularization : None or 'kron'
            Covariance regularization.
        reg_ops : dict, optional
            Options for the regularization, such as ``num_folds``.
        covariance_mask : {'none', 'emergence', 'cross_only'}
            Mask applied to the lag blocks before spectrum repair.
        cross_only_lambda : float
            Ridge scale for the ``'cross_only'`` mask.

        Returns
        -------
        self : DynamicalComponentsAnalysis
        """
        T = self.T if T is None else T
        if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or T < 1:
            raise ValueError('T must be a positive integer.')
        segmented = isinstance(X, list) or X.ndim == 3
        start = time.time()
        self._logger.info('Starting cross covariance estimate.')
        mean = (np.concatenate(X) if segmented else X).mean(axis=0, keepdims=True)
        settings = dict(regularization=regularization, covariance_mask=covariance_mask,
                        cross_only_lambda=cross_only_lambda)
        estimate = self._estimate(X, T, self.rng, reg_ops=reg_ops, **settings)
        self._set_covariance(estimate, T=T, mean=mean, data=X,
                             covariance_mask=covariance_mask, cross_only_lambda=cross_only_lambda)
        self._logger.info('Cross covariance estimate took %.1f minutes.', (time.time() - start) / 60)
        return self

    def _estimate(self, X, T, rng, **settings):
        return estimate_covariance(
            X, 2 * T, chunks=self.chunk_cov_estimate, stride=self.stride, rng=rng,
            method=self.method, spectrum_repair=self.spectrum_repair, clip_floor=self.clip_floor,
            **settings)

    def _covariance_on_device(self, estimate):
        lags = torch.as_tensor(estimate.lag_blocks, device=self.device, dtype=self.dtype)
        factor = estimate.clip_factor
        if factor is not None:
            factor = torch.as_tensor(factor, device=self.device, dtype=self.dtype)
        return CovarianceEstimate(lags, factor, estimate.kron_params)

    def _reset_fit(self):
        self.coef_ = self.d_fit = self.T_fit = None
        self.restarts_ = []
        self.mean_ = self.T_cov_ = None
        self._training_data = self._covariance_settings = None

    def _set_covariance(self, estimate, *, T=None, mean=None, data=None,
                        covariance_mask=None, cross_only_lambda=None):
        """Install training covariance and clear the previous projection."""
        estimate = self._covariance_on_device(estimate)
        lags = estimate.lag_blocks
        factor = estimate.clip_factor
        if factor is not None and factor.shape[:-1] != lags.shape[:2]:
            raise ValueError('clip_factor must have shape (lags, N, rank).')
        T = self.T if T is None else T
        if isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or T < 1:
            raise ValueError('Set T to a positive integer on the model or pass T to fit().')
        if T > len(lags) // 2:
            raise ValueError(f'T={T} requires {2 * T} lag blocks, but the estimate has {len(lags)}.')
        if mean is not None and data is None:
            mean = np.asarray(mean)
            if (mean.shape not in ((lags.shape[1],), (1, lags.shape[1]))
                    or mean.dtype.kind not in 'fiu' or not np.isfinite(mean).all()):
                raise ValueError('mean must contain one finite value per feature.')
            mean = mean.copy()
        self._reset_fit()
        self.T_cov_, self.mean_ = T, mean
        self.covariance_ = estimate
        self._covariance_settings = dict(
            regularization='kron' if estimate.kron_params is not None else None,
            covariance_mask=covariance_mask, cross_only_lambda=cross_only_lambda,
            kron_params=estimate.kron_params)
        self._training_data = data

    def _use_block_toeplitz(self, d, T):
        if self.block_toeplitz is not None:
            return self.block_toeplitz
        return d > 40 and T > 10

    def _select_projection(self, coefs, scores):
        if self.init_aggregation not in ('best', 'projector_mean'):
            raise ValueError('init_aggregation must be best or projector_mean.')
        if self.init_aggregation == 'best' or len(coefs) == 1:
            return super()._select_projection(coefs, scores)
        projector = sum(V @ V.T for V in coefs) / len(coefs)
        return scipy.linalg.eigh(projector, subset_by_index=(len(projector) - self.d_fit,
                                                               len(projector) - 1))[1]

    def _fit_projection(self, d=None, T=None, record_V=False):
        """Fit one projection from one random initialization.

        Parameters
        ----------
        d : int, optional
            Dimensionality of the projection. Default is ``self.d``.
        T : int, optional
            PI half-window, at most the window the covariance was estimated for.
            Default is that window.
        record_V : bool
            If True, save a copy of V at each optimization step in ``self.V_seq``.

        Returns
        -------
        V : ndarray, shape (N, d)
            Orthonormal projection.
        pi : float
            Its training PI in nats.
        """
        if self.covariance_ is None:
            raise ValueError('Call estimate_data_statistics() or fit() first.')
        d = self.d if d is None else d
        T = self.T_cov_ if T is None else T
        if (isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
                or not 1 <= d <= self.cross_covs.shape[1]):
            raise ValueError('d must be an integer between 1 and the number of features.')
        if (isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer))
                or not 1 <= T <= self.T_cov_):
            raise ValueError('T must be a positive integer at most the covariance fitting window.')
        covariance = self.covariance_.window(2 * T)
        N = covariance.lag_blocks.shape[1]
        V_init = init_coef(N, d, self.rng, self.init)
        block_toeplitz = self._use_block_toeplitz(d, T)
        loss_fn = build_loss(covariance, d, self.ortho_lambda, block_toeplitz)

        def objective(v_flat):
            v = torch.tensor(v_flat, device=self.device, dtype=self.dtype, requires_grad=True)
            loss = loss_fn(v)
            loss.backward()
            return loss.item(), v.grad.detach().cpu().numpy().astype(float)

        callback = None
        if self.verbose or record_V:
            if record_V:
                self.V_seq = []

            def callback(v_flat):
                basis = v_flat.reshape(N, d)
                if record_V:
                    self.V_seq.append(basis.copy())
                if self.verbose:
                    with torch.no_grad():
                        V = torch.as_tensor(basis, device=self.device, dtype=self.dtype)
                        pi = covariance.predictive_information(V, block_toeplitz=block_toeplitz).item()
                        penalty = ortho_reg_fn(self.ortho_lambda, V).item()
                    self._logger.info('Loss %.4f, PI: %.4f nats, reg: %.4f', penalty - pi, pi, penalty)

            callback(V_init)

        opt = minimize(objective, V_init.ravel(), method='L-BFGS-B', jac=True,
                       options={'disp': self.verbose, 'ftol': self.tol}, callback=callback)

        V_opt = scipy.linalg.orth(opt.x.reshape(N, d))
        if V_opt.shape[1] != d:
            raise ValueError(f'Fitting {d} components produced a rank-{V_opt.shape[1]} projection.')
        V = torch.as_tensor(V_opt, device=self.device, dtype=self.dtype)
        final_pi = covariance.predictive_information(V, block_toeplitz=block_toeplitz).item()
        self.d_fit, self.T_fit = d, T
        return V_opt, final_pi

    def score(self, X=None, y=None, *, covariance_mask=None, cross_only_lambda=None,
              null_correction=None, n_nulls=100, random_state=None):
        """Score the fitted projection in nats, using the training covariance by default.

        Mask and ridge default to the fitted settings. ``null_correction='shuffle'``
        permutes time bins jointly, while ``'feature_shuffle'`` permutes each feature
        independently. Both estimate finite-sample bias as mean null PI at the
        fixed projection and subtract it from the raw score. They use the fitted
        Kronecker parameters if applicable. Shuffling preserves the
        lengths of trials or segments when forming lag windows. You can also
        pass a callable accepting (X, rng) and returning a surrogate split.
        Pass a CovarianceEstimate to score the projection directly. After fitting
        a precomputed covariance, supply samples and covariance_mask to re-estimate
        covariance from samples. The cross_only mask also requires cross_only_lambda.

        Parameters
        ----------
        X : None, ndarray, list of ndarrays, or CovarianceEstimate
            None scores on the training covariance (or, with a null correction,
            the training samples). Samples are re-estimated with the fitted
            covariance settings. A CovarianceEstimate is scored directly.
        y : None
            Ignored. Present for scikit-learn compatibility.
        covariance_mask : {'none', 'emergence', 'cross_only'}, optional
            Overrides the fitted mask when estimating covariance from samples.
        cross_only_lambda : float, optional
            Overrides the fitted ridge scale for the ``'cross_only'`` mask.
        null_correction : None, 'shuffle', 'feature_shuffle', or callable
            Subtract the mean PI of null surrogates of the scored samples.
        n_nulls : int
            Number of null draws. Default is 100.
        random_state : None, int, or numpy.random.RandomState
            Seed for re-estimation and the null draws. Draw j is seeded from
            ``(seed, j)``, as in ``null_covariances``.

        Returns
        -------
        score : float
            PI in nats, minus the mean null PI when ``null_correction`` is set.
        """
        if self.coef_ is None:
            raise ValueError('Fit a projection before scoring.')
        if not callable(null_correction) and null_correction not in (None, 'shuffle', 'feature_shuffle'):
            raise ValueError('null_correction must be None, shuffle, feature_shuffle, or a callable.')
        if null_correction is not None and (
                isinstance(n_nulls, (bool, np.bool_)) or
                not isinstance(n_nulls, (int, np.integer)) or n_nulls < 1):
            raise ValueError('n_nulls must be a positive integer.')

        V = torch.as_tensor(self.coef_, device=self.device, dtype=self.dtype)
        block_toeplitz = self._use_block_toeplitz(self.d_fit, self.T_fit)

        def pi(estimate):
            return self._covariance_on_device(estimate).window(2 * self.T_fit).predictive_information(
                V, block_toeplitz=block_toeplitz).item()

        if isinstance(X, CovarianceEstimate):
            if any(value is not None for value in (covariance_mask, cross_only_lambda, null_correction)):
                raise ValueError('Masking or null correction requires sample input.')
            return pi(X)

        settings = self._covariance_settings.copy()
        if covariance_mask is not None:
            settings['covariance_mask'] = covariance_mask
        if cross_only_lambda is not None:
            settings['cross_only_lambda'] = cross_only_lambda
        use_fitted_covariance = X is None and settings == self._covariance_settings
        if use_fitted_covariance and null_correction is None:
            return pi(self.covariance_)

        data = self._training_data if X is None else X
        if data is None:
            raise ValueError('Pass X to score() to re-estimate covariance or compute a null correction.')
        if (settings['covariance_mask'] is None
                or (settings['covariance_mask'] == 'cross_only' and settings['cross_only_lambda'] is None)):
            raise ValueError('Specify covariance_mask and, for cross_only, cross_only_lambda when scoring samples.')
        rng = check_random_state(random_state)
        value = pi(self.covariance_ if use_fitted_covariance
                   else self._estimate(data, self.T_cov_, rng, **settings))
        if null_correction is None:
            return value

        seed = (int(random_state) if isinstance(random_state, (int, np.integer))
                else rng.randint(2 ** 32, dtype=np.uint32))

        def estimate(shuffled):
            return self._estimate(shuffled, self.T_cov_, check_random_state(seed), **settings)

        nulls = null_covariances(data, estimate, null=null_correction, seed=seed, draw_indices=range(n_nulls))
        return value - sum(pi(estimate) for _, estimate in nulls) / n_nulls


def make_cepts2(X, T_pi):
    """Calculate the squared real cepstral coefficents."""
    Y = F.unfold(X, kernel_size=[T_pi, 1], stride=T_pi)
    Y = torch.transpose(Y, 1, 2)

    # Compute the power spectral density
    window = torch.Tensor(hann(Y.shape[-1])[np.newaxis, np.newaxis]).type(Y.dtype)
    Yf = torch.fft.rfft(Y * window, dim=-1)
    spect = abs(Yf)**2
    spect = spect.mean(dim=1)
    spect = torch.cat([torch.flip(spect[:, 1:], dims=(1,)), spect], dim=1)

    # Log of the DFT of the autocorrelation
    logspect = torch.log(spect) - np.log(float(Y.shape[-1]))

    # Compute squared cepstral coefs (b_k^2)
    cepts = torch.fft.rfft(logspect, dim=1) / float(Y.shape[-1])
    cepts = abs(cepts)
    return cepts**2


def pi_fft(X, proj, T_pi):
    """
    This is well-tested when X has shape (# time steps, 1).
    Otherwise, behavior has not been considered.
    """
    if not isinstance(X, torch.Tensor):
        X = torch.Tensor(X)
    if not isinstance(proj, torch.Tensor):
        proj = torch.Tensor(proj)
    X = torch.mm(X, proj)
    Xp_tensor = X.t()
    Xp_tensor = torch.unsqueeze(Xp_tensor, -1)
    Xp_tensor = torch.unsqueeze(Xp_tensor, 1)
    bs2 = make_cepts2(Xp_tensor, T_pi)
    ks = torch.arange(bs2.shape[-1], dtype=bs2.dtype)
    return .5 * (torch.unsqueeze(ks, 0) * bs2).sum(dim=1).sum()


class DynamicalComponentsAnalysisFFT(object):
    """Dynamical Components Analysis using FFT for PI calculation.

    Currently only well-defined for `d=1`.

    Runs DCA on multidimensional timeseries data X to discover a projection
    onto a d-dimensional subspace which maximizes the dynamical complexity.

    Parameters
    ----------
    d : int
        Number of basis vectors onto which the data X are projected.
    T : int
        Size of time windows across which to compute mutual information.
    init : string
        Options: "random", "PCA"
        Method for initializing the projection matrix.
    """
    def __init__(self, d=None, T=None, init="random_ortho", n_init=1, tol=1e-6,
                 ortho_lambda=10., verbose=False,
                 device="cpu", dtype=torch.float64, rng_or_seed=None):
        self.d = d
        if d > 1:
            raise ValueError('DCAFFT is only defined for d=1.')
        self.T = T
        self.init = init
        self.n_init = n_init
        self.tol = tol
        self.ortho_lambda = ortho_lambda
        self.verbose = verbose
        self.device = device
        self.dtype = dtype
        self.cross_covs = None
        self.rng = check_random_state(rng_or_seed)

    def fit(self, X, d=None, T=None, n_init=None):
        self.mean_ = X.mean(axis=0, keepdims=True)
        X = X - self.mean_
        if n_init is None:
            n_init = self.n_init
        pis = []
        coefs = []
        for ii in range(n_init):
            coef, pi = self._fit_projection(X, d=d)
            pis.append(pi)
            coefs.append(coef)
        idx = np.argmin(pis)
        self.coef_ = coefs[idx]

    def _fit_projection(self, X, d=None):
        if d is None:
            d = self.d
        if d > 1:
            raise ValueError('DCAFFT is only defined for d=1.')

        N = X.shape[1]
        V_init = init_coef(N, d, self.rng, self.init)

        Xt = X
        if not isinstance(Xt, torch.Tensor):
            Xt = torch.tensor(Xt, device=self.device, dtype=self.dtype)

        if self.verbose:

            def callback(v_flat):
                v_flat_torch = torch.tensor(v_flat,
                                            requires_grad=True,
                                            device=self.device,
                                            dtype=self.dtype)
                v_torch = v_flat_torch.reshape(N, d)
                pi = pi_fft(Xt, v_torch, self.T)
                reg_val = ortho_reg_fn(self.ortho_lambda, v_torch)
                pi = pi.detach().cpu().numpy()
                reg_val = reg_val.detach().cpu().numpy()
                print("PI: {} nats, reg: {}".format(str(np.round(pi, 4)),
                                                    str(np.round(reg_val, 4))))
            callback(V_init)
        else:
            callback = None

        def f_df(v_flat):
            v_flat_torch = torch.tensor(v_flat,
                                        requires_grad=True,
                                        device=self.device,
                                        dtype=self.dtype)
            v_torch = v_flat_torch.reshape(N, d)
            pi = pi_fft(Xt, v_torch, self.T)
            reg_val = ortho_reg_fn(self.ortho_lambda, v_torch)
            loss = -pi + reg_val
            loss.backward()
            grad = v_flat_torch.grad
            return (loss.detach().cpu().numpy().astype(float),
                    grad.detach().cpu().numpy().astype(float))
        opt = minimize(f_df, V_init.ravel(), method='L-BFGS-B', jac=True,
                       options={'disp': self.verbose, 'ftol': self.tol},
                       callback=callback)
        v = opt.x.reshape(N, d)

        # Orthonormalize the basis prior to returning it
        V_opt = scipy.linalg.orth(v)
        v_flat_torch = torch.tensor(V_opt.ravel(),
                                    requires_grad=True,
                                    device=self.device,
                                    dtype=self.dtype)
        v_torch = v_flat_torch.reshape(N, d)
        final_pi = pi_fft(Xt, v_torch, self.T).detach().cpu().numpy()
        return V_opt, final_pi

    def transform(self, X):
        X = X - self.mean_
        return X.dot(self.coef_)

    def fit_transform(self, X, d=None, T=None, regularization=None,
                      reg_ops=None):
        self.fit(X, d=d, T=T)
        return self.transform(X)

    def score(self, X):
        """Calculate the PI of data for the DCA projection.

        Parameters
        ----------
        X : ndarray or list
        """
        return pi_fft(X, self.coef_, self.T)
