import logging, time
from copy import copy, deepcopy
import numpy as np
import scipy.stats
from scipy.optimize import minimize
from scipy.signal.windows import hann
from sklearn.model_selection import KFold
from sklearn.utils import check_random_state

import torch
import torch.fft
import torch.nn.functional as F

from .base import SingleProjectionComponentsAnalysis, ortho_reg_fn, init_coef, ObjectiveWrapper
from .cov_util import CovarianceEstimate, estimate_covariance

__all__ = ['DynamicalComponentsAnalysis',
           'DynamicalComponentsAnalysisFFT',
           'build_loss']


logging.basicConfig()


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


class DynamicalComponentsAnalysis(SingleProjectionComponentsAnalysis):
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
    init : str
        Options: "random_ortho", "random", or "PCA"
        Method for initializing the projection matrix.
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
    use_scipy : bool
        Whether to use SciPy or Pytorch L-BFGS-B. Default is True. Pytorch is not well tested.
    block_toeplitz : bool
        If True, uses the block-Toeplitz logdet algorithm which is typically faster and less
        memory intensive on cpu for `T >~ 10` and `d >~ 40`.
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

    Attributes
    ----------
    T : int
        Default T used for PI.
    T_fit : int
        T used for last cross covariance estimation.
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
    """
    def __init__(self, d=None, T=None, init="random_ortho", n_init=1, stride=1,
                 chunk_cov_estimate=None, tol=1e-6, ortho_lambda=10., verbose=False,
                 block_toeplitz=None, method='toeplitzify', device="cpu", dtype=torch.float64,
                 rng_or_seed=None, *, spectrum_repair='clip_spectrum',
                 clip_floor=1e-6, init_aggregation='best'):

        super(DynamicalComponentsAnalysis,
              self).__init__(d=d, T=T, init=init, n_init=n_init, stride=stride,
                             chunk_cov_estimate=chunk_cov_estimate, tol=tol, verbose=verbose,
                             device=device, dtype=dtype, rng_or_seed=rng_or_seed)

        self.ortho_lambda = ortho_lambda
        if block_toeplitz is None:
            try:
                if d > 40 and T > 10:
                    self.block_toeplitz = True
                else:
                    self.block_toeplitz = False
            except TypeError:
                self.block_toeplitz = False
        else:
            self.block_toeplitz = block_toeplitz
        self.covariance_ = None
        self.method = method
        self.spectrum_repair = spectrum_repair
        self.clip_floor = clip_floor
        if init_aggregation not in ('best', 'projector_mean'):
            raise ValueError('init_aggregation must be best or projector_mean.')
        self.init_aggregation = init_aggregation

    @property
    def cross_covs(self):
        """Convenience alias for ``covariance_.lag_blocks``."""
        return None if self.covariance_ is None else self.covariance_.lag_blocks

    @cross_covs.setter
    def cross_covs(self, lags):
        self.covariance_ = (None if lags is None else CovarianceEstimate(
            torch.as_tensor(lags, device=self.device, dtype=self.dtype)))

    def fit(self, X, d=None, T=None, n_init=None, *, regularization=None, reg_ops=None,
            covariance_mask='none', cross_only_lambda=0.1):
        """Fit a projection to a time series or a list of separate trials.

        Set ``regularization='kron'`` to tune a Kronecker covariance estimate.
        ``covariance_mask`` is ``'none'``, ``'emergence'`` (keep each lag block's diagonal),
        or ``'cross_only'`` (replace lagged diagonals with cross-predictable autocovariance).
        ``cross_only_lambda`` scales the ridge by mean spectral power at each frequency
        to stabilize prediction from correlated features.
        """
        return super().fit(X, d=d, T=T, n_init=n_init, regularization=regularization,
                           reg_ops=reg_ops, covariance_mask=covariance_mask,
                           cross_only_lambda=cross_only_lambda)

    def estimate_data_statistics(self, X, T=None, regularization=None, reg_ops=None, *,
                                 covariance_mask='none', cross_only_lambda=0.1):
        """Estimate the cross covariance matrix from data.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            Data to estimate the cross covariance matrix.
        T : int
            T for PI calculation (optional).
        regularization : str
            Whether to regularize cross covariance estimation.
        reg_ops : dict
            Options for cross covariance regularization.
        """
        T = self.T if T is None else T
        if T is None or T < 1:
            raise ValueError('T must be positive.')
        start = time.time()
        self._logger.info('Starting cross covariance estimate.')
        mean = (np.concatenate(X) if isinstance(X, list) or X.ndim == 3 else X).mean(
            axis=0, keepdims=True)
        settings = dict(regularization=regularization, covariance_mask=covariance_mask,
                        cross_only_lambda=cross_only_lambda)
        self.covariance_ = self._estimate(X, T, self.rng, mean=mean, reg_ops=reg_ops, **settings)
        self.T, self.T_fit, self.mean_ = T, None, mean
        self._covariance_settings = dict(settings, kron_params=self.covariance_.kron_params)
        self._training_data = X
        delta_time = round((time.time() - start) / 60., 1)
        self._logger.info('Cross covariance estimate took {:0.1f} minutes.'.format(delta_time))

        return self

    def _estimate(self, X, T, rng, **settings):
        estimate = estimate_covariance(
            X, 2 * T, chunks=self.chunk_cov_estimate, stride=self.stride, rng=rng,
            method=self.method, spectrum_repair=self.spectrum_repair, clip_floor=self.clip_floor,
            **settings)
        lags = torch.as_tensor(estimate.lag_blocks, device=self.device, dtype=self.dtype)
        factor = estimate.clip_factor
        if factor is not None:
            factor = torch.as_tensor(factor, device=self.device, dtype=self.dtype)
        return CovarianceEstimate(lags, factor, estimate.kron_params)

    def _select_projection(self, coefs, scores):
        if self.init_aggregation == 'best' or len(coefs) == 1:
            return super()._select_projection(coefs, scores)
        projector = sum(V @ V.T for V in coefs) / len(coefs)
        return scipy.linalg.eigh(projector, subset_by_index=(len(projector) - self.d_fit,
                                                               len(projector) - 1))[1]

    def _fit_projection(self, d=None, T=None, record_V=False):
        """Fit the projection matrix.

        Parameters
        ----------
        d : int
            Dimensionality of the projection (optional.)
        T : int
            T for PI calculation (optional). Default is `self.T`. If `T` is set here
            it must be less than or equal to `self.T` or self.estimate_cross_covariance() must
            be called with a larger `T`.
        record_V : bool
            If True, saves a copy of V at each optimization step. Default is False.
        """
        if d is None:
            d = self.d
        if self.cross_covs is None:
            raise ValueError('Call estimate_data_statistics() first.')
        if d is None or not 1 <= d <= self.cross_covs.shape[1]:
            raise ValueError('d must be between 1 and the number of features.')
        self.d_fit = d
        if T is None:
            T = self.T
        if T < 1:
            raise ValueError
        if (2 * T) > self.cross_covs.shape[0]:
            raise ValueError('T must less than or equal to the value when ' +
                             '`estimate_data_statistics()` was called.')
        self.T_fit = T

        covariance = self.covariance_.window(2 * T)
        N = covariance.lag_blocks.shape[1]
        V_init = init_coef(N, d, self.rng, self.init)
        loss_fn = build_loss(covariance, d, self.ortho_lambda, self.block_toeplitz)

        def f_params(v_flat, requires_grad=True):
            v_flat_torch = torch.tensor(v_flat,
                                        requires_grad=requires_grad,
                                        device=self.device,
                                        dtype=self.dtype)
            return loss_fn(v_flat_torch), v_flat_torch
        objective = ObjectiveWrapper(f_params)

        def null_callback(*args, **kwargs):
            pass

        if self.verbose or record_V:
            if record_V:
                self.V_seq = [V_init]

            def callback(v_flat, objective):
                if record_V:
                    self.V_seq.append(v_flat.reshape(N, d))
                if self.verbose:
                    loss, v_flat_torch = objective.core_computations(v_flat,
                                                                     requires_grad=False)
                    v_torch = v_flat_torch.reshape(N, d)
                    reg_val = ortho_reg_fn(self.ortho_lambda, v_torch)
                    loss = loss.detach().cpu().numpy()
                    reg_val = reg_val.detach().cpu().numpy()
                    PI = -(loss - reg_val)
                    string = "Loss {}, PI: {} nats, reg: {}"
                    self._logger.info(string.format(str(np.round(loss, 4)),
                                                    str(np.round(PI, 4)),
                                                    str(np.round(reg_val, 4))))

            callback(V_init, objective)
        else:
            callback = null_callback

        opt = minimize(objective.func, V_init.ravel(), method='L-BFGS-B', jac=objective.grad,
                       options={'disp': self.verbose, 'ftol': self.tol},
                       callback=lambda x: callback(x, objective))
        v = opt.x.reshape(N, d)

        # Orthonormalize the basis prior to returning it
        V_opt = scipy.linalg.orth(v)
        V = torch.as_tensor(V_opt, device=self.device, dtype=self.dtype)
        final_pi = covariance.predictive_information(V, block_toeplitz=self.block_toeplitz).item()
        return V_opt, final_pi

    def score(self, X=None, *, covariance_mask=None, cross_only_lambda=None,
              null_correction=None, n_nulls=100, random_state=None):
        """Score the fitted projection in nats, on training data by default.

        Mask and ridge default to the fitted settings. ``null_correction='shuffle'``
        permutes time bins jointly, while ``'feature_shuffle'`` permutes each feature
        independently. Both estimate finite-sample bias as mean null PI at the
        fixed projection and subtract it from the raw score. They use the fitted
        Kronecker parameters if applicable. Shuffling preserves the
        lengths of trials or segments when forming lag windows.
        """
        if self.coef_ is None or self.T_fit is None:
            raise ValueError('Fit a projection before scoring.')
        if null_correction not in (None, 'shuffle', 'feature_shuffle'):
            raise ValueError('null_correction must be None, shuffle, or feature_shuffle.')
        if null_correction is not None and n_nulls < 1:
            raise ValueError('n_nulls must be positive.')

        settings = self._covariance_settings.copy()
        if covariance_mask is not None:
            settings['covariance_mask'] = covariance_mask
        if cross_only_lambda is not None:
            settings['cross_only_lambda'] = cross_only_lambda
        rng = check_random_state(random_state)
        V = torch.as_tensor(self.coef_, device=self.device, dtype=self.dtype)
        n_lags = 2 * self.T_fit

        def pi(estimate):
            return estimate.window(n_lags).predictive_information(
                V, block_toeplitz=self.block_toeplitz).item()

        data = self._training_data if X is None else X
        use_fitted_covariance = X is None and settings == self._covariance_settings
        value = pi(self.covariance_ if use_fitted_covariance
                   else self._estimate(data, self.T, rng, **settings))
        if null_correction is None:
            return value

        segmented = isinstance(data, list) or data.ndim == 3
        if segmented:
            boundaries = np.cumsum([len(trial) for trial in data])[:-1]
            data = np.concatenate(data)
        nulls = []
        for _ in range(n_nulls):
            shuffled = (data[rng.permutation(len(data))] if null_correction == 'shuffle'
                        else np.column_stack([rng.permutation(column) for column in data.T]))
            if segmented:
                shuffled = np.split(shuffled, boundaries)
            nulls.append(pi(self._estimate(shuffled, self.T, rng, **settings)))
        return value - float(np.mean(nulls))

    def cross_validate(self, X, cv=5, *, mode='continuous', null_correction=None,
                       n_nulls=100, random_state=None, **fit_params):
        """Return arrays of train and held-out PI from independent fold fits.

        ``cv`` accepts a fold count, splitter, or iterable of (train, test) indices.
        Indices select time bins in ``'continuous'`` mode and whole trials in ``'trial'``
        mode. Continuous subsets are treated as single series in time order, so lag
        windows can bridge gaps. Trialized lag windows stay within each trial.
        """
        if mode == 'continuous' and isinstance(X, np.ndarray) and X.ndim == 2:
            def select(indices):
                return X[indices]
        elif mode == 'trial' and (isinstance(X, list) or X.ndim == 3):
            def select(indices):
                return [X[i] for i in indices]
        else:
            raise ValueError('Use continuous mode for a 2D array or trial mode for separate trials.')

        if isinstance(cv, (int, np.integer)):
            cv = KFold(n_splits=cv)
        splits = cv.split(X) if hasattr(cv, 'split') else cv
        train_pi, held_out_pi = [], []
        fit_rng = deepcopy(self.rng)
        score_rng = check_random_state(random_state)
        for train, test in splits:
            train, test = np.asarray(train), np.asarray(test)
            if any(idx.ndim != 1 or idx.dtype.kind not in 'iu' or idx.size == 0
                   or idx.min() < 0 or idx.max() >= len(X) or len(np.unique(idx)) != len(idx)
                   for idx in (train, test)) or np.intersect1d(train, test).size:
                raise ValueError('Fold indices must be unique, in range, and disjoint.')
            training, held_out = select(np.sort(train)), select(np.sort(test))
            model = copy(self)
            model.rng = fit_rng
            model.fit(training, **fit_params)
            options = dict(null_correction=null_correction, n_nulls=n_nulls, random_state=score_rng)
            train_pi.append(model.score(**options))
            held_out_pi.append(model.score(held_out, **options))
        if not train_pi:
            raise ValueError('cv must provide at least one split.')
        return dict(train_pi=np.asarray(train_pi), held_out_pi=np.asarray(held_out_pi))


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
        if rng_or_seed is None:
            self.rng = np.random
        elif isinstance(rng_or_seed, np.random.RandomState):
            self.rng = rng_or_seed
        else:
            self.rng = np.random.RandomState(rng_or_seed)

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
        if type(self.init) == str:
            if self.init == "random":
                V_init = self.rng.normal(0, 1, (N, d))
            elif self.init == "random_ortho":
                V_init = scipy.stats.ortho_group.rvs(N, random_state=self.rng)[:, :d]
            elif self.init == "uniform":
                V_init = np.ones((N, d)) / np.sqrt(N)
                V_init = V_init + self.rng.normal(0, 1e-3, V_init.shape)
            else:
                raise ValueError
        else:
            raise ValueError
        V_init /= np.linalg.norm(V_init, axis=0, keepdims=True)

        v = torch.tensor(V_init, requires_grad=True,
                         device=self.device, dtype=self.dtype)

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
