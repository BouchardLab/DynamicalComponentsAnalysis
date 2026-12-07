import logging
import time
import numpy as np
import scipy.stats
from sklearn.utils import check_random_state

import torch


__all__ = ['BaseComponentsAnalysis',
           'SingleProjectionComponentsAnalysis',
           'ortho_reg_fn',
           'init_coef']


logging.basicConfig()


def ortho_reg_fn(ortho_lambda, *Vs):
    """Penalize departures from orthonormal columns in the projection matrices.

    Parameters
    ----------
    ortho_lambda : float
        Regularization hyperparameter.
    Vs : np.ndarrays or torch.Tensors, shape (N, d)
        Matrices whose columns are basis vectors.

    Returns
    -------
    penalty : float or torch.Tensor
        ``ortho_lambda`` times the summed squared deviation of each ``V.T @ V``
        from the identity.
    """
    penalty = 0
    for V in Vs:
        if isinstance(V, torch.Tensor):
            identity = torch.eye(V.shape[1], device=V.device, dtype=V.dtype)
            term = torch.sum((V.T @ V - identity)**2)
        else:
            term = np.sum((V.T @ V - np.eye(V.shape[1]))**2)
        penalty = penalty + ortho_lambda * term
    return penalty


class ObjectiveWrapper:
    """Share loss and gradient computations for ioDCA optimizers.

    Parameters
    ----------
    f_params : callable
        Function of the flattened parameters (and any further arguments) that
        returns ``(loss, params_torch)``, the loss tensor and the parameter tensor
        it was computed from.
    """

    def __init__(self, f_params):
        self.common_computations = None
        self.params = None
        self.f_params = f_params
        self.n_f = 0
        self.n_g = 0
        self.n_c = 0

    def core_computations(self, *args, **kwargs):
        """Compute the loss and parameter tensor, reusing them for repeated parameters.

        Parameters
        ----------
        args
            The flattened parameters, then any other arguments that ``f_params`` needs.
        kwargs
            Keyword arguments for ``f_params``.
        """
        params = args[0]
        if not np.array_equal(params, self.params):
            self.n_c += 1
            self.common_computations = self.f_params(*args, **kwargs)
            self.params = params.copy()
        return self.common_computations

    def func(self, *args):
        """Calculate and return the loss.

        Parameters
        ----------
        args
            The flattened parameters, then any other arguments that ``f_params`` needs.
        """
        self.n_f += 1
        loss, _ = self.core_computations(*args)
        return loss.detach().cpu().numpy().astype(float)

    def grad(self, *args):
        """Calculate and return the gradient of the loss.

        Parameters
        ----------
        args
            The flattened parameters, then any other arguments that ``f_params`` needs.
        """
        self.n_g += 1
        loss, params_torch = self.core_computations(*args)
        loss.backward(retain_graph=True)
        grad = params_torch.grad
        return grad.detach().cpu().numpy().astype(float)


def init_coef(N, d, rng, init):
    """Initialize a projection coefficent matrix.

    Parameters
    ----------
    N : int
        Original dimensionality.
    d : int
        Projected dimensionality.
    rng : np.random.RandomState
        Random state for generation.
    init : str or ndarray
        Initialization type.
    """
    if type(init) == str:
        if init == "random":
            V_init = rng.normal(0, 1, (N, d))
        elif init == "random_ortho":
            V_init = (np.ones((1, 1)) if N == 1 else
                      scipy.stats.ortho_group.rvs(N, random_state=rng)[:, :d])
        elif init == "uniform":
            V_init = np.ones((N, d)) / np.sqrt(N)
            V_init = V_init + rng.normal(0, 1e-3, V_init.shape)
        else:
            raise ValueError
    elif isinstance(init, np.ndarray):
        V_init = init.copy()
    else:
        raise ValueError
    V_init /= np.linalg.norm(V_init, axis=0, keepdims=True)
    return V_init


class BaseComponentsAnalysis(object):
    """Common estimator settings and interface for components analysis.

    Parameters
    ----------
    T : int or None
        Default time window size. The concrete estimator defines its units.
    init : str or ndarray
        Initialization method or initial coefficients accepted by the estimator.
    n_init : int
        Number of projection fits with independent initializations.
    stride : int or float
        Step between lagged samples, or a fraction for random subsampling.
    chunk_cov_estimate : int or None
        Number of chunks for covariance estimation, or None to use the full series.
    tol : float
        Optimization stopping tolerance.
    verbose : bool
        Log covariance estimation and optimization progress.
    device : str
        Device for PyTorch computations.
    dtype : torch.dtype
        Floating-point type for PyTorch computations.
    rng_or_seed : None, int, or numpy.random.RandomState
        Random state or seed for sampling and projection initialization.
    """

    def __init__(self, T=None, init="random_ortho", n_init=1, stride=1,
                 chunk_cov_estimate=None, tol=1e-6, verbose=False, device="cpu",
                 dtype=torch.float64, rng_or_seed=None):
        self.T = T
        self.T_fit = None
        self.init = init
        self.n_init = n_init
        self.stride = stride
        self.chunk_cov_estimate = chunk_cov_estimate
        self.tol = tol
        self.verbose = verbose
        self._logger = logging.getLogger('Model')
        if verbose:
            self._logger.setLevel(logging.DEBUG)
        else:
            self._logger.setLevel(logging.WARNING)
        self.device = device
        self.dtype = dtype
        self.mean_ = None
        self.rng = check_random_state(rng_or_seed)

    def estimate_data_statistics(self):
        """Estimate the data statistics needed for projection fitting.
        """
        raise NotImplementedError

    def _fit_projection(self):
        """Fit the a single round of projections.
        """
        raise NotImplementedError

    def fit_projection(self):
        """Fit the projections, with `n_init` restarts.
        """
        raise NotImplementedError

    def fit(self):
        """Estimate the data statistics and fit the projections.
        """
        raise NotImplementedError

    def transform(self):
        """Project the data onto the components after removing the training
        mean.
        """
        raise NotImplementedError

    def fit_transform(self, X, d=None, T=None, n_init=None, *args, **kwargs):
        """Estimate the data statistics and fit the projection matrix. Then
        project the data onto the components.
        """
        raise NotImplementedError

    def score(self):
        """Calculate the score of the data.
        """
        raise NotImplementedError('Classes should implement `score`.')


class SingleProjectionComponentsAnalysis(BaseComponentsAnalysis):
    """Fit and apply one projection, with optional optimization restarts.

    Parameters
    ----------
    d : int or None
        Default number of projection components. A fit can supply its own dimension.

    See Also
    --------
    BaseComponentsAnalysis : Shared constructor parameters.
    """

    def __init__(self, d=None, T=None, init="random_ortho", n_init=1, stride=1,
                 chunk_cov_estimate=None, tol=1e-6, verbose=False, device="cpu",
                 dtype=torch.float64, rng_or_seed=None):

        super(SingleProjectionComponentsAnalysis,
              self).__init__(T=T, init=init, n_init=n_init, stride=stride,
                             chunk_cov_estimate=chunk_cov_estimate, tol=tol,
                             verbose=verbose, device=device, dtype=dtype, rng_or_seed=rng_or_seed)

        self.d = d
        self.d_fit = None
        self.coef_ = None
        self.restarts_ = []

    def fit_projection(self, d=None, T=None, n_init=None, **kwargs):
        """Fit a projection and save (projection, score) pairs in draw order.

        By default, use the estimator's dimension and number of restarts and
        the window used to estimate the covariance.

        Parameters
        ----------
        d : int, optional
            Dimensionality of the projection. Default is ``self.d``.
        T : int, optional
            PI half-window. It must not exceed the window the covariance was
            estimated for. Default is that window.
        n_init : int, optional
            Number of random restarts. Default is ``self.n_init``.
        kwargs
            Passed to ``_fit_projection`` for each restart.
        """
        n_init = self.n_init if n_init is None else n_init
        if (isinstance(n_init, (bool, np.bool_))
                or not isinstance(n_init, (int, np.integer)) or n_init < 1):
            raise ValueError('n_init must be a positive integer.')
        old_fit_dimensions = self.d_fit, self.T_fit
        restarts = []
        try:
            for index in range(1, n_init + 1):
                start = time.time()
                self._logger.info('Starting projection fit %d of %d.', index, n_init)
                restarts.append(self._fit_projection(d=d, T=T, **kwargs))
                self._logger.info('Projection fit %d of %d took %.1f minutes.',
                                  index, n_init, (time.time() - start) / 60)
            self.coef_ = self._select_projection(*zip(*restarts))
        except Exception:
            self.d_fit, self.T_fit = old_fit_dimensions
            raise
        self.restarts_ = restarts

    def _select_projection(self, coefs, scores):
        return coefs[np.argmax(scores)]

    def fit(self, X, d=None, T=None, n_init=None, *args, **kwargs):
        """Estimate covariance from samples, then fit a projection.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            A (time, features) series, or separate trials as a list of 2-D arrays
            or a 3-D array.
        d : int, optional
            Dimensionality of the projection. Default is ``self.d``.
        T : int, optional
            PI half-window. Default is ``self.T``.
        n_init : int, optional
            Number of random restarts. Default is ``self.n_init``.
        args, kwargs
            Passed to ``estimate_data_statistics``.
        """
        self.estimate_data_statistics(X, T=T, *args, **kwargs)
        self.fit_projection(d=d, n_init=n_init)
        return self

    def transform(self, X):
        """Center samples using the training mean and project onto the fitted basis.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            Samples with the training features in the last axis: a 2-D series,
            a 3-D array of trials, or a list of 2-D trials.

        Returns
        -------
        Y : ndarray or list of ndarrays
            The projected samples, in the layout of ``X``, with ``d`` features.
        """
        if self.coef_ is None:
            raise ValueError('Fit a projection before transforming data.')
        if self.mean_ is None:
            raise ValueError('Pass the training mean to fit() before transforming data.')
        if isinstance(X, list):
            return [(trial - self.mean_).dot(self.coef_) for trial in X]
        return (X - self.mean_).dot(self.coef_)

    def fit_transform(self, X, d=None, T=None, n_init=None, *args, **kwargs):
        """Fit a projection and apply it to the training samples.

        Parameters
        ----------
        X : ndarray or list of ndarrays
            Training samples, as for ``fit``.
        d, T, n_init, args, kwargs
            As for ``fit``.

        Returns
        -------
        Y : ndarray or list of ndarrays
            ``transform(X)`` after fitting.
        """
        self.fit(X, d=d, T=T, n_init=n_init, *args, **kwargs)
        return self.transform(X)
