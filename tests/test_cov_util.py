import numpy as np
from numpy.testing import assert_allclose
import pytest
import torch

from dca.dca import init_coef
from dca import cov_util
from dca.data_util import form_lag_matrix
from dca.synth_data import gen_lorenz_data
from dca.cov_util import (calc_cross_cov_mats_from_cov,
                          calc_cov_from_cross_cov_mats,
                          calc_cross_cov_mats_from_data,
                          calc_pi_from_cross_cov_mats,
                          calc_pi_from_cross_cov_mats_block_toeplitz,
                          calc_pi_from_cov,
                          calc_pi_from_data,
                          project_cross_cov_mats,
                          toeplitzify)


@pytest.fixture
def lorenz_dataset():
    rng = np.random.RandomState(20200129)
    T, d = 20, 31
    X = rng.randn(10000, d)
    XL = gen_lorenz_data(10000)
    X[:, :3] += XL
    ccms = calc_cross_cov_mats_from_data(X, T=T)
    ccov = calc_cov_from_cross_cov_mats(ccms)
    return T, d, X, ccms, ccov


def test_T_too_large():
    """Test that an error is raised when T is too large.
    """
    X = np.random.randn(100, 5)
    T = 99
    # There are only two lag windows at this boundary; exercise the length check
    # without asking the iterative repair to solve a nearly singular projection.
    calc_cross_cov_mats_from_data(X, T, spectrum_repair='offset_spectrum')
    T = 100
    with pytest.raises(ValueError):
        calc_cross_cov_mats_from_data(X, T)


def test_cross_cov_round_trip():
    """Tests whether going from a cov to cross_cov_mats and back works.
    """
    T = 5
    N = 3
    ccms = np.random.randn(T, N, N)
    ccms[0] += ccms[0].T
    cov = calc_cov_from_cross_cov_mats(ccms)
    ccms2 = calc_cross_cov_mats_from_cov(cov, T, N)
    assert_allclose(ccms, ccms2)


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_extract_lag_blocks_preserves_tensor_dtype_and_device(device):
    T, N = 5, 3
    cov = np.random.RandomState(0).normal(size=(T * N, T * N)).T
    expected = toeplitzify(cov, T, N)[:, :N].reshape(T, N, N)
    assert_allclose(calc_cross_cov_mats_from_cov(cov, T, N), expected)

    tensor = torch.tensor(cov, dtype=torch.float64, device=device, requires_grad=True)
    lags = calc_cross_cov_mats_from_cov(tensor, T, N)
    torch.testing.assert_close(lags, tensor.new_tensor(expected))
    lags.sum().backward()
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_cross_cov_mats_from_data_chunks_2d():
    """Test whether chunking the lagged matrix gives the same cross covariance matrices
    with 2d inputs."""
    np.random.seed(0)
    cov = np.random.randn(10, 10)
    cov = cov.T.dot(cov) + np.eye(10)
    X = np.random.multivariate_normal(np.zeros(10), cov, size=10000)
    ccms = calc_cross_cov_mats_from_data(X, 3, chunks=10)
    ccms2 = calc_cross_cov_mats_from_data(X, 3)
    assert_allclose(ccms, ccms2, rtol=1e-2)


def test_cross_cov_mats_from_data_chunks_3d():
    """Test whether chunking the lagged matrix gives the same cross covariance matrices
    with 3d inputs."""
    np.random.seed(1)
    cov = np.random.randn(10, 10)
    cov = cov.T.dot(cov) + np.eye(10)
    X = np.random.multivariate_normal(np.zeros(10), cov, size=10000)
    X = X.reshape(2, 5000, -1)
    ccms = calc_cross_cov_mats_from_data(X, 3, chunks=10)
    ccms2 = calc_cross_cov_mats_from_data(X, 3)
    assert_allclose(ccms, ccms2, rtol=1e-2)


@pytest.mark.parametrize('mean', [None, np.array([0., 1.])])
def test_covariance_centering_across_input_formats(mean):
    X = np.random.RandomState(7).normal(size=(20, 2)) + np.array([2., -3.])
    center = X.mean(axis=0) if mean is None else mean
    windows = form_lag_matrix(X - center, 3)
    expected = calc_cross_cov_mats_from_cov(windows.T @ windows / (len(windows) - 1), 3, 2)
    for data, chunks in [(X, None), ([X], None), (X, 2), ([X], 2)]:
        assert_allclose(calc_cross_cov_mats_from_data(data, 3, mean=mean, chunks=chunks), expected)


def test_compare_ccm_cov_pi(lorenz_dataset):
    """Test whether calculating PI from cross cov mats versus a cov mat
    gives equivalent PI."""
    _, _, _, ccms, ccov = lorenz_dataset
    assert_allclose(calc_pi_from_cross_cov_mats(ccms), calc_pi_from_cov(ccov))
    tccms = torch.tensor(ccms)
    tccov = torch.tensor(ccov)
    assert torch.allclose(calc_pi_from_cross_cov_mats(tccms), calc_pi_from_cov(tccov))
    assert_allclose(calc_pi_from_cross_cov_mats(ccms),
                    calc_pi_from_cov(tccov).numpy())


def test_compare_ccm_data_pi(lorenz_dataset):
    """Test whether calculating PI from cross cov mats versus data
    gives equivalent PI."""
    T, d, X, ccms, _ = lorenz_dataset
    assert_allclose(calc_pi_from_cross_cov_mats(ccms), calc_pi_from_data(X, T))


def test_compare_ccm_block_toeplitz_pi(lorenz_dataset):
    """Test whether calculating PI from cross cov mats with and without
    the block-Toeplitz algorithm gives the same value."""
    _, _, _, ccms, _ = lorenz_dataset
    assert_allclose(calc_pi_from_cross_cov_mats(ccms),
                    calc_pi_from_cross_cov_mats_block_toeplitz(ccms))
    tccms = torch.tensor(ccms)
    assert torch.allclose(calc_pi_from_cross_cov_mats(tccms),
                          calc_pi_from_cross_cov_mats_block_toeplitz(tccms))
    assert_allclose(calc_pi_from_cross_cov_mats(ccms),
                    calc_pi_from_cross_cov_mats_block_toeplitz(tccms).numpy())


def test_compare_ccm_block_toeplitz_pi_grads(lorenz_dataset):
    """Test whether calculating the grad of PI from cross cov mats with and without
    the block-Toeplitz algorithm gives the same value."""
    _, d, _, ccms, _ = lorenz_dataset
    assert_allclose(calc_pi_from_cross_cov_mats(ccms),
                    calc_pi_from_cross_cov_mats_block_toeplitz(ccms))
    tccms = torch.tensor(ccms)
    rng = np.random.RandomState(202001291)
    proj = rng.randn(d, 3)
    tproj = torch.tensor(proj, requires_grad=True)
    PI = calc_pi_from_cross_cov_mats(tccms, tproj)
    PI.backward()
    grad = tproj.grad
    tproj = torch.tensor(proj, requires_grad=True)
    PI_BT = calc_pi_from_cross_cov_mats_block_toeplitz(tccms, tproj)
    PI_BT.backward()
    grad_BT = tproj.grad

    assert torch.allclose(grad, grad_BT)


def test_projected_cov_calc(lorenz_dataset):
    """Test the project_cross_cov_mats function by also directly projecting
    the data."""
    rng = np.random.RandomState(20200226)
    T, d, X, _, _ = lorenz_dataset
    X = X[:, :3]
    N = 3
    d = 2
    T = 6
    V = init_coef(N, d, rng, 'random_ortho')
    tV = torch.tensor(V)

    ccms = calc_cross_cov_mats_from_data(X, T)
    tccms = torch.tensor(ccms)
    pccms = project_cross_cov_mats(ccms, V)
    cov = calc_cov_from_cross_cov_mats(pccms)

    XL = form_lag_matrix(X - X.mean(axis=0), T)
    big_V = np.zeros((T * N, T * d))
    for ii in range(T):
        big_V[ii * N:(ii + 1) * N, ii * d:(ii + 1) * d] = V
    Xp = XL.dot(big_V)
    cov2 = (Xp.T @ Xp) / (len(Xp) - 1)
    cov2 = toeplitzify(cov2, T, d)
    assert_allclose(cov, cov2)

    tpccms = project_cross_cov_mats(tccms, tV)
    tcov = calc_cov_from_cross_cov_mats(tpccms)
    assert torch.allclose(tcov, torch.tensor(cov2))
    assert_allclose(tcov.numpy(), cov2)


def test_projection_keeps_odd_number_of_lags():
    rng = np.random.RandomState(0)
    lags, proj = rng.normal(size=(5, 3, 3)), rng.normal(size=(3, 2))
    expected = np.stack([proj.T @ lag @ proj for lag in lags])
    assert_allclose(project_cross_cov_mats(lags, proj), expected)
    tensor_lags = torch.tensor(lags)
    torch.testing.assert_close(project_cross_cov_mats(tensor_lags, proj), tensor_lags.new_tensor(expected))


def test_regularize_cov(lorenz_dataset):
    _, _, X, _, _ = lorenz_dataset
    X = X[:, :3]
    calc_cross_cov_mats_from_data(X, 5, regularization='kron',
                                  reg_ops={'num_folds': 3})


@pytest.mark.parametrize('mean', [None, 0.])
def test_kron_cv_centers_validation_using_training_bins(monkeypatch, mean):
    rng = np.random.RandomState(4)
    trials = [rng.normal(size=(9, 2)), rng.normal(size=(9, 2)) + 5.]
    starts = np.array([0, 2, 3, 6])
    bins = starts[:, None] + np.arange(3)
    windows = [trial[bins].reshape(4, 6) for trial in trials]
    validation_moments = []

    def record_likelihood(covariance, sample_covariance, num_samples):
        validation_moments.append(sample_covariance)
        return 0.

    monkeypatch.setattr(cov_util, 'gaussian_log_likelihood', record_likelihood)
    cov_util.cv_toeplitz(np.concatenate(windows), 3, 2, [1], [1.], [0.1],
                        num_folds=2, segment_lengths=[4, 4],
                        window_starts=np.r_[starts, starts + len(trials[0])], mean=mean)

    assert len(validation_moments) == 2
    for held_out, observed in enumerate(validation_moments):
        center = trials[1 - held_out][np.unique(bins)].mean(axis=0) if mean is None else mean
        centered = (trials[held_out][bins] - center).reshape(4, 6)
        assert_allclose(observed, centered.T @ centered / len(centered))


def test_toeplitz_spectrum_repair():
    from dca.cov_util import clip_spectrum_and_toeplitz, offset_spectrum

    cov = np.array([[1., 2.], [2., 1.]])
    floor = 0.1
    repaired = clip_spectrum_and_toeplitz(cov, 2, 1, floor)
    assert_allclose(repaired, [[1.55, 1.45], [1.45, 1.55]], atol=1e-7)
    assert np.linalg.eigvalsh(repaired)[0] >= floor
    offset_spectrum(cov, floor)
    assert_allclose(cov, [[2.1, 2.], [2., 2.1]])


def test_stride_pi(lorenz_dataset):
    _, _, X, _, _ = lorenz_dataset
    X = X[:, :3]
    pi = calc_pi_from_data(X, 4)
    pi2 = calc_pi_from_data(X, 4, stride=2)
    assert pi != pi2
    pi2 = calc_pi_from_data(X, 4, stride=.5)
    assert pi != pi2
