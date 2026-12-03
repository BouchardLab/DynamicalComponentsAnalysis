import numpy as np
from numpy.testing import assert_allclose
import pytest

from dca import (DynamicalComponentsAnalysis as DCA,
                 DynamicalComponentsAnalysisFFT as DCAFFT, estimate_covariance)
from dca.cov_util import calc_cov_from_cross_cov_mats, calc_pi_from_cov, calc_pi_from_data
from dca.knn import DynamicalComponentsAnalysisKNN as DCAKNN
from dca.synth_data import gen_lorenz_data


@pytest.fixture
def noise_dataset():
    X = np.random.randn(333, 10)
    return X


@pytest.fixture
def lorenz_dataset():
    X = gen_lorenz_data(10000)
    return X


def test_DCA(noise_dataset):
    """Test that a DCA model can be fit with no errors.
    """
    X = noise_dataset
    model = DCA(d=3, T=10)
    model.fit(X)
    assert_allclose(X.mean(axis=0, keepdims=True), model.mean_)
    model.transform(X)
    model.fit_transform(X)
    model.score()

    model = DCA(d=3, T=10, n_init=2)
    model.fit(X)
    model.score()
    model.score(X)

    model = DCA(d=3, T=10, verbose=True)
    model.fit(X)

    model = DCA(d=3, T=10, block_toeplitz=False)
    model.fit(X)


def test_DCA_variable_d(noise_dataset):
    """Test that the DCA projection can be refit with different d.
    """
    X = noise_dataset
    model = DCA(d=3, T=10)
    model.estimate_data_statistics(X)
    model.fit_projection()
    assert model.coef_.shape[1] == 3
    assert model.d_fit == 3
    model.fit_projection(d=2)
    assert model.coef_.shape[1] == 2
    assert model.d_fit == 2


def test_DCA_variable_T(noise_dataset):
    """Test that the DCA projection can be refit with different d.
    """
    X = noise_dataset
    model = DCA(d=3, T=10)
    model.estimate_data_statistics(X)
    model.rng = np.random.RandomState(0)
    model.fit_projection()
    assert model.T_fit == 10
    c0 = model.coef_.copy()
    model.rng = np.random.RandomState(0)
    model.fit_projection()
    c1 = model.coef_.copy()
    model.rng = np.random.RandomState(0)
    model.fit_projection(T=5)
    assert model.T_fit == 5
    c2 = model.coef_.copy()
    assert_allclose(c0, c1)
    assert not np.allclose(c0, c2)
    with pytest.raises(ValueError):
        model.fit_projection(T=11)


def test_DCA_short(noise_dataset):
    """Test that a DCA model raises an error when T would break chunking.
    """
    X = noise_dataset
    model = DCA(d=3, T=20)
    model.fit(X)

    with pytest.raises(ValueError):
        model = DCA(d=3, T=20, chunk_cov_estimate=10)
        model.fit(X)

    model = DCA(d=3, T=20, chunk_cov_estimate=2)
    model.fit(X)


def test_init(noise_dataset):
    X = noise_dataset
    model = DCA(d=3, T=10, init='random')
    model.fit(X)
    model = DCA(d=3, T=10, init='uniform')
    model.fit(X)


def test_input_type():
    """Test that a list of 2d arrays or a 3d array work.
    """
    model = DCA(d=3, T=10)

    X = [np.random.randn(1000, 10) for ii in range(3)]
    model.fit(X)
    assert_allclose(np.concatenate(X).mean(axis=0, keepdims=True), model.mean_)
    model.transform(X)
    model.fit_transform(X)

    X = np.random.randn(3, 1000, 10)
    model.fit(X)
    model.transform(X)
    model.fit_transform(X)


def test_DCAFFT(noise_dataset):
    """Test that a DCAFFT model can be fit with no errors.
    """
    X = noise_dataset
    model = DCAFFT(d=1, T=10)
    model.fit(X)
    model.transform(X)
    model.fit_transform(X)
    model.score(X)


def test_DCAFFT_error(noise_dataset):
    """Test that a DCAFFT raises an error for d>1.
    """
    with pytest.raises(ValueError):
        X = noise_dataset
        model = DCAFFT(d=2, T=10)
        model.fit(X)


@pytest.mark.xfail
def test_DCAKNN(noise_dataset):
    """Test that a DCAKNN model can be fit with no errors.
    """
    X = noise_dataset
    model = DCAKNN(d=1, T=10)
    model.fit(X)
    model.transform(X)
    model.fit_transform(X)


def test_stride_DCA(lorenz_dataset):
    """Check that deterministic and random strides work for DCA.
    """
    X = lorenz_dataset
    model = DCA(T=1)
    model.estimate_data_statistics(X)
    ccms1 = model.cross_covs.numpy()

    model = DCA(T=1, stride=2)
    model.estimate_data_statistics(X)
    ccms2 = model.cross_covs.numpy()
    assert not np.allclose(ccms1, ccms2)
    assert_allclose(ccms1, ccms2, atol=5e-2)

    model = DCA(T=1, stride=.5, rng_or_seed=0)
    model.estimate_data_statistics(X)
    ccms2 = model.cross_covs.numpy()
    assert not np.allclose(ccms1, ccms2)
    assert_allclose(ccms1, ccms2, atol=5e-2)

    model = DCA(T=1, stride=.5, rng_or_seed=1)
    model.estimate_data_statistics(X)
    ccms1 = model.cross_covs.numpy()
    assert not np.allclose(ccms1, ccms2)
    assert_allclose(ccms1, ccms2, atol=5e-2)

    model = DCA(T=1, stride=.5, rng_or_seed=1)
    model.estimate_data_statistics(X)
    ccms2 = model.cross_covs.numpy()
    assert_allclose(ccms1, ccms2)


def test_DCA_validation_score(lorenz_dataset):
    """Check that score() returns the same value for the training data using the
    default value of None or passing in the training data.
    """
    X = lorenz_dataset
    model = DCA(T=5, d=2)
    model.fit(X)
    assert_allclose(model.score(), model.score(X))

    model.fit_projection(T=3)
    assert_allclose(model.score(), model.score(X))


@pytest.mark.parametrize('repair', ['clip_spectrum', 'clip_spectrum_and_toeplitz', 'offset_spectrum'])
def test_public_covariance_matches_fit(repair):
    X = np.random.RandomState(7).normal(size=(80, 4))
    options = {} if repair == 'clip_spectrum' else dict(spectrum_repair=repair)
    model = DCA(d=2, T=3, n_init=1, clip_floor=1., block_toeplitz=True,
                rng_or_seed=0, **options).fit(X)
    estimate = estimate_covariance(X, 6, clip_floor=1., **options)
    dense = estimate.to_dense()
    assert_allclose(dense, model.covariance_.to_dense().numpy())
    assert_allclose(estimate.window(4).to_dense(), dense[:16, :16])
    if repair == 'clip_spectrum':
        raw = calc_cov_from_cross_cov_mats(estimate.lag_blocks)
        values, vectors = np.linalg.eigh(raw)
        assert estimate.clip_factor.shape[-1] > 0
        assert_allclose(dense, (vectors * np.maximum(values, 1.)) @ vectors.T, atol=1e-14)
    else:
        assert estimate.clip_factor is None
    projection = np.kron(np.eye(6), model.coef_)
    projected = projection.T @ dense @ projection
    assert_allclose(estimate.to_dense(model.coef_), projected, atol=1e-14)
    expected = calc_pi_from_cov(projected)
    assert_allclose(model.score(), expected)
    assert_allclose(calc_pi_from_data(X, 6, model.coef_, clip_floor=1., **options), expected)


def test_masks_and_shuffle_score():
    rng = np.random.RandomState(4)
    latent = np.cumsum(rng.normal(size=160))
    X = latent[:, None] + rng.normal(size=(160, 3))
    model = DCA(d=1, T=2, n_init=1, rng_or_seed=0).fit(X, covariance_mask='emergence')
    lags = model.cross_covs.numpy()
    assert_allclose(lags, lags * np.eye(3))

    rng = np.random.RandomState(5)
    raw = model.score(X, covariance_mask='cross_only')
    nulls = [model.score(X[rng.permutation(len(X))], covariance_mask='cross_only') for _ in range(3)]
    assert_allclose(model.score(X, covariance_mask='cross_only', null_correction='shuffle',
                                n_nulls=3, random_state=5), raw - np.mean(nulls))


def test_continuous_fold_scores_match_direct_indexing():
    X = np.random.RandomState(0).normal(size=(18, 3))
    train = np.r_[0:4, 14:18]
    test = np.arange(4, 14)
    model = DCA(d=1, T=2, n_init=1, rng_or_seed=1)
    scores = model.cross_validate(X, cv=[(train, test)])
    model.fit(X[train])
    assert_allclose(scores['train_pi'], [model.score()])
    assert_allclose(scores['held_out_pi'], [model.score(X[test])])


def test_fold_scores_and_kron_trials(monkeypatch):
    from dca import cov_util

    X = np.random.RandomState(0).normal(size=(3, 32, 3))
    original_cv = cov_util.cv_toeplitz
    window_counts = []

    def track_cv(windows, *args, **kwargs):
        window_counts.append(len(windows))
        return original_cv(windows, *args, **kwargs)

    monkeypatch.setattr(cov_util, 'cv_toeplitz', track_cv)
    model = DCA(d=1, T=2, n_init=2, init_aggregation='projector_mean', rng_or_seed=1)
    scores = model.cross_validate(X, cv=[([0, 2], [1])], mode='trial',
                                  regularization='kron', reg_ops={'num_folds': 2},
                                  null_correction='feature_shuffle', n_nulls=2, random_state=3)
    assert window_counts == [2 * (32 - 4 + 1)]
    assert model.coef_ is None
    assert scores.keys() == {'train_pi', 'held_out_pi'}
    assert all(values.shape == (1,) and np.isfinite(values).all() for values in scores.values())
