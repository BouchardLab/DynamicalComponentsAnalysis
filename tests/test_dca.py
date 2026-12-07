import numpy as np
from numpy.testing import assert_allclose
import pytest

from dca import (DynamicalComponentsAnalysis as DCA,
                 DynamicalComponentsAnalysisFFT as DCAFFT, CovarianceEstimate, estimate_covariance)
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


@pytest.mark.parametrize('override', [None, False, True])
def test_block_toeplitz_uses_projection_dimensions(monkeypatch, override):
    # Record the algorithm selection without evaluating large log determinants.
    calls = []

    def record_pi(self, proj, *, block_toeplitz):
        calls.append(block_toeplitz)
        return (0 * proj).sum()

    monkeypatch.setattr(CovarianceEstimate, 'predictive_information', record_pi)
    lags = np.repeat(np.eye(41)[None], 22, axis=0)
    model = DCA(covariance='precomputed', rng_or_seed=2, block_toeplitz=override)
    model.fit(CovarianceEstimate(lags), d=41, T=11)
    model.score()
    assert set(calls) == {True if override is None else override}

    for d, T in [(40, 11), (41, 10)]:
        calls.clear()
        model.fit_projection(d=d, T=T)
        model.score()
        assert set(calls) == {False if override is None else override}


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

    raw = model.score(X, covariance_mask='cross_only')
    nulls = [model.score(X[np.random.default_rng([5, j]).permutation(len(X))],
                         covariance_mask='cross_only') for j in range(3)]
    assert_allclose(model.score(X, covariance_mask='cross_only', null_correction='shuffle',
                                n_nulls=3, random_state=5), raw - np.mean(nulls))


@pytest.mark.parametrize('null', ['shuffle', 'feature_shuffle'])
def test_null_covariances_by_index_keep_trial_boundaries(null):
    from dca import null_covariances

    X = np.random.default_rng(32).normal(size=(90, 3))
    parts = [X[:20], X[20:]]
    calls = []

    def estimate(draw):
        calls.append([len(trial) for trial in draw])
        return estimate_covariance(draw, 4)

    stream = null_covariances(parts, estimate, null=null, seed=7, draw_indices=[4, 0, 2])
    assert not calls
    j, estimate4 = next(stream)
    assert j == 4 and calls == [[20, 70]]
    unordered = dict(stream)
    unordered[4] = estimate4
    assert list(unordered) == [0, 2, 4] and len(calls) == 3
    for j in (0, 2, 4):
        rng = np.random.default_rng([7, j])
        draw = (X[rng.permutation(len(X))] if null == 'shuffle'
                else np.array([rng.permutation(feature) for feature in X.T]).T)
        expected = estimate_covariance([draw[:20], draw[20:]], 4)
        assert_allclose(unordered[j].to_dense(), expected.to_dense())
        chunk = dict(null_covariances(parts, estimate, null=null, seed=7, draw_indices=[j]))
        assert_allclose(chunk[j].to_dense(), expected.to_dense())


def test_score_with_callable_null_reuses_raw_training_covariance(monkeypatch):
    X = np.random.default_rng(51).normal(size=(120, 4))
    model = DCA(d=2, T=2, rng_or_seed=0).fit(X)
    T = model.T_cov_
    calls = []

    def reverse_or_shift(rows, rng):
        return np.roll(rows[::-1], rng.integers(len(rows)), axis=0)

    estimate = model._estimate

    def count(rows, *args, **kwargs):
        calls.append(rows)
        return estimate(rows, *args, **kwargs)

    monkeypatch.setattr(model, '_estimate', count)
    value = model.score(null_correction=reverse_or_shift, n_nulls=3, random_state=33)
    assert len(calls) == 3
    expected = []
    for j, rows in enumerate(calls):
        assert_allclose(rows, reverse_or_shift(X, np.random.default_rng([33, j])))
        expected.append(estimate_covariance(rows, 2 * T).predictive_information(model.coef_))
    assert_allclose(value, model.score() - np.mean(expected))


def test_precomputed_covariance_restarts_and_aggregation():
    X = np.random.RandomState(2).normal(size=(80, 4))
    estimate = estimate_covariance(X, 4, clip_floor=1.)
    best = DCA(d=2, T=2, n_init=3, rng_or_seed=1, covariance='precomputed').fit(estimate)
    mean = DCA(d=2, n_init=3, rng_or_seed=1, init_aggregation='projector_mean',
               covariance='precomputed')
    with pytest.raises(ValueError, match='Set T to a positive integer'):
        mean.fit(estimate)
    with pytest.raises(TypeError, match='requires a CovarianceEstimate'):
        best.fit(X)
    with pytest.raises(TypeError, match="Use covariance='precomputed'"):
        DCA(d=2, T=2).fit(estimate)
    mean.fit(estimate, T=2, mean=X.mean(0))
    projections, scores = zip(*best.restarts_)
    assert len(scores) == 3
    assert_allclose(scores, [estimate.predictive_information(V) for V in projections])
    assert_allclose(best.coef_, projections[np.argmax(scores)])
    assert_allclose(best.score(), max(scores))
    assert_allclose(best.score(estimate), max(scores))
    with pytest.raises(ValueError, match='training mean'):
        best.transform(X)
    with pytest.raises(ValueError, match='Specify covariance_mask'):
        best.score(X)
    assert_allclose(best.score(X, covariance_mask='none'),
                    estimate_covariance(X, 4).predictive_information(best.coef_))
    coefs, mean_scores = zip(*mean.restarts_)
    assert_allclose(coefs, projections)
    assert_allclose(mean_scores, scores)
    _, vectors = np.linalg.eigh(np.mean([V @ V.T for V in projections], axis=0))
    V = vectors[:, -2:]
    assert_allclose(mean.coef_ @ mean.coef_.T, V @ V.T, atol=1e-10)
    assert_allclose(mean.transform(X), (X - X.mean(0)) @ mean.coef_)

    covariance = best.covariance_
    with pytest.raises(ValueError, match='T=2 requires 4 lag blocks, but the estimate has 2'):
        best.fit(estimate.window(2))
    assert best.T == 2 and best.covariance_ is covariance
    assert_allclose(best.coef_, projections[np.argmax(scores)])

    best.fit(estimate.window(2), T=1)
    assert best.T == 2 and best.T_fit == best.T_cov_ == 1
    assert len(best.restarts_) == 3
    with pytest.raises(ValueError, match='Pass X to score'):
        best.score(null_correction='shuffle')
    raw = DCA(d=2, T=2)
    raw.estimate_data_statistics(X, T=1)
    assert raw.T_cov_ == 1 and len(raw.covariance_.lag_blocks) == 2
    mean.fit(estimate, T=2)
    assert mean.mean_ is None
