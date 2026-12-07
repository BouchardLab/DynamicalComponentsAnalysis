# DCA API changes

Temporary review note. Remove this file before merging into `main`.

- **Positive semidefinite covariance.** The estimated window covariance can have negative eigenvalues. The default `spectrum_repair="clip_spectrum"` replaces every eigenvalue below `clip_floor`, including negative ones, with the floor. This makes the matrix positive semidefinite (in fact, positive definite with a positive floor). `"clip_spectrum_and_toeplitz"` also enforces block-Toeplitz structure, and `"offset_spectrum"` raises all eigenvalues by the same amount when needed. `clip_floor` defaults to `1e-6` and can be a function of the lag-zero covariance.
- **Covariance masks.** Use `covariance_mask="none"` for the full population. Use `"emergence"` to fit DCA using only individual-unit statistics, keeping each unit's autocovariance and removing cross-unit entries at every lag. Use `"cross_only"` to focus the fit on shared population dynamics, keeping cross-unit entries and retaining only the part of each unit's nonzero-lag autocovariance that other units can predict (see below). Masks run before eigenvalue flooring, and scoring inherits the fit settings unless overridden.
- **Shuffle correction.** Shuffling destroys the original time order, so any PI measured on the shuffled data estimates finite-sample bias at the fixed projection. Choose `null_correction="shuffle"` (permute time bins jointly) or `"feature_shuffle"` (permute each feature independently) in `.score()`. The reported corrected PI is raw PI minus mean shuffled PI (`n_nulls=100` by default).
- **Folds.** Supply the training rows to `fit()` and the held-out rows to `score()`. A 2-D input represents a continuous series in the supplied order. A list of independent trials keeps lag windows within each trial. With `regularization="kron"`, training-fold settings are reused for held-out scores and nulls.
- **Initializations.** `n_init=1` by default. `restarts_` records each projection and its training PI in draw order. With multiple starts, `init_aggregation="best"` selects the highest-PI fit for `coef_` and `"projector_mean"` averages the subspace projectors.
- **Inspecting and reusing covariance.** `estimate_covariance(X, T=10)` uses a 10-bin joint window, equivalent to `DCA(T=5)` below. Use `.to_dense()` on its result or on `model.covariance_` after fitting. To fit from an existing estimate, use `DCA(d=3, T=5, covariance="precomputed").fit(estimate)`. The estimate must be a `CovarianceEstimate` with at least `2 * T` lag blocks. Pass `mean` to `fit` when you also need to center and project samples with `transform()`. Pass a held-out `CovarianceEstimate` to `score()` to evaluate the projection directly on that covariance.

## Estimate shuffle bias on training and held-out folds

Score each partition separately using the projection fitted on that fold's training data. To recover the mean shuffled PI itself, subtract the corrected scores from raw scores. Use the held-out score to assess generalization, since the shuffle correction estimates scoring bias at a fixed projection.

```python
from dca import DynamicalComponentsAnalysis as DCA
from sklearn.model_selection import KFold

# X is shaped (time_bins, features).
for train_idx, test_idx in KFold(n_splits=5).split(X):
    model = DCA(d=3, T=5, rng_or_seed=0).fit(X[train_idx])
    options = dict(null_correction="shuffle", n_nulls=100, random_state=0)
    train, test = model.score(), model.score(X[test_idx])
    train_corrected = model.score(**options)
    test_corrected = model.score(X[test_idx], **options)
    print("Train PI and bias", train, train - train_corrected)
    print("Held-out PI and bias", test, test - test_corrected)
```

## Get the projection and covariance from each fold

Keep each fitted model's projection and covariance inside the fold loop. This example fits with `"cross_only"`. Swap in `"emergence"` to ask how much temporal structure DCA can capture from individual-unit statistics alone.

```python
from dca import DynamicalComponentsAnalysis as DCA, estimate_covariance
from sklearn.model_selection import KFold

mask = "cross_only"
fold_fits = []
for fold, (train_idx, test_idx) in enumerate(KFold(n_splits=5).split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    model = DCA(d=3, T=5, rng_or_seed=fold).fit(X_train, covariance_mask=mask)
    fold_fits.append({
        "projection": model.coef_.copy(),  # (features, 3)
        "train_covariance": model.covariance_,
        "held_out_pi": model.score(X_test),
    })

# Inspect the last fold's exact training covariance in its fitted subspace.
V = model.coef_
train_cov_projected = model.covariance_.to_dense(V)  # (2 * T * d, 2 * T * d)

# Estimate the held-out covariance with the same mask and default repair.
test_covariance = estimate_covariance(X_test, T=2 * model.T, covariance_mask=mask)
test_cov_projected = test_covariance.to_dense(V)
```

Use `.to_dense()` without a projection for the full window matrix, including any clipping correction. Use `.lag_blocks` for the compact Toeplitz component. With an existing train/test split, run the loop body once. `model.score()` scores training data and `model.score(X_test)` scores held-out data. Both accept `null_correction="shuffle"`.

See the [README](README.md) for option details and the [tutorial](notebooks/tutorial.ipynb) for continuous and trialized examples.

## What `cross_only` estimates

Let $S(\omega)$ be the cross-spectral matrix obtained by Fourier transforming the tapered lag blocks. For feature $i$, write $-i$ for all other features. The part of its auto-spectrum linearly predictable from those features is estimated by

$$
\widehat S^{\mathrm{shared}}_{ii}(\omega) =
S_{i,-i}(\omega)\bigl[S_{-i,-i}(\omega) + \lambda(\omega)I\bigr]^{-1}S_{-i,i}(\omega).
$$

The ridge stabilizes the inverse when features are nearly redundant or the estimated spectrum is noisy. `cross_only_lambda` (default `0.1`) scales the mean auto-spectrum at each frequency. The implementation increases the penalty when needed to keep the spectral system positive definite. An inverse FFT and undoing the taper give the replacement diagonal entries at nonzero lags. This focuses the fit on temporal structure shared across units while retaining the entire lag-zero block, including each unit's variance.
