# DCA API changes

Temporary review note. Remove this file before merging into `main`.

- **Positive semidefinite covariance.** The estimated window covariance can have negative eigenvalues. The default `spectrum_repair="clip_spectrum"` replaces every eigenvalue below `clip_floor`, including negative ones, with the floor. This makes the matrix positive semidefinite (in fact, positive definite with a positive floor). `"clip_spectrum_and_toeplitz"` also enforces block-Toeplitz structure, and `"offset_spectrum"` raises all eigenvalues by the same amount when needed. `clip_floor` defaults to `1e-6` and can be a function of the lag-zero covariance.
- **Covariance masks.** Use `covariance_mask="none"` for the full population. Use `"emergence"` to fit DCA using only individual-unit statistics, keeping each unit's autocovariance and removing cross-unit entries at every lag. Use `"cross_only"` to focus the fit on shared population dynamics, keeping cross-unit entries and retaining only the part of each unit's nonzero-lag autocovariance that other units can predict (see below). Masks run before eigenvalue flooring, and scoring inherits the fit settings unless overridden.
- **Shuffle correction.** Shuffling destroys the original time order, so any PI measured on the shuffled data estimates finite-sample bias at the fixed projection. Choose `null_correction="shuffle"` (permute time bins jointly) or `"feature_shuffle"` (permute each feature independently) in `.score()` or `.cross_validate()`. The reported corrected PI is raw PI minus mean shuffled PI (`n_nulls=100` by default).
- **Folds.** `.cross_validate(X, cv=5)` fits once per training split and returns arrays of `train_pi` and `held_out_pi`. Use `mode="trial"` for whole trials or pass a splitter or explicit index pairs as `cv`. Continuous splits join selected bins in time order. Trial windows stay within each trial. With `regularization="kron"`, training-fold settings are reused for held-out scores and nulls.
- **Initializations.** `n_init=1` by default. With multiple starts, `init_aggregation="best"` keeps the highest-PI fit and `"projector_mean"` averages the subspace projectors.
- **Inspecting covariance.** `estimate_covariance(X, T=10)` uses a 10-bin joint window, equivalent to `DCA(T=5)` below. Use `.to_dense()` on its result or on `model.covariance_` after fitting. `model.cross_covs` is an alias for `model.covariance_.lag_blocks`.

## Estimate shuffle bias on training and held-out folds

`cross_validate()` shuffles and scores each partition separately using the projection fitted on that fold's training data. One call gives both corrected scores. To recover the mean shuffled PI itself, subtract the corrected scores from raw scores using the same folds and fit settings. Use the held-out score to assess generalization, since the shuffle correction estimates scoring bias at a fixed projection.

```python
from dca import DynamicalComponentsAnalysis as DCA

# X is shaped (time_bins, features).
model = DCA(d=3, T=5, rng_or_seed=0)
raw = model.cross_validate(X, cv=5)
corrected = model.cross_validate(
    X, cv=5, null_correction="shuffle", n_nulls=100, random_state=0
)

# Each array contains one estimate per fold, in nats.
train_bias = raw["train_pi"] - corrected["train_pi"]
held_out_bias = raw["held_out_pi"] - corrected["held_out_pi"]

print("Mean train PI (raw, bias, corrected):",
      raw["train_pi"].mean(), train_bias.mean(), corrected["train_pi"].mean())
print("Mean held-out PI (raw, bias, corrected):",
      raw["held_out_pi"].mean(), held_out_bias.mean(), corrected["held_out_pi"].mean())
```

Both calls fit the folds anew. Using the same seeded model and fold count gives the same projections in this example.

## Get the projection and covariance from each fold

`cross_validate()` returns the PI scores. To keep the fitted projections and training covariance estimates too, call `.fit()` yourself inside the fold loop. This example fits with `"cross_only"`. Swap in `"emergence"` to ask how much temporal structure DCA can capture from individual-unit statistics alone.

```python
from sklearn.model_selection import KFold
from dca import DynamicalComponentsAnalysis as DCA, estimate_covariance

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
