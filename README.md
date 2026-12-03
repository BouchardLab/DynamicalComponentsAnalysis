# Dynamical Components Analysis

[![Actions Status](https://github.com/BouchardLab/DynamicalComponentsAnalysis/workflows/DCA%20tests/badge.svg)](https://github.com/BouchardLab/DynamicalComponentsAnalysis/actions)
[![Documentation Status](https://readthedocs.org/projects/dynamicalcomponentsanalysis/badge/?version=latest)](https://dynamicalcomponentsanalysis.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/BouchardLab/DynamicalComponentsAnalysis/branch/main/graph/badge.svg?token=atXKol7aHD)](https://codecov.io/gh/BouchardLab/DynamicalComponentsAnalysis)

Implementation of the methods and analyses in [Unsupervised Discovery of Temporal Structure in Noisy Data with Dynamical Components Analysis](http://papers.nips.cc/paper/9574-unsupervised-discovery-of-temporal-structure-in-noisy-data-with-dynamical-components-analysis).

Documentation can be found at https://dynamicalcomponentsanalysis.readthedocs.io/en/latest/index.html

## Installation
To install, you can clone the repository and `cd` into the DynamicalComponentsAnalysis folder.

```bash
# use ssh
$ git clone git@github.com:BouchardLab/DynamicalComponentsAnalysis.git
# or use https
$ git clone https://github.com/BouchardLab/DynamicalComponentsAnalysis.git
$ cd DynamicalComponentsAnalysis
```

If you are installing into an active conda environment, you can run

```bash
$ conda env update --file environment.yml
$ pip install -e .
```

If you are installing with `pip` you can run

```bash
$ pip install -e . -r requirements.txt
```

Note: DCA only requires a CPU-only `pytorch`. If you wish to, **before** installing DCA as in the above instructions,
you can install a CPU-only `pytorch` by following the `pytorch` [installation guide](https://pytorch.org/get-started/locally/).


```bash
$ pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Cross-covariance estimation

DCA estimates the lagged covariance, applies a mask, and makes the window covariance positive semidefinite before projection. Choose exactly one option per stage. Options within a stage are mutually exclusive, and choices across stages can be combined.

- **Estimate.** `method="toeplitzify"` (default) averages blocks at the same lag. `method="ML"` estimates a block-Toeplitz covariance by maximum likelihood. For a Kronecker estimate with lag tapering and shrinkage, pass `regularization="kron"` to `.fit()`. This takes precedence over `method`.
- **Mask.** Set `covariance_mask` in `.fit()` or `.score()`. `"none"` (default for fitting) uses all entries, `"emergence"` keeps only each lag block's diagonal, and `"cross_only"` replaces each nonzero-lag diagonal with the autocovariance predicted from the other features. `"cross_only"` keeps the full lag-zero block.
- **Eigenvalue flooring.** `spectrum_repair="clip_spectrum"` (default) raises negative and small eigenvalues to `clip_floor` (default `1e-6`). To set the floor from the lag-zero covariance spectrum, pass a function that takes that matrix and returns a positive scalar. `"clip_spectrum_and_toeplitz"` also enforces block-Toeplitz structure. `"offset_spectrum"` adds a uniform diagonal shift when needed.

Use `from dca import estimate_covariance` to estimate a covariance independently of a fit. `estimate_covariance(X, T=10)` uses a full window of 10 bins, equivalent to `DynamicalComponentsAnalysis(T=5)`. The result and a fitted model's `covariance_` both support `.to_dense()` for the exact matrix or `.to_dense(proj)` for the projected covariance. `model.cross_covs` gives direct access to the lag blocks, and `covariance_` also carries the clipping correction when present. The lag-only helper `calc_cross_cov_mats_from_data()` uses a Toeplitz-preserving repair.

## Shuffle correction and folds

For raw predictive information (PI), use `null_correction=None` (default). Mean PI across shuffled datasets estimates finite-sample bias at the fitted projection. To subtract that estimate, choose `"shuffle"` to permute time bins jointly across features or `"feature_shuffle"` to permute each feature independently. Both `.score()` and `.cross_validate()` accept these options and use `n_nulls=100` by default.

`.cross_validate()` fits one projection per training split and returns `train_pi` and `held_out_pi` for each fold. An integer `cv` holds out contiguous time blocks in `mode="continuous"` (default) or whole trials in `mode="trial"`. In continuous mode, each split's selected bins form one series, so lag windows can bridge gaps. Pass `(train_idx, test_idx)` pairs to `cv` for custom splits.

```python
from dca import DynamicalComponentsAnalysis

# X is an array shaped (time_bins, features).
model = DynamicalComponentsAnalysis(d=3, T=5, rng_or_seed=0)
scores = model.cross_validate(X, cv=5, null_correction="shuffle", random_state=0)
print(scores["train_pi"], scores["held_out_pi"])
```

See the [tutorial notebook](notebooks/tutorial.ipynb) for runnable examples with continuous and trialized data.

## Datasets
The 4 datasets used in the DCA paper can be found in the following locations
* [M1](https://zenodo.org/record/583331) - We used indy_20160627_01.mat
* [HC](https://github.com/KordingLab/Neural_Decoding) - See link to the datasets in the README
* [Temperature](https://www.kaggle.com/selfishgene/historical-hourly-weather-data?select=temperature.csv) - We used the 30 US cities from temperature.csv.
* [Accelerometer](https://github.com/mmalekzadeh/motion-sense/tree/master/data) - We used std_6/sub_19.csv from A_DeviceMotion_data.zip


## Copyright
Dynamical Components Analysis (DCA) Copyright (c) 2021, The
Regents of the University of California, through Lawrence Berkeley
National Laboratory (subject to receipt of any required approvals
from the U.S. Dept. of Energy). All rights reserved.

If you have questions about your rights to use or distribute this software,
please contact Berkeley Lab's Intellectual Property Office at
IPO@lbl.gov.

NOTICE.  This Software was developed under funding from the U.S. Department
of Energy and the U.S. Government consequently retains certain rights.  As
such, the U.S. Government has been granted for itself and others acting on
its behalf a paid-up, nonexclusive, irrevocable, worldwide license in the
Software to reproduce, distribute copies to the public, prepare derivative 
works, and perform publicly and display publicly, and to permit others to do so.
