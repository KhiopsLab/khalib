# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
#  # Quickstart
#
#  Install `khalib` with ``pip install khalib``, then train a classifier, calibrate it
#  on a separate split, and evaluate on untouched test data.
#
#  {download}`⬇️  Download this Notebook <./quickstart.ipynb>`
#
#  ## KhalibClassifier scikit-learn Estimator
#
#  We use a larger synthetic dataset only to obtain well-estimated reliability diagrams
#  and calibration errors. We use 45,000 samples: 10,000 for training, 5,000 for
#  calibration, and the remaining 30,000 as a held-out test set.

# %%
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(
    n_samples=45_000, n_features=20, n_informative=2, n_redundant=10, random_state=123
)
X_train, X_heldout, y_train, y_heldout = train_test_split(
    X, y, train_size=10_000, random_state=456
)
X_calib, X_test, y_calib, y_test = train_test_split(
    X_heldout, y_heldout, train_size=5_000, random_state=789
)

# %% [markdown]
# Next, we fit `GaussianNB` and get its positive-class probabilities on the test set.

# %%
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB

import khalib

# We fit the model and compute the positive-class scores on the test set:
classifier = GaussianNB()
classifier.fit(X_train, y_train)
y_scores_test = classifier.predict_proba(X_test)[:, 1]

# %% [markdown]
# Before calibrating the model, we inspect its reliability diagram:

# %% [markdown]
# We build the diagram with `build_reliability_diagram`, which also plots the score
# distribution:

# %%
# %config InlineBackend.figure_formats = ['svg']
_ = khalib.build_reliability_diagram(y_scores_test, y_test)

# %% [markdown]
# Now we wrap the fitted GaussianNB model in `KhalibClassifier` and fit
# the wrapper on the calibration split. This learns the calibration mapping without
# retraining the classifier on calibration data. By default, `KhalibClassifier` fits
# a piecewise-linear approximation to Khiops' supervised histogram, with knots at bin
# mean scores and a mean calibrated probability matching the calibration set's positive
# rate.

# %%
# We fit the wrapper and compute calibrated scores for the test set:
calib_classifier = khalib.KhalibClassifier(classifier)
calib_classifier.fit(X_calib, y_calib)
y_calib_scores_test = calib_classifier.predict_proba(X_test)[:, 1]

# %% [markdown]
# `calibration_error` reports cross-validated V-ECE with linear Khiops calibration
# by default; lower is better.
# ROC AUC measures ranking, not calibration.

# %%
ece_test = khalib.calibration_error(y_scores_test, y_test)
calib_ece_test = khalib.calibration_error(y_calib_scores_test, y_test)
auc_test = roc_auc_score(y_test, y_scores_test)
calib_auc_test = roc_auc_score(y_test, y_calib_scores_test)

print(
    f"V-ECE (raw -> calibrated): {ece_test:.4f} -> {calib_ece_test:.4f} "
    f"({(ece_test - calib_ece_test) / ece_test:.2%} reduction)"
)
print(
    f"ROC AUC (raw -> calibrated): {auc_test:.4f} -> {calib_auc_test:.4f} "
    f"(change: {calib_auc_test - auc_test:+.4f})"
)

# %% [markdown]
# In the reliability diagram, a curve closer to the diagonal indicates better calibration.

# %%
_ = khalib.build_reliability_diagram(y_calib_scores_test, y_test)

# %% [markdown]
# ## Optional: Histogram + `calibrate_binary`
#
# If you already have scores or want to inspect Khiops' bins, build a `Histogram` and
# calibrate directly with `calibrate_binary`. Both methods use the same histogram:
# `method="khiops-linear"` (the default) fits a piecewise-linear curve, while
# `method="khiops"` maps each bin to its constant positive-class frequency.

# %%
# First, we compute scores on the calibration split and build a supervised histogram
# from those scores and labels:
y_scores_calib = classifier.predict_proba(X_calib)[:, 1]
hist = khalib.Histogram.from_data(y_scores_calib, y=y_calib)

# %% [markdown]
# ### Results with `method="khiops-linear"`
#
# Apply the default piecewise-linear mapping and compare with the raw test scores.

# %%
calib_hist_y_test_scores = khalib.calibrate_binary(
    y_scores_test, hist, only_positive=True, method="khiops-linear"
)

calib_hist_ece_test = khalib.calibration_error(calib_hist_y_test_scores, y=y_test)
calib_hist_auc_test = roc_auc_score(y_test, calib_hist_y_test_scores)
print(
    f"V-ECE (raw -> calibrated): {ece_test:.4f} -> {calib_hist_ece_test:.4f} "
    f"({(ece_test - calib_hist_ece_test) / ece_test:.2%} reduction)"
)
print(
    f"ROC AUC (raw -> calibrated): {auc_test:.4f} -> "
    f"{calib_hist_auc_test:.4f} (change: {calib_hist_auc_test - auc_test:+.4f})"
)
_ = khalib.build_reliability_diagram(calib_hist_y_test_scores, y_test)

# %% [markdown]
# ### Results with `method="khiops"`
#
# Use one probability per bin and compare with the same raw test scores.
# The calibrated score distribution consists of point masses (Dirac deltas), so we
# also pass `method="khiops"` to the reliability diagram to use the finest histogram
# for point-mass detection.

# %%
calib_step_y_test_scores = khalib.calibrate_binary(
    y_scores_test, hist, only_positive=True, method="khiops"
)

calib_step_ece_test = khalib.calibration_error(calib_step_y_test_scores, y=y_test)
calib_step_auc_test = roc_auc_score(y_test, calib_step_y_test_scores)
print(
    f"V-ECE (raw -> calibrated): {ece_test:.4f} -> {calib_step_ece_test:.4f} "
    f"({(ece_test - calib_step_ece_test) / ece_test:.2%} reduction)"
)
print(
    f"ROC AUC (raw -> calibrated): {auc_test:.4f} -> "
    f"{calib_step_auc_test:.4f} (change: {calib_step_auc_test - auc_test:+.4f})"
)
_ = khalib.build_reliability_diagram(calib_step_y_test_scores, y_test, method="khiops")
