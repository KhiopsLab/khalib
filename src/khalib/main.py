"""Classifier calibration with Khiops."""

import bisect
import math
import os
import sys
import tempfile
import threading
import warnings
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, localcontext

import numpy as np
import pandas as pd
from khiops import core as kh
from khiops.core.internals.runner import KhiopsLocalRunner
from khiops.sklearn import KhiopsClassifier
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import issparse
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold, train_test_split
from sklearn.model_selection._search import BaseSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.utils._response import _get_response_values
from sklearn.utils.validation import check_consistent_length, check_is_fitted

khiops_single_core_runner: KhiopsLocalRunner | None = None
_khiops_runner_lock = threading.RLock()
_OMPI_BTL_ENV = "OMPI_MCA_btl"
_SCORE_STATS = (
    "score_means",
    "score_ranges",
    "score_lower_moments",
    "score_upper_moments",
)


def build_single_core_khiops_runner():
    """Build a Khiops runner with one core.

    Single-core execution is faster for typical calibration workloads.
    The process core limit is restored even if runner initialization fails.
    """
    with _khiops_runner_lock:
        default_max_cores = os.environ.get("KHIOPS_PROC_NUMBER")
        os.environ["KHIOPS_PROC_NUMBER"] = "1"
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(action="ignore", message=".*Too few cores:.*")
                warnings.filterwarnings(
                    "ignore",
                    message=r"Sample datasets location does not exist \(",
                    category=UserWarning,
                )
                global khiops_single_core_runner
                khiops_single_core_runner = KhiopsLocalRunner()
        finally:
            if default_max_cores is None:
                del os.environ["KHIOPS_PROC_NUMBER"]
            else:
                os.environ["KHIOPS_PROC_NUMBER"] = default_max_cores


@contextmanager
def single_core_khiops_runner():
    """Run Khiops with one core, avoiding Open MPI shared-memory leaks on Linux."""
    with _khiops_runner_lock:
        # Work around KhiopsML/khiops#1173 for single-process Open MPI execution.
        default_btl = os.environ.get(_OMPI_BTL_ENV)
        if sys.platform == "linux":
            os.environ[_OMPI_BTL_ENV] = "self,tcp"
        try:
            if khiops_single_core_runner is None:
                build_single_core_khiops_runner()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Sample datasets location does not exist \(",
                    category=UserWarning,
                )
                default_runner = kh.get_runner()
            kh.set_runner(khiops_single_core_runner)
            try:
                yield
            finally:
                kh.set_runner(default_runner)
        finally:
            if sys.platform == "linux":
                if default_btl is None:
                    del os.environ[_OMPI_BTL_ENV]
                else:
                    os.environ[_OMPI_BTL_ENV] = default_btl


def _check_real_values(values, name):
    """Rejects sparse or complex values."""
    if issparse(values):
        raise ValueError(f"'{name}' must not be a sparse matrix.")
    values = np.asarray(
        values, dtype=None if isinstance(values, np.ndarray) else object
    )
    if values.dtype.kind == "c" or (
        values.dtype.kind == "O"
        and any(
            isinstance(value, (complex, np.complexfloating)) for value in values.flat
        )
    ):
        raise ValueError(f"'{name}' must contain only real values.")


def _check_classifier_features(values):
    """Allows sparse real feature matrices for scikit-learn estimators."""
    if issparse(values):
        if np.issubdtype(values.dtype, np.complexfloating):
            raise ValueError("'X' must contain only real values.")
    else:
        _check_real_values(values, "X")


def _as_1d_array(values, name):
    """Converts a vector or single-column matrix to a 1-D array."""
    _check_real_values(values, name)
    values = np.asarray(values)
    if values.ndim != 1 and not (values.ndim == 2 and values.shape[1] == 1):
        raise ValueError(
            f"{name} must be 1-D or a single-column matrix, "
            f"but it has shape {values.shape}."
        )
    return values.reshape(-1)


def _as_score_array(values, name):
    """Validates real scores while preserving finite-range integer precision."""
    _check_real_values(values, name)
    values = np.asarray(
        values, dtype=None if isinstance(values, np.ndarray) else object
    )
    _check_no_missing_values(values, name)
    if values.dtype.kind in "SU":
        raise ValueError(f"'{name}' must contain only numeric values.")
    if values.dtype.kind == "b":
        raise ValueError(f"'{name}' must not contain boolean values.")
    integer_scores = values.dtype.kind in "iu"
    if values.dtype.kind == "O":
        integer_scores = True
        for value in values.flat:
            if isinstance(value, (str, bytes, np.str_, np.bytes_)):
                raise ValueError(f"'{name}' must contain only numeric values.")
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"'{name}' must not contain boolean values.")
            integer_scores &= isinstance(value, (int, np.integer))
    if values.dtype.kind in "iu":
        values = values.astype(object)
    elif integer_scores:
        values = np.array([int(value) for value in values.flat], dtype=object).reshape(
            values.shape
        )

    try:
        float_values = np.asarray(values, dtype=float)
    except OverflowError as error:
        raise ValueError(
            f"'{name}' must contain values within the finite floating-point range."
        ) from error
    return values if integer_scores else float_values


def _check_no_infinite_values(values, name):
    """Rejects infinite values without converting arbitrary-size integers."""
    if any(value in (math.inf, -math.inf) for value in values.flat):
        raise ValueError(f"'{name}' must not contain infinite values.")


def _check_no_missing_values(values, name):
    """Rejects NaN or missing values."""
    if pd.isna(np.asarray(values, dtype=object)).any():
        raise ValueError(f"'{name}' must not contain NaN or missing values.")


def _validate_max_bins(max_bins):
    """Validates and normalizes a nonnegative integer bin limit."""
    _check_real_values(max_bins, "max_bins")
    if isinstance(max_bins, (bool, np.bool_)) or not isinstance(
        max_bins, (int, np.integer)
    ):
        raise ValueError("'max_bins' must be a nonnegative integer.")
    if max_bins < 0:
        raise ValueError(f"'max_bins' must be nonnegative. It is {max_bins}.")
    return int(max_bins)


def _normalize_khiops_scores(values):
    """Matches Khiops' ten-digit rounding, underflow, and range clipping."""
    values = np.asarray(values)
    with localcontext(prec=10, rounding=ROUND_HALF_UP):
        normalized = [
            float(+Decimal(str(value))) if abs(value) >= 1e-100 else 0.0
            for value in values.flat
        ]
    return np.clip(np.array(normalized).reshape(values.shape), -1e100, 1e100)


def _find_bin_indexes(breakpoints, values):
    """Finds left-open, right-closed bins with exact integer comparisons."""
    values = np.asarray(values)
    if values.dtype.kind in "iuO" or any(
        isinstance(value, (int, np.integer)) for value in breakpoints
    ):
        boundaries = np.asarray(breakpoints, dtype=object)
        values = np.asarray(values, dtype=object)
    else:
        boundaries = np.asarray(breakpoints)
    indexes = np.searchsorted(boundaries[:-1], values, side="left") - 1
    return np.clip(indexes, 0, len(breakpoints) - 2)


def _count_target_frequencies(bin_indexes, class_indexes, n_bins, n_classes):
    """Counts observations for each bin and encoded target class."""
    bin_indexes = np.asarray(bin_indexes)
    class_indexes = np.asarray(class_indexes)
    check_consistent_length(bin_indexes, class_indexes)
    target_indexes = bin_indexes * n_classes + class_indexes
    counts = np.bincount(target_indexes, minlength=n_bins * n_classes)
    return [tuple(freqs) for freqs in counts.reshape(n_bins, n_classes).tolist()]


def _equal_frequency_histogram(x, n_bins):
    """Returns counts and midpoint edges at quantile-based splits."""
    if np.all(x == x[0]):
        value = x[0] if isinstance(x[0], int) else float(x[0])
        upper = math.nextafter(value, math.inf)
        edges = (
            [value, upper]
            if math.isfinite(upper)
            else [math.nextafter(value, -math.inf), value]
        )
        return [len(x)], edges

    # Choose the closest valid side of each tied group at the quantile ranks.
    sorted_x = np.sort(x)
    n_bins = min(n_bins, len(x))
    ranks = np.array(
        [i * (len(x) - 1) // n_bins for i in range(1, n_bins)], dtype=np.intp
    )
    left_splits = np.searchsorted(sorted_x, sorted_x[ranks], side="left")
    right_splits = np.searchsorted(sorted_x, sorted_x[ranks], side="right")
    target_counts = ranks + 1
    use_left = (left_splits > 0) & (
        (right_splits == len(x))
        | (target_counts - left_splits < right_splits - target_counts)
    )
    splits = np.unique(np.where(use_left, left_splits, right_splits))
    lower, upper = sorted_x[[0, -1]].tolist()
    edges = [lower]
    for split in splits:
        left, right = sorted_x[split - 1 : split + 1].tolist()
        # Preserve integer precision and halve first only to avoid float overflow.
        total = left + right
        if isinstance(total, int):
            midpoint = total // 2 if total % 2 == 0 else total / 2
        elif math.isfinite(total):
            midpoint = total / 2
        else:
            midpoint = left / 2 + right / 2
        if left < midpoint < right:
            edges.append(midpoint)
    edges.append(upper)
    bin_indexes = _find_bin_indexes(edges, x)
    freqs = np.bincount(bin_indexes, minlength=len(edges) - 1)
    return freqs.tolist(), edges


def _equal_width_histogram(x, n_bins):
    """Returns counts and equally spaced edges over the observed score range."""
    lower, upper = x[[x.argmin(), x.argmax()]].tolist()
    if lower == upper:
        return _equal_frequency_histogram(x, 1)

    # Interpolate without overflowing the span or rounding integer endpoints.
    edges = [lower]
    span = upper - lower
    for i in range(1, n_bins):
        if isinstance(lower, int) and isinstance(upper, int):
            numerator = lower * (n_bins - i) + upper * i
            edge = (
                numerator // n_bins if numerator % n_bins == 0 else numerator / n_bins
            )
        elif math.isfinite(span):
            edge = lower + span * (i / n_bins)
        else:
            edge = lower * (1 - i / n_bins) + upper * (i / n_bins)
        if edges[-1] < edge < upper:
            edges.append(edge)
    edges.append(upper)
    bin_indexes = _find_bin_indexes(edges, x)
    freqs = np.bincount(bin_indexes, minlength=len(edges) - 1)
    return freqs.tolist(), edges


def _compute_score_stats(x, freqs):
    """Computes per-bin score means, ranges, and one-sided deviation moments.

    Sorted scores are assigned to consecutive bins by their frequencies, which
    matches every factory's monotone bin lookup.
    """
    # Assign the sorted scores to consecutive bins
    counts = np.asarray(freqs, dtype=np.intp)
    n_bins = len(counts)
    scores = np.asarray(x, dtype=float)[np.argsort(x, kind="stable")]
    bin_indexes = np.repeat(np.arange(n_bins), counts)
    ends = np.cumsum(counts)
    nonempty = counts > 0
    mins = np.zeros(n_bins)
    maxs = np.zeros(n_bins)
    mins[nonempty] = scores[ends[nonempty] - counts[nonempty]]
    maxs[nonempty] = scores[ends[nonempty] - 1]

    # Average scaled scores to avoid overflow; clip rounding into the bin range
    means = np.bincount(
        bin_indexes, weights=scores / counts[bin_indexes], minlength=n_bins
    )
    means = np.clip(means, mins, maxs)

    # Accumulate deviations from the mean on each side; huge ranges may overflow
    sample_means = means[bin_indexes]
    is_lower = scores <= sample_means
    with np.errstate(over="ignore"):
        deviations = np.abs(scores - sample_means)
        squared_deviations = deviations**2
    moments = []
    for side in (is_lower, ~is_lower):
        side_moments = [
            np.bincount(bin_indexes[side], weights=weights, minlength=n_bins)
            for weights in (None, deviations[side], squared_deviations[side])
        ]
        moments.append(
            [
                (int(n), float(s1), float(s2))
                for n, s1, s2 in zip(*side_moments, strict=True)
            ]
        )

    return {
        "score_means": means.tolist(),
        "score_ranges": list(zip(mins.tolist(), maxs.tolist(), strict=True)),
        "score_lower_moments": moments[0],
        "score_upper_moments": moments[1],
    }


def _validate_nonempty_bin_scores(histogram, y_scores, operation):
    """Rejects score samples that map to empty bins."""
    bin_indexes = histogram.vfind(y_scores)
    empty_bin_samples = np.flatnonzero(np.asarray(histogram.freqs)[bin_indexes] == 0)
    if empty_bin_samples.size:
        raise ValueError(
            f"Cannot {operation} scores in empty histogram bins: "
            f"sample indices {empty_bin_samples.tolist()}, "
            f"bin indices {bin_indexes[empty_bin_samples].tolist()}."
        )
    return bin_indexes


def _check_calibration_method(method):
    methods = ["khiops-linear", "khiops"]
    if not isinstance(method, str) or method not in methods:
        raise ValueError(f"method must be in {methods}. It is '{method}'")


def _fit_linear_curve(histogram, force_edges):
    """Fits a piecewise-linear positive-class calibration curve.

    Nodes sit at the distinct nonempty-bin score means, plus 0 and 1 when
    ``force_edges`` is set. Node probabilities minimize the squared deviation
    from the staircase calibration over the histogram scores, subject to [0, 1]
    bounds, a mean prediction equal to the positive rate, and pinned edges. The
    least-squares terms are computed exactly from the score moments.
    """
    # Collect the statistics of the nonempty bins
    freqs = np.asarray(histogram.freqs, dtype=float)
    nonempty = np.flatnonzero(freqs > 0)
    total = freqs.sum()
    means = np.asarray(histogram.score_means, dtype=float)[nonempty]
    ranges = np.asarray(histogram.score_ranges, dtype=float)[nonempty]
    lower = np.asarray(histogram.score_lower_moments, dtype=float)[nonempty]
    upper = np.asarray(histogram.score_upper_moments, dtype=float)[nonempty]
    targets = np.asarray(histogram.target_probas, dtype=float)[nonempty, 1]
    positive_rate = np.asarray(histogram.target_freqs, dtype=float)[:, 1].sum() / total
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError(
            "Cannot linearize calibration: score deviations in 'histogram' exceed "
            "the floating-point range."
        )
    if force_edges and (ranges[:, 0].min() < 0 or ranges[:, 1].max() > 1):
        raise ValueError(
            "'force_edges' requires scores in [0, 1], but the histogram scores "
            f"span [{ranges[:, 0].min()}, {ranges[:, 1].max()}]."
        )

    # Place the nodes at the distinct bin means and, if forced, at the edges
    nodes = np.unique(np.concatenate(([0.0, 1.0], means)) if force_edges else means)
    if (n_nodes := len(nodes)) == 1:
        return nodes, np.array([positive_rate])

    # Accumulate the least-squares terms of each side of each bin mean
    # A side at distance d from its own node interpolates toward the neighbor node
    # at distance L with weight d / L; sides beyond the outer nodes stay flat.
    gram = np.zeros((n_nodes, n_nodes))
    linear = np.zeros(n_nodes)
    mean_weights = np.zeros(n_nodes)
    for node, target, *side_moments in zip(
        np.searchsorted(nodes, means), targets, lower, upper, strict=True
    ):
        for adjacent, (n, deviation_sum, squared_sum) in zip(
            (node - 1, node + 1), side_moments, strict=True
        ):
            neighbor, weight_sum, squared_weight_sum = node, 0.0, 0.0
            if 0 <= adjacent < n_nodes:
                neighbor = adjacent
                length = abs(nodes[neighbor] - nodes[node])
                weight_sum = min(max(deviation_sum / length, 0.0), n)
                squared_weight_sum = min(
                    max(squared_sum / length / length, 2 * weight_sum - n, 0.0),
                    weight_sum,
                )
            cross_sum = weight_sum - squared_weight_sum
            gram[node, node] += n - weight_sum - cross_sum
            gram[neighbor, neighbor] += squared_weight_sum
            gram[node, neighbor] += cross_sum
            gram[neighbor, node] += cross_sum
            linear[node] += target * (n - weight_sum)
            linear[neighbor] += target * weight_sum
            mean_weights[node] += n - weight_sum
            mean_weights[neighbor] += weight_sum
    gram /= total
    linear /= total
    mean_weights /= total

    # Pin the edges and check that the positive rate remains reachable
    node_probas = np.zeros(n_nodes)
    free = np.ones(n_nodes, dtype=bool)
    if force_edges:
        free[[0, -1]] = False
        node_probas[-1] = 1.0
        lowest = mean_weights[-1]
        highest = lowest + mean_weights[free].sum()
        if not lowest - 1e-9 <= positive_rate <= highest + 1e-9:
            raise ValueError(
                "Cannot force the calibration edges: the positive rate "
                f"{positive_rate:.6g} is outside the reachable mean range "
                f"[{lowest:.6g}, {highest:.6g}]."
            )
        if not free.any():
            return nodes, node_probas

    # Minimize the squared deviation over the free nodes from a feasible start
    free_gram = gram[np.ix_(free, free)]
    free_linear = linear[free] - gram[np.ix_(free, ~free)] @ node_probas[~free]
    free_mean_weights = mean_weights[free]
    free_rate = positive_rate - mean_weights[~free] @ node_probas[~free]
    weight_total = free_mean_weights.sum()
    start = free_rate / weight_total if weight_total > 0 else positive_rate
    initial_probas = np.full(free.sum(), min(max(start, 0.0), 1.0))

    def objective(probas):
        product = free_gram @ probas
        return 0.5 * probas @ product - free_linear @ probas, product - free_linear

    result = minimize(
        objective,
        initial_probas,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(initial_probas),
        constraints=[
            LinearConstraint(free_mean_weights[np.newaxis], free_rate, free_rate)
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Linear calibration optimization failed: {result.message}")
    probas = result.x
    if (
        not np.isfinite(probas).all()
        or np.any((probas < -1e-9) | (probas > 1 + 1e-9))
        or abs(free_mean_weights @ probas - free_rate) > 1e-9
    ):
        raise RuntimeError(
            "Linear calibration optimization violated its probability or "
            "positive-rate constraints."
        )
    node_probas[free] = np.clip(probas, 0.0, 1.0)
    return nodes, node_probas


def _map_binary_scores(y_scores, histogram, curve):
    """Maps validated 1-D scores to binary class probabilities."""
    # Interpolate the positive-class curve when calibration is linearized
    if curve is not None:
        _check_no_infinite_values(y_scores, "y_scores")
        positive_probas = np.interp(np.asarray(y_scores, dtype=float), *curve)
        return np.column_stack((1 - positive_probas, positive_probas))

    # Otherwise look up the staircase probabilities of nonempty bins
    bin_indexes = _validate_nonempty_bin_scores(
        histogram, y_scores, operation="calibrate"
    )
    return np.asarray(histogram.target_probas)[bin_indexes]


def _get_decision_function_shape(estimator):
    """Returns the decision score layout through pipelines and fitted searches."""
    while isinstance(estimator, (Pipeline, BaseSearchCV)):
        if isinstance(estimator, Pipeline):
            estimator = estimator.steps[-1][1]
        else:
            estimator = estimator.best_estimator_
    return getattr(estimator, "decision_function_shape", None)


def _get_classifier_scores(estimator, features):
    """Extracts real class scores, rejecting multiclass pairwise decisions."""
    scores, _, response_method = _get_response_values(
        estimator,
        features,
        response_method=["predict_proba", "decision_function"],
        return_response_method_used=True,
    )
    _check_real_values(scores, "scores")
    if (
        len(estimator.classes_) > 2
        and response_method == "decision_function"
        and _get_decision_function_shape(estimator) == "ovo"
    ):
        raise ValueError(
            "Multiclass calibration does not support "
            'decision_function_shape="ovo". '
            'Use decision_function_shape="ovr" or an estimator with predict_proba.'
        )
    return scores


@dataclass()
class Histogram:
    """A histogram with optional target variable statistics.

    .. note::
        Use the factory method `from_data` rather than the constructor to build
        histograms from data.

    Attributes
    ----------
    breakpoints : list[float]
        Increasing bin breakpoints; the first two may coincide for a singleton bin.
    freqs : list of float
        Finite, nonnegative bin frequencies.
    densities : list[float]
        Bin densities.
    classes : list
        Class labels.
    target_freqs : list[tuple], optional
        Finite, nonnegative target frequencies per bin. Each tuple has the same
        length as :paramref:`classes`.
    target_probas : list[tuple], optional
        Target conditional probabilities per bin, in class order.
    score_means : list[float], optional
        Mean score per bin; ``0.0`` for empty bins.
    score_ranges : list[tuple], optional
        ``(min, max)`` score per bin; ``(0.0, 0.0)`` for empty bins.
    score_lower_moments : list[tuple], optional
        ``(n, sum(m - s), sum((m - s)**2))`` per bin over the ``n`` scores ``s``
        at or below the bin mean ``m``; zeros for empty bins.
    score_upper_moments : list[tuple], optional
        ``(n, sum(s - m), sum((s - m)**2))`` per bin over the ``n`` scores ``s``
        above the bin mean ``m``; zeros for empty bins.

    Raises
    ------
    ValueError
        If fields violate the :ref:`input-requirements`, have inconsistent
        dimensions, target frequencies do not sum to their bin frequency, or
        score statistics are incomplete or inconsistent.

    Notes
    -----
    .. rubric:: Score statistics

    The factory methods compute the score statistics, which `calibrate_binary`
    and `KhalibClassifier` use to linearize calibration. Manual histograms must
    supply all four score fields or none. Means, ranges, and deviation sums are
    floats, even for integer scores. In nonempty bins, the side counts sum to the
    bin frequency, the lower side is nonempty, the mean lies within the score
    range, and score ranges are ordered across bins. Deviation sums may be
    infinite when scores in a bin span more than the floating-point range. Score
    ranges can exceed the bin breakpoints because of Khiops lookup rounding and
    the clipping of out-of-range scores to the end bins.

    .. rubric:: Integer precision

    NumPy integer endpoints are stored as Python integers to avoid fixed-width
    overflow. Integer scores and endpoints retain exact comparisons during lookup
    for manual, equal-frequency, and equal-width histograms. Histograms built
    with Khiops round lookup scores to ten significant digits,
    convert magnitudes below 1e-100 to zero, and clip to [-1e100, 1e100].

    .. rubric:: Density limits

    Positive infinite densities caused by overflow or a singleton first bin are
    capped at the largest finite float. For capped bins, density times bin width
    no longer equals the bin's probability mass. Widths exceeding the
    floating-point range are scaled to preserve representable densities.
    """

    breakpoints: list[float]
    freqs: list[int]
    densities: list[float] = field(init=False)
    target_freqs: list[tuple] = field(default_factory=list)
    classes: list = field(default_factory=list)
    target_probas: list[tuple] = field(init=False, default_factory=list)
    score_means: list[float] = field(default_factory=list)
    score_ranges: list[tuple] = field(default_factory=list)
    score_lower_moments: list[tuple] = field(default_factory=list)
    score_upper_moments: list[tuple] = field(default_factory=list)
    _khiops_lookup: bool = field(default=False, init=False, repr=False, compare=False)

    @property
    def n_bins(self) -> int:
        """Number of histogram bins."""
        return max(len(self.breakpoints) - 1, 0)

    @property
    def bins(self) -> list[tuple]:
        """List of histogram bins."""
        return [tuple(self.breakpoints[i : i + 2]) for i in range(self.n_bins)]

    @property
    def classes_type(self) -> type | None:
        """Type of the target classes (only for histograms built with y)."""
        if self.classes:
            return type(self.classes[0])
        return None

    @classmethod
    def from_data(
        cls,
        x,
        y=None,
        method: str = "khiops",
        max_bins: int = 0,
        use_finest: bool = False,
    ) -> "Histogram":
        """Computes a histogram of a 1-D vector.

        Parameters
        ----------
        x : array-like of shape (n_samples,) or (n_samples, 1)
            Input scores.
        y : array-like of shape (n_samples,) or (n_samples, 1), optional
            Target values.
        method : {"khiops", "eq-freq", "eq-width"}, default="khiops"
            Histogram method:

            - "khiops": Non-parametric regularized histogram method (MODL).
            - "eq-freq": Equal-frequency quantile bins, with boundaries midway
              between adjacent distinct scores. Tied scores stay in the same bin,
              so bin counts can differ.
            - "eq-width": Equal-width bins spanning the observed score range.
              Empty bins are retained; duplicate edges caused by limited
              floating-point precision are merged.

            For "eq-freq" and "eq-width", ``y`` does not affect bin boundaries.
        max_bins : int, default=0
            Upper bound on the number of bins; fewer bins are created when the
            data or regularization supports fewer splits. ``0`` means:

            - For "khiops": no limit on the number of bins.
            - For "eq-freq" or "eq-width": a maximum of 10 bins.
        use_finest : bool, default=False
            *Unsupervised 'khiops' histogram only*: If ``True``, builds the finest
            histogram instead of the most interpretable one. If the Khiops report
            does not provide an interpretable histogram number, uses the last one.

        Returns
        -------
        `Histogram`
            Histogram containing the bin edges and frequencies.

        Raises
        ------
        ValueError
            If scores, labels, or max_bins violate the :ref:`input-requirements`,
            scores are empty, sample counts differ, or method is unsupported.
        TypeError
            ``use_finest`` is not a boolean.
        """
        # Check inputs
        if not isinstance(use_finest, (bool, np.bool_)):
            raise TypeError("'use_finest' must be a boolean.")
        max_bins = _validate_max_bins(max_bins)
        x = _as_1d_array(_as_score_array(x, "x"), "x")
        _check_no_infinite_values(x, "x")
        if y is not None:
            y = _as_1d_array(y, "y")
            _check_no_missing_values(y, "y")
            check_consistent_length(x, y)
        if x.size == 0:
            raise ValueError("'x' must contain at least one sample.")

        # Build fixed-bin histograms locally.
        methods = ["khiops", "eq-freq", "eq-width"]
        if not isinstance(method, str) or method not in methods:
            raise ValueError(f"method must be in {methods}. It is '{method}'")
        if method != "khiops":
            build_histogram = (
                _equal_frequency_histogram
                if method == "eq-freq"
                else _equal_width_histogram
            )
            freqs, breakpoints = build_histogram(x, max_bins or 10)
            score_stats = _compute_score_stats(x, freqs)
            if y is None:
                return cls(breakpoints=breakpoints, freqs=freqs, **score_stats)
            le = LabelEncoder().fit(y)
            bin_indexes = _find_bin_indexes(breakpoints, x)
            target_freqs = _count_target_frequencies(
                bin_indexes, le.transform(y), len(freqs), len(le.classes_)
            )
            return cls(
                breakpoints=breakpoints,
                freqs=freqs,
                target_freqs=target_freqs,
                classes=le.classes_.tolist(),
                **score_stats,
            )
        # Create Khiops dictionary
        kdom = kh.DictionaryDomain()
        kdic = kh.Dictionary()
        kdic.name = "scores"
        kdom.add_dictionary(kdic)
        var = kh.Variable()
        var.name = "x"
        var.type = "Numerical"
        kdic.add_variable(var)
        if y is not None:
            var = kh.Variable()
            var.name = "y"
            var.type = "Categorical"
            kdic.add_variable(var)

        # Create an execution context stack with:
        # - A temporary directory context
        # - A catch_warnings context
        # - A single_core_khiops_runner context
        with ExitStack() as ctx_stack:
            work_dir = ctx_stack.enter_context(
                tempfile.TemporaryDirectory(prefix="khiops-hist_")
            )
            ctx_stack.enter_context(warnings.catch_warnings())
            ctx_stack.enter_context(single_core_khiops_runner())

            # Create data table file for khiops
            df_spec = {"x": x}
            if y is not None:
                df_spec["y"] = y
            output_df = pd.DataFrame(df_spec)
            output_table_path = f"{work_dir}/hist-data.txt"
            output_df.to_csv(output_table_path, sep="\t", index=False)

            # Ignore the non-informative warning of Khiops
            warnings.filterwarnings(
                action="ignore",
                message="(?s:.*No informative input variable available.*)",
            )

            # Execute Khiops recover the report
            kh.train_predictor(
                kdom,
                "scores",
                output_table_path,
                "y" if y is not None else "",
                f"{work_dir}/report.khj",
                sample_percentage=100,
                field_separator="\t",
                header_line=True,
                max_trees=0,
                discretization_method="MODL",
                max_parts=max_bins,
                do_data_preparation_only=True,
            )
            results = kh.read_analysis_results_file(f"{work_dir}/report.khj")

        # Initialize the histogram
        if y is not None:
            le = LabelEncoder()
            le.fit(y)
            classes = le.classes_.tolist()
            # Note: When building `classes` variable is important with the `tolist`
            # method, because it converts the numpy types to native Python ones.

        # Obtain the target value indexes if they were calculated with Khiops
        if (target_values := results.preparation_report.target_values) is not None:
            if type(classes[0]) is bool:
                casted_target_values = [val == "True" for val in target_values]
            else:
                casted_target_values = [type(classes[0])(val) for val in target_values]
            target_indexes = np.argsort(le.transform(casted_target_values))

        # Recover the breakpoints from the variable statistics objects
        # Normal case: There is a data grid
        score_stats = results.preparation_report.variables_statistics[0]
        if (dg := score_stats.data_grid) is not None:
            # Create the frequencies and target frequencies
            # Supervised khiops execution
            if dg.is_supervised:
                # Create the breakpoints
                breakpoints = [part.lower_bound for part in dg.dimensions[0].partition]
                breakpoints.append(dg.dimensions[0].partition[-1].upper_bound)

                # Recover the frequencies and target frequencies
                # Note: Target frequencies must be reordered to the order of `classes`
                freqs = [sum(tfreqs) for tfreqs in dg.part_target_frequencies]
                target_freqs = [
                    tuple(tfreqs[i] for i in target_indexes)
                    for tfreqs in dg.part_target_frequencies
                ]
            # Unsupervised khiops execution
            else:
                if use_finest:
                    histogram_index = -1
                else:
                    interpretable_histogram_number = getattr(
                        score_stats.modl_histograms,
                        "interpretable_histogram_number",
                        None,
                    )
                    histogram_index = (
                        interpretable_histogram_number - 1
                        if interpretable_histogram_number is not None
                        else -1
                    )
                breakpoints = score_stats.modl_histograms.histograms[
                    histogram_index
                ].bounds
                freqs = score_stats.modl_histograms.histograms[
                    histogram_index
                ].frequencies

                # Compute the supervised fields if y was provided
                if y is not None:
                    y_indexes = le.transform(y)
                    x_bin_indexes = _find_bin_indexes(
                        breakpoints, _normalize_khiops_scores(x)
                    )
                    target_freqs = _count_target_frequencies(
                        x_bin_indexes, y_indexes, len(breakpoints) - 1, len(le.classes_)
                    )
        # Otherwise there is just one interval
        else:
            # Non-informative variable: histogram with only the bin (min, max)
            if score_stats.min < score_stats.max:
                breakpoints = [score_stats.min, score_stats.max]
            # Keep constant-score endpoints distinct despite floating-point rounding
            else:
                value = score_stats.min
                upper = math.nextafter(value, math.inf)
                if math.isfinite(upper):
                    breakpoints = [value, upper]
                else:
                    breakpoints = [math.nextafter(value, -math.inf), value]

            # Add the total frequency and, if y was provided, the target frequencies
            freqs = [results.preparation_report.instance_number]
            if (
                target_freqs := results.preparation_report.target_value_frequencies
            ) is not None:
                target_freqs = [tuple(target_freqs[i] for i in target_indexes)]
            elif y is not None:
                target_freqs = [tuple(np.unique(y, return_counts=True)[1].tolist())]

        histogram = cls(
            breakpoints=breakpoints,
            freqs=freqs,
            target_freqs=target_freqs if y is not None else [],
            classes=le.classes_.tolist() if y is not None else [],
            **_compute_score_stats(x, freqs),
        )
        histogram._khiops_lookup = True
        return histogram

    @classmethod
    def from_data_and_breakpoints(
        cls, x, breakpoints: list[float], y=None
    ) -> "Histogram":
        """Builds a histogram from breakpoints and data.

        Parameters
        ----------
        x : array-like of shape (n_samples,) or (n_samples, 1)
            Values to discretize.
        breakpoints : list[float]
            Increasing bin edges; the first two may coincide for a singleton bin.
        y : array-like of shape (n_samples,) or (n_samples, 1), optional
            Target values corresponding to ``x``.

        Raises
        ------
        ValueError
            If scores, labels, or breakpoints violate the
            :ref:`input-requirements`, scores are empty, or sample counts differ.
        """
        # Check inputs
        x = _as_1d_array(_as_score_array(x, "x"), "x")
        _check_no_infinite_values(x, "x")
        if y is not None:
            y = _as_1d_array(y, "y")
            _check_no_missing_values(y, "y")
            check_consistent_length(x, y)
        if x.size == 0:
            raise ValueError("'x' must contain at least one sample.")
        if len(breakpoints) < 2:
            raise ValueError("`breakpoints` must contain at least two values.")
        _check_real_values(breakpoints, "breakpoints")
        for i, breakpoint in enumerate(breakpoints):
            if not isinstance(breakpoint, (int, np.integer)) and math.isnan(breakpoint):
                raise ValueError(f"`breakpoints` contains NaN at index {i}.")
            if not isinstance(breakpoint, (int, np.integer)) and math.isinf(breakpoint):
                raise ValueError(f"`breakpoints` contains infinity at index {i}.")
        for i in range(len(breakpoints) - 1):
            if (left := breakpoints[i]) > breakpoints[i + 1]:
                raise ValueError(f"Breakpoint at index {i} is not sorted: {left}")

        # Initialize the breakpoints, bin frequencies, and score statistics
        x_bin_indexes = _find_bin_indexes(breakpoints, x)
        freqs = np.bincount(x_bin_indexes, minlength=len(breakpoints) - 1).tolist()
        score_stats = _compute_score_stats(x, freqs)

        if y is None:
            return cls(breakpoints=breakpoints, freqs=freqs, **score_stats)
        else:
            # Obtain the class indexes of y
            le = LabelEncoder().fit(y)
            y_indexes = le.transform(y)

            # Count target observations in each bin
            target_freqs = _count_target_frequencies(
                x_bin_indexes, y_indexes, len(breakpoints) - 1, len(le.classes_)
            )

            return cls(
                breakpoints=breakpoints,
                freqs=freqs,
                target_freqs=target_freqs,
                classes=le.classes_.tolist(),
                **score_stats,
            )

    def __post_init__(self):
        # Reject complex inputs before comparisons or arithmetic can discard them
        for name in ("breakpoints", "freqs", "target_freqs", "classes", *_SCORE_STATS):
            _check_real_values(getattr(self, name), name)
        _check_no_missing_values(self.classes, "classes")

        # Preserve exact integer endpoints without fixed-width arithmetic
        self.breakpoints = [
            int(value) if isinstance(value, np.integer) else value
            for value in self.breakpoints
        ]

        # Check consistency of the constructor parameters
        if len(self.breakpoints) < 2:
            raise ValueError("`breakpoints` must contain at least two values.")
        for i, breakpoint in enumerate(self.breakpoints):
            if not isinstance(breakpoint, int) and math.isnan(breakpoint):
                raise ValueError(f"`breakpoints` contains NaN at index {i}.")
            if not isinstance(breakpoint, int) and math.isinf(breakpoint):
                raise ValueError(f"`breakpoints` contains infinity at index {i}.")
        for i in range(n_bins := len(self.breakpoints) - 1):
            left, right = self.breakpoints[i : i + 2]
            if left > right or (i > 0 and left == right):
                raise ValueError(
                    "`breakpoints` must be increasing, "
                    f"but at index {i} we have {left} >= {right}."
                )
        if (n_freqs := len(self.freqs)) != n_bins:
            raise ValueError(
                "`freqs` must match the size of `breakpoints` minus 1: "
                f"{n_freqs} != {n_bins}"
            )
        for i, freq in enumerate(self.freqs):
            if not isinstance(freq, (int, np.integer)) and not math.isfinite(freq):
                raise ValueError(
                    f"`freqs` must be finite, but at bin index {i} got {freq}."
                )
            if freq < 0:
                raise ValueError(
                    f"`freqs` must be nonnegative, but at bin index {i} got {freq}."
                )
        if self.target_freqs:
            if len(set(self.classes)) != len(self.classes):
                raise ValueError(
                    "`classes` must contain unique labels when `target_freqs` are "
                    "provided."
                )
            if (n_target_freqs := len(self.target_freqs)) != n_freqs:
                raise ValueError(
                    "`target_freqs` length different from that of `freqs`: "
                    f"({n_target_freqs} != {n_freqs}"
                )
            for i, tfreqs in enumerate(self.target_freqs):
                if len(tfreqs) != len(self.classes):
                    raise ValueError(
                        f"`target_freqs` at bin index {i} has a length different from "
                        f"the number of classes: {len(tfreqs)} != {len(self.classes)}."
                    )
                for k, tfreq in enumerate(tfreqs):
                    if not isinstance(tfreq, (int, np.integer)) and not math.isfinite(
                        tfreq
                    ):
                        raise ValueError(
                            "`target_freqs` must be finite, "
                            f"but at bin index {i}, class index {k} got {tfreq}."
                        )
                    if tfreq < 0:
                        raise ValueError(
                            "`target_freqs` must be nonnegative, "
                            f"but at bin index {i}, class index {k} got {tfreq}."
                        )
                target_total = sum(
                    int(freq) if isinstance(freq, np.integer) else freq
                    for freq in tfreqs
                )
                if target_total != self.freqs[i]:
                    raise ValueError(
                        f"`target_freqs` at bin index {i} sums different from the bin "
                        f"frequency: {target_total} != {self.freqs[i]}"
                    )

        # Promote NumPy integers to avoid fixed-width overflow during summation
        total_freq = sum(
            int(freq) if isinstance(freq, np.integer) else freq for freq in self.freqs
        )
        if not isinstance(total_freq, int) and not math.isfinite(total_freq):
            raise ValueError("`freqs` must have a finite total frequency.")
        if total_freq == 0:
            raise ValueError("`freqs` must have a positive total frequency.")
        self._check_score_stats()

        # Initialize the densities and target probabilities
        self.densities = []
        for i, freq in enumerate(self.freqs):
            left, right = self.breakpoints[i : i + 2]
            probability = freq / total_freq
            # Halve finite endpoints when their difference would overflow
            if left == right:
                density = math.inf if freq > 0 else 0.0
            elif (
                not isinstance(left, int)
                and not isinstance(right, int)
                and math.isfinite(left)
                and math.isfinite(right)
                and left < 0 < right
                and right > sys.float_info.max + left
            ):
                density = (probability / 2) / (right / 2 - left / 2)
            else:
                width = right - left
                if isinstance(width, int) and width.bit_length() > 1023:
                    shift = width.bit_length() - 1023
                    density = math.ldexp(probability / (width >> shift), -shift)
                else:
                    density = probability / width
            self.densities.append(
                sys.float_info.max if density == math.inf else density
            )
        if self.target_freqs:
            target_probas = []
            for bin_freq, bin_target_freqs in zip(
                self.freqs, self.target_freqs, strict=True
            ):
                if bin_freq > 0:
                    target_probas.append(
                        tuple(tfreq / bin_freq for tfreq in bin_target_freqs)
                    )
                else:
                    target_probas.append(tuple(0 for _ in bin_target_freqs))

            # Initialize the target probabilities
            self.target_probas = target_probas

    def _check_score_stats(self):
        """Validates the optional per-bin score statistics."""
        # Require all score statistics or none, with one entry per bin
        provided = [name for name in _SCORE_STATS if len(getattr(self, name))]
        if not provided:
            return
        if len(provided) != len(_SCORE_STATS):
            missing = [name for name in _SCORE_STATS if name not in provided]
            raise ValueError(
                "Score statistics must be all provided or all omitted; "
                f"missing {missing}."
            )
        for name in _SCORE_STATS:
            if (n_entries := len(getattr(self, name))) != self.n_bins:
                raise ValueError(
                    f"`{name}` must have one entry per bin: "
                    f"{n_entries} != {self.n_bins}"
                )

        # Check the shape and value domain of each bin's statistics
        previous_max = None
        for i, (freq, mean, score_range, lower, upper) in enumerate(
            zip(
                self.freqs,
                *(getattr(self, name) for name in _SCORE_STATS),
                strict=True,
            )
        ):
            if len(score_range) != 2:
                raise ValueError(
                    f"`score_ranges` at bin index {i} must be a (min, max) pair."
                )
            for name, moments in (
                ("score_lower_moments", lower),
                ("score_upper_moments", upper),
            ):
                if len(moments) != 3:
                    raise ValueError(
                        f"`{name}` at bin index {i} must be an "
                        "(n, deviation sum, squared deviation sum) triple."
                    )
            if not all(
                isinstance(value, (int, np.integer)) or math.isfinite(value)
                for value in (mean, *score_range, lower[0], upper[0])
            ):
                raise ValueError(
                    "Score means, ranges, and counts must be finite, "
                    f"but at bin index {i} they are not."
                )
            if any(math.isnan(value) for value in (*lower[1:], *upper[1:])):
                raise ValueError(
                    f"Score deviation sums must not be NaN at bin index {i}."
                )
            if any(value < 0 for value in (*lower, *upper)):
                raise ValueError(
                    "Score moment counts and deviation sums must be nonnegative, "
                    f"but at bin index {i} they are not."
                )

            # Check consistency with the bin frequency and neighboring bins
            side_total = lower[0] + upper[0]
            exact = all(
                isinstance(value, (int, np.integer))
                for value in (lower[0], upper[0], freq)
            )
            if side_total != freq and (
                exact or not math.isclose(side_total, freq, rel_tol=1e-9)
            ):
                raise ValueError(
                    f"Score moment counts at bin index {i} sum different from the "
                    f"bin frequency: {side_total} != {freq}"
                )
            if freq == 0:
                if any(value != 0 for value in (mean, *score_range, *lower, *upper)):
                    raise ValueError(
                        f"Score statistics must be zero at empty bin index {i}."
                    )
                continue
            low, high = score_range
            if lower[0] == 0:
                raise ValueError(
                    "`score_lower_moments` must have a positive count in nonempty "
                    f"bins, but at bin index {i} it is zero."
                )
            if not low <= mean <= high:
                raise ValueError(
                    f"`score_means` at bin index {i} must lie within its score "
                    f"range: {mean} is not in [{low}, {high}]."
                )
            if previous_max is not None and low < previous_max:
                raise ValueError(
                    "`score_ranges` must be ordered across nonempty bins, but at "
                    f"bin index {i} the minimum {low} is below the previous "
                    f"maximum {previous_max}."
                )
            previous_max = high

    def find(self, value: float) -> int:
        """Returns the histogram bin index for a scalar value.

        Parameters
        ----------
        value : float
            Value to look up in the histogram bins.

        Returns
        -------
        int
            Index of the bin containing ``value``.

        Raises
        ------
        ValueError
            If value violates the score :ref:`input-requirements` or is not scalar.
        """
        value = _as_score_array(value, "value")
        if value.ndim != 0:
            raise ValueError("'value' must be a scalar.")
        _check_no_infinite_values(value, "value")
        if self._khiops_lookup:
            value = _normalize_khiops_scores(value)
        value = value.item()
        if isinstance(value, np.integer):
            value = int(value)
        if value <= self.breakpoints[0]:
            return 0
        elif value >= self.breakpoints[-1]:
            return len(self.breakpoints) - 2
        else:
            return bisect.bisect_left(self.breakpoints, value) - 1

    def vfind(self, values):
        """Returns the histogram bin indexes for an array of values.

        Parameters
        ----------
        values : :external:term:`array-like`
            Values to look up in the histogram bins.

        Returns
        -------
        :external:term:`array-like`
            Indexes of the bins containing ``values``.

        Raises
        ------
        ValueError
            If values violate the score :ref:`input-requirements`.
        """
        values = _as_score_array(values, "values")
        _check_no_infinite_values(values, "values")
        if self._khiops_lookup:
            values = _normalize_khiops_scores(values)
        return _find_bin_indexes(self.breakpoints, values)


def calibration_error(
    y_scores,
    y,
    method: str = "label-bin",
    histogram_method: str = "khiops",
    max_bins: int = 0,
    multi_class_method: str = "top-label",
    *,
    correction: str = "v-ece-khalib",
    n_splits: int = 5,
    random_state=0,
):
    r"""Estimates calibration error with in-sample or cross-fitted methods.

    By default, uses cross-validated histogram-based V-ECE with
    ``method="label-bin"``. Set ``correction="v-ece-beta"`` for beta-calibrated
    V-ECE or ``correction="none"`` for the in-sample ECE estimators.

    Parameters
    ----------
    y_scores : array-like of shape (n_samples,) or (n_samples, n_classes)
        Scores or probabilities. For binary ECE, the positive class is the second
        distinct label in sorted order; for two-column binary scores, column 1
        contains scores for that class, and single-column binary scores are also
        accepted. For multiclass scores, columns correspond to the numerical or
        lexicographical order of the labels in ``y``, with every class present in
        ``y``.
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target class labels.
    method : {"label-bin", "bin"}, default="label-bin"
        ECE estimation method. With ``correction="v-ece-khalib"``, selects either a
        sample-wise label-bin direction or a uniform bin-level direction.
        Beta-calibrated V-ECE only supports ``"label-bin"``.
    multi_class_method : {"top-label", "classwise"}, default="top-label"
        Multiclass ECE estimation method:

        - "top-label": Estimates ECE on the predicted-class confidence scores.
          Ties select the first maximal score column.
        - "classwise": Estimates one-vs-rest ECE per class and averages them
          weighted by class prevalence in ``y``.
    histogram_method : {"khiops", "eq-freq", "eq-width"}, default="khiops"
        Histogram method:

        - "khiops": Non-parametric regularized histogram method (MODL) that
          partitions scores so the target distribution is constant within each bin.
        - "eq-freq": Equal-frequency quantile bins, with boundaries midway
          between adjacent distinct scores. Tied scores stay in the same bin, so
          bin counts can differ.
        - "eq-width": Equal-width bins.

        For "eq-freq" and "eq-width", ``y`` does not affect bin boundaries.
        Ignored by beta-calibrated V-ECE.
    max_bins : int, default=0
        Upper bound on the number of bins; fewer bins are created when the data
        or regularization supports fewer splits. ``0`` means:

        - For "khiops": no limit on the number of bins.
        - For "eq-freq" or "eq-width": a maximum of 10 bins.

        Validated but otherwise ignored by beta-calibrated V-ECE.
    correction : {"none", "v-ece-khalib", "v-ece-beta"}, default="v-ece-khalib"
        Selects the in-sample ECE estimator or cross-fitted V-ECE, with directions
        estimated from fold-specific training histograms or beta calibration.
    n_splits : int, default=5
        Number of shuffled, unstratified folds used by V-ECE.
    random_state : int, RandomState instance or None, default=0
        Random seed used to shuffle V-ECE folds.

    Raises
    ------
    ValueError
        If inputs violate the :ref:`input-requirements` or the input
        requirements described in Notes.
    TypeError
        ``random_state`` is a boolean.
    RuntimeError
        Beta calibration optimization fails.

    Notes
    -----
    .. rubric:: Input requirements

    Top-label ECE requires both correct and incorrect predictions, and classwise
    ECE requires both positive and negative examples per class. With
    either V-ECE correction, scores must lie in [0, 1], ``multi_class_method``
    must be ``"top-label"``, and ``n_splits`` must be an integer in
    ``[2, n_samples]``. See :ref:`input-requirements` for common score, label,
    and option rules.

    .. rubric:: In-sample ECE

    The in-sample estimators described in [RCSM22]_ approximate the theoretical
    calibration error:

    .. math::
        \mathbb{E}\left[ \left| \mathbb{P}\left[ Y = 1 | S \right] - S  \right| \right]

    where :math:`(S, Y)` is a random vector in
    :math:`[0, 1] \times \lbrace{0, 1\rbrace}`, :math:`S` represents the
    normalized classifier score, and :math:`Y` is the target.

    Let :math:`\lbrace {B_i} \rbrace _{i=1}^I` be a binning of :math:`[0,1]` and
    :math:`\lbrace (s_n, y_n) \rbrace_{n=1}^N` be a sample drawn from :math:`(S, Y)`.

    The **label-bin** ECE estimator is:

    .. math::
        \text{ECE}_{\text{lb}} = \frac{1}{N} \sum_{n=1}^N \sum_{i = 1}^I
           \mathbb{1}_{s_n \in B_i} \left| s_n - \bar{y_i} \right|

    where :math:`\bar{y_i}` is the sample mean of :math:`Y` in bin :math:`B_i`:

    .. math::
        \frac{\sum_{n=1}^N \mathbb{1}_{s_n \in B_i} \cdot y_n}{|B_i|}.

    The **bin** ECE estimator is:

    .. math::
        \text{ECE}_{\text{bin}} = \sum_{i = 1}^I
           \frac{\left| B_i \right| }{N} \left| \bar{s_i} - \bar{y_i} \right|

    where :math:`\bar{y_i}` is as above, and :math:`\bar{s_i}` is the sample
    mean of :math:`S` in bin :math:`B_i`:

    .. math::
        \frac{\sum_{n=1}^N \mathbb{1}_{s_n \in B_i} \cdot s_n}{|B_i|}.

    The **bin** estimator is a lower bound on the true ECE for any binning, and a
    lower bound on the **label-bin** estimator for a fixed binning.

    .. rubric:: Cross-validated V-ECE

    Histogram-based **V-ECE** [BBBJH26]_ estimates directions from fold-specific
    training histograms. For fold :math:`m`, let :math:`\mathcal{F}_m`
    denote its held-out samples, and let :math:`\bar{y}_{i,-m}` and
    :math:`\bar{s}_{i,-m}` be the training-complement label and score means in bin
    :math:`B_i` of that fold's histogram.

    The **label-bin** V-ECE compares each held-out score with its training-bin label
    mean:

    .. math::
        \text{V-ECE}_{\text{lb}} = \max\left(0, \frac{1}{N}
        \sum_m \sum_{n \in \mathcal{F}_m}
        \sum_{i=1}^{I_{-m}} \mathbb{1}_{s_n \in B_i}
        \operatorname{sign}(s_n-\bar{y}_{i,-m})(s_n-y_n)\right).

    The **bin** V-ECE applies the direction from the training-bin mean score and
    label to every held-out sample in the bin:

    .. math::
        \text{V-ECE}_{\text{bin}} = \max\left(0, \frac{1}{N}
        \sum_m \sum_{n \in \mathcal{F}_m}
        \sum_{i=1}^{I_{-m}} \mathbb{1}_{s_n \in B_i}
        \operatorname{sign}(\bar{s}_{i,-m}-\bar{y}_{i,-m})(s_n-y_n)\right).

    The direction is zero for an empty training bin.

    Beta-calibrated V-ECE fits :math:`g_{-m}(p)=\operatorname{sigmoid}(a\log(p)
    - b\log(1-p)+c)` on each training complement, minimizing binary log loss
    summed over the training samples plus :math:`(a^2+b^2)/2`. Scores are
    clipped to :math:`[10^{-15}, 1-10^{-15}]` for fitting and prediction. A
    single-class training complement predicts its constant class probability.
    With :math:`g_{-m}(s_n)` evaluated using the clipped score, the estimator is:

    .. math::
        \text{V-ECE}_{\text{beta}} = \max\left(0, \frac{1}{N}
        \sum_m \sum_{n \in \mathcal{F}_m}
        \operatorname{sign}(s_n-g_{-m}(s_n))(s_n-y_n)\right),

    where :math:`s_n` outside :math:`g_{-m}` is the original, unclipped score.

    Cross-fitting makes the signed projection unbiased for the fitted direction
    before zero clipping [BBBJH26]_. Evaluating histogram directions and residuals
    on the full sample without fold splitting recovers the in-sample estimators.

    .. rubric:: Default parameters

    The default configuration is **V-ECE** with **label-bin** error estimation and
    **khiops** binning:

    - **V-ECE** estimates the signed projection without in-sample bias before
      zero clipping. It can be more accurate when CE is small, where in-sample
      estimators perform poorly, at the cost of greater computation.
    - **label-bin** is exact when the conditional probability
      :math:`\mathbb{P}\left[ Y = 1 | S = s\right]` is piecewise constant in
      :math:`s`. The **bin** method is systematically biased in this case.
    - **khiops** binning produces a conditional-probability estimate that
      converges to the ground truth as the sample size grows.
    """
    # Validate estimation methods before computing histogram statistics
    if correction not in ("none", "v-ece-khalib", "v-ece-beta"):
        raise ValueError(
            "'correction' must be 'none', 'v-ece-khalib' or 'v-ece-beta'. "
            f"Got {correction!r}."
        )
    if correction != "none":
        if isinstance(n_splits, (bool, np.bool_)) or not isinstance(
            n_splits, (int, np.integer)
        ):
            raise ValueError("'n_splits' must be an integer of at least 2.")
        if n_splits < 2:
            raise ValueError(f"'n_splits' must be at least 2. It is {n_splits}.")
        if isinstance(random_state, (bool, np.bool_)):
            raise TypeError("'random_state' must not be a boolean.")
    max_bins = _validate_max_bins(max_bins)
    if method not in ("label-bin", "bin"):
        raise ValueError(f"'method' must be 'label-bin' or 'bin'. Got {method!r}.")
    if correction == "v-ece-beta" and method != "label-bin":
        raise ValueError("'method' must be 'label-bin' with beta-calibrated V-ECE.")
    if multi_class_method not in ("top-label", "classwise"):
        raise ValueError(
            "'multi_class_method' must be 'top-label' or 'classwise'. "
            f"Got {multi_class_method!r}."
        )

    # Normalize labels while preserving binary and multiclass score matrices
    y = _as_1d_array(y, "y")
    _check_no_missing_values(y, "y")
    y_scores = _as_score_array(y_scores, "y_scores")
    if y_scores.ndim not in (1, 2) or (y_scores.ndim == 2 and y_scores.shape[1] == 0):
        raise ValueError(
            "'y_scores' must be either a 1-D or 2-D array-like object, "
            f"but its shape is {y_scores.shape}"
        )
    check_consistent_length(y_scores, y)
    _check_no_infinite_values(y_scores, "y_scores")
    if correction != "none" and (np.any(y_scores < 0) or np.any(y_scores > 1)):
        raise ValueError("'y_scores' must contain values in [0, 1] with V-ECE.")
    if correction != "none" and n_splits > len(y):
        raise ValueError(
            f"'n_splits' must not exceed the number of samples ({len(y)})."
        )

    # Binary ECE uses the positive-class column when two columns are supplied
    if y_scores.ndim == 1 or y_scores.shape[1] <= 2:
        binary_scores = y_scores if y_scores.ndim == 1 else y_scores[:, -1]
        if len(np.unique(y)) != 2:
            raise ValueError(
                "Binary ECE requires exactly two distinct target labels in 'y'."
            )
        binary_y = LabelEncoder().fit_transform(y)
        if correction != "none":
            return _binary_v_ece(
                binary_scores,
                binary_y,
                correction=correction,
                method=method,
                histogram_method=histogram_method,
                max_bins=max_bins,
                n_splits=n_splits,
                random_state=random_state,
            )
        return _binary_ece(
            binary_scores,
            binary_y,
            method=method,
            histogram_method=histogram_method,
            max_bins=max_bins,
        )
    # 2-D array with > 2 columns: Multi-class ECE
    else:
        if correction != "none" and multi_class_method == "classwise":
            raise ValueError("'multi_class_method' must be 'top-label' with V-ECE.")
        le = LabelEncoder().fit(y)
        if len(le.classes_) != y_scores.shape[1]:
            raise ValueError(
                "Number of distinct labels in 'y' must match the number of "
                "columns in multiclass 'y_scores': "
                f"{len(le.classes_)} != {y_scores.shape[1]}."
            )
        if multi_class_method == "top-label":
            prediction_indexes = np.argmax(y_scores, axis=1)
            y_preds = (y == le.classes_[prediction_indexes]).astype(int)
            y_pred_scores = y_scores[np.arange(len(y)), prediction_indexes]
            if len(np.unique(y_preds)) != 2:
                raise ValueError(
                    "Top-label ECE requires both correct and incorrect predictions."
                )
            if correction != "none":
                return _binary_v_ece(
                    y_pred_scores,
                    y_preds,
                    correction=correction,
                    method=method,
                    histogram_method=histogram_method,
                    max_bins=max_bins,
                    n_splits=n_splits,
                    random_state=random_state,
                )
            return _binary_ece(
                y_pred_scores,
                y_preds,
                method=method,
                histogram_method=histogram_method,
                max_bins=max_bins,
            )
        else:
            assert multi_class_method == "classwise"
            y_binarized = label_binarize(y, classes=le.classes_)
            class_eces = []
            for k in range(y_scores.shape[1]):
                if len(np.unique(y_binarized[:, k])) != 2:
                    raise ValueError(
                        "Classwise ECE requires both positive and negative examples "
                        f"for class {le.classes_[k]!r}."
                    )
                class_eces.append(
                    _binary_ece(
                        y_scores[:, k],
                        y_binarized[:, k],
                        method=method,
                        histogram_method=histogram_method,
                        max_bins=max_bins,
                    )
                )
            class_probas = np.unique(y, return_counts=True)[1] / len(y)
            return float(np.dot(class_eces, class_probas))


def _safe_divide(numerator, denominator):
    """Divides elementwise, returning zero where the denominator is zero."""
    denominator = np.asarray(denominator, dtype=float)
    return np.divide(
        numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )


def _bin_directions(
    fit_scores,
    fit_y,
    eval_scores,
    method: str,
    histogram_method: str,
    max_bins: int,
):
    """Computes bin directions for `eval_scores` from bins fitted on the fit data.

    Returns the directions (zero in bins empty in the fit data) and the fit label
    mean of each evaluated score's bin.
    """
    # Fit bins on the fit data (Khiops yields one bin for a single-class target)
    if histogram_method == "khiops" and np.unique(fit_y).size == 1:
        histogram = Histogram.from_data_and_breakpoints(
            fit_scores, breakpoints=[0.0, 1.0], y=fit_y
        )
    else:
        histogram = Histogram.from_data(
            fit_scores, y=fit_y, method=histogram_method, max_bins=max_bins
        )

    # Locate both sets of scores
    n_bins = histogram.n_bins
    fit_bins = histogram.vfind(fit_scores)
    eval_bins = histogram.vfind(eval_scores)

    # Fit means per bin; empty bins get zero direction below
    counts = np.bincount(fit_bins, minlength=n_bins)
    label_sums = np.bincount(fit_bins, weights=fit_y, minlength=n_bins)
    label_means = _safe_divide(label_sums, counts)[eval_bins]

    # Compare the label mean with the score (label-bin) or mean score (bin)
    if method == "label-bin":
        reference = eval_scores
    else:
        score_sums = np.bincount(fit_bins, weights=fit_scores, minlength=n_bins)
        reference = _safe_divide(score_sums, counts)[eval_bins]
    directions = np.where(counts[eval_bins] > 0, np.sign(reference - label_means), 0)

    return directions, label_means


def _beta_directions(fit_scores, fit_y, eval_scores):
    """Computes directions from beta calibration fitted on the training data."""
    if np.unique(fit_y).size == 1:
        return np.sign(eval_scores - fit_y[0])

    def features(scores):
        scores = np.clip(scores, 1e-15, 1 - 1e-15)
        return np.column_stack(
            (np.log(scores), -np.log1p(-scores), np.ones(len(scores)))
        )

    # Fit regularized beta calibration in logit space
    fit_features = features(fit_scores)

    def loss_and_gradient(params):
        logits = fit_features @ params
        loss = np.sum(np.logaddexp(0, (1 - 2 * fit_y) * logits))
        loss += np.dot(params[:2], params[:2]) / 2
        gradient = fit_features.T @ (expit(logits) - fit_y)
        gradient[:2] += params[:2]
        return loss, gradient

    result = minimize(
        loss_and_gradient,
        [1.0, 1.0, 0.0],
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Beta calibration optimization failed: {result.message}")
    return np.sign(eval_scores - expit(features(eval_scores) @ result.x))


def _binary_v_ece(
    y_scores,
    y,
    correction: str,
    method: str,
    histogram_method: str,
    max_bins: int,
    n_splits: int,
    random_state,
):
    """Estimates binary V-ECE from cross-fitted directions."""
    y_scores = np.asarray(y_scores, dtype=float)
    y = np.asarray(y, dtype=np.int8)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    signed_projection = 0.0

    # Project held-out residuals on directions learned from the training complement
    for train_indexes, eval_indexes in splitter.split(y_scores):
        eval_scores = y_scores[eval_indexes]
        if correction == "v-ece-beta":
            directions = _beta_directions(
                y_scores[train_indexes], y[train_indexes], eval_scores
            )
        else:
            directions, _ = _bin_directions(
                y_scores[train_indexes],
                y[train_indexes],
                eval_scores,
                method,
                histogram_method,
                max_bins,
            )
        signed_projection += np.dot(directions, eval_scores - y[eval_indexes])

    return max(0.0, float(signed_projection / len(y)))


def _binary_ece(
    y_scores,
    y,
    method: str = "label-bin",
    histogram_method: str = "khiops",
    max_bins: int = 0,
):
    """Estimates binary ECE with labels encoded as 0 and 1.

    See `calibration_error` for details.
    """
    y_scores = np.asarray(_as_1d_array(y_scores, "y_scores"), dtype=float)
    y = np.asarray(_as_1d_array(y, "y"), dtype=np.int8)
    assert len(np.unique(y)) == 2

    # In-sample, the direction-weighted gap to the bin label mean is the L1 ECE
    directions, label_means = _bin_directions(
        y_scores, y, y_scores, method, histogram_method, max_bins
    )
    return float(np.dot(directions, y_scores - label_means) / len(y))


class KhalibClassifier(ClassifierMixin, MetaEstimatorMixin, BaseEstimator):
    """Classifier calibration via Khiops.

    Calibrates classifier probabilities or decision scores using Khiops
    regularized histograms (MODL).

    For binary classifiers, fits a Khiops histogram on the positive-class scores.
    By default, calibrated probabilities interpolate linearly between the bin
    positive-class probabilities (see `calibrate_binary`); with
    ``method="khiops"``, each score maps to the probability of its bin.

    For multiclass classifiers, fits a one-vs-rest Khiops histogram per class,
    applies binary calibration to each class score, and normalizes the resulting
    probabilities to sum to one.

    Follows the `~sklearn.calibration.CalibratedClassifierCV` interface without
    cross-validation, because MODL histograms are regularized.

    .. _KhiopsClassifier: https://khiops.org/11.0.0-b.0/api-docs/python-api/api/sklearn/generated/khiops.sklearn.estimators.html#khiops.sklearn.estimators.KhiopsClassifier

    Parameters
    ----------
    estimator : estimator instance, default=None
        Classifier whose outputs are calibrated for `predict_proba`. If ``None``,
        trains a `KhiopsClassifier`_. If unfitted, fits a clone on
        :paramref:`train_size` samples. If already fitted, copies the estimator
        for calibration.
    train_size : float or int, default=0.75
        Training-split size passed to `~sklearn.model_selection.train_test_split`.
        Used only when :paramref:`estimator` is ``None`` or unfitted.
    random_state : int, RandomState instance or None, default=None
        Random seed passed to `~sklearn.model_selection.train_test_split`. Used
        only when :paramref:`estimator` is ``None`` or unfitted.
    method : {"khiops-linear", "khiops"}, default="khiops-linear"
        Calibration method:

        - "khiops-linear": Piecewise-linear interpolation of the histogram bin
          probabilities, as described in `calibrate_binary`.
        - "khiops": Histogram bin probabilities (staircase calibration).
    force_edges : bool, default=True
        *"khiops-linear" only*: If ``True``, pins the calibrated probabilities to
        0 at score 0 and to 1 at score 1. Requires scores in [0, 1].

    Attributes
    ----------
    fitted_estimator_ :
        Independent fitted classifier used for calibration; an instance of
        `KhiopsClassifier`_ when :paramref:`estimator` is ``None``.
    histograms_ : list of size 1 or n_classes
        For binary classification, a single-element list with the positive-class
        `Histogram`. For multiclass classification, a list of ``n_classes``
        one-vs-rest `Histogram` instances.
    curves_ : list of tuple or None
        For "khiops-linear", the ``(node_scores, node_probas)`` arrays of the
        positive-class calibration curve of each histogram in ``histograms_``;
        ``None`` for "khiops".
    classes_ : ndarray of shape (n_classes,)
        Class labels in the column order returned by `predict_proba`. For binary
        classification, the second class is positive and its probability is in
        column 1.
    """

    def __init__(
        self,
        estimator=None,
        train_size=0.75,
        random_state=None,
        method="khiops-linear",
        force_edges=True,
    ):
        """See class docstring."""
        self.estimator = estimator
        self.train_size = train_size
        self.random_state = random_state
        self.method = method
        self.force_edges = force_edges

    def fit(self, X, y):  # noqa: N803
        """Fits the calibrated model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training features (or calibration features when :paramref:`estimator`
            is already fitted).
        y : array-like of shape (n_samples,)
            Target class labels.

        Returns
        -------
        self
            Fitted estimator instance.

        Raises
        ------
        ValueError
            If inputs violate the :ref:`input-requirements`, calibration labels
            do not match the estimator's classes, multiclass decision scores
            use an unsupported layout, ``method`` is unsupported, or the
            "khiops-linear" constraints are unsatisfiable.
        TypeError
            ``random_state`` is a boolean or ``force_edges`` is not a boolean.
        RuntimeError
            If the "khiops-linear" optimizer fails.

        Notes
        -----
        .. rubric:: Calibration requirements

        Calibration labels must contain at least two classes and exactly match
        the fitted estimator's classes. Features can be sparse, unlike scores
        and labels. Multiclass decision scores must not use
        ``decision_function_shape="ovo"``, including inside pipelines or searches.

        .. rubric:: Fitted state

        Fitted attributes are updated only after calibration succeeds; a failed
        refit preserves the previous fitted state. The supplied estimator is cloned
        before fitting, or copied if already fitted, isolating this classifier from
        later changes to it.
        """
        # Validate features and reject unsupported sparse inputs
        _check_classifier_features(X)
        if isinstance(self.random_state, (bool, np.bool_)):
            raise TypeError("'random_state' must not be a boolean.")
        if not isinstance(self.force_edges, (bool, np.bool_)):
            raise TypeError("'force_edges' must be a boolean.")
        _check_calibration_method(self.method)
        for name, values in (
            ("y", y),
            ("train_size", self.train_size),
            ("random_state", self.random_state),
        ):
            _check_real_values(values, name)
        _check_no_missing_values(y, "y")

        # Isolate the estimator from subsequent changes by its caller
        estimator = self.estimator if self.estimator is not None else KhiopsClassifier()
        try:
            check_is_fitted(estimator)
        except NotFittedError:
            fitted_estimator = clone(estimator)
            x_train, x_calib, y_train, y_calib = train_test_split(
                X, y, train_size=self.train_size, random_state=self.random_state
            )
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"Sample datasets location does not exist \(",
                    category=UserWarning,
                    module=r"khiops\.core\.internals\.runner",
                )
                fitted_estimator.fit(x_train, y_train)
        else:
            fitted_estimator = deepcopy(estimator)
            x_calib, y_calib = X, y

        # Require calibration examples for every estimator class
        calibration_classes = np.unique(y_calib)
        _check_real_values(fitted_estimator.classes_, "classes")
        if len(calibration_classes) < 2 or not np.array_equal(
            calibration_classes, fitted_estimator.classes_
        ):
            raise ValueError(
                "Calibration labels must contain at least two classes and exactly "
                "match the fitted estimator's classes. "
                f"Got {calibration_classes.tolist()!r}; "
                f"expected {fitted_estimator.classes_.tolist()!r}."
            )

        # Estimate the uncalibrated scores
        scores = _get_classifier_scores(fitted_estimator, x_calib)

        # Binary classification
        if (n_classes := len(fitted_estimator.classes_)) == 2:
            histograms = [Histogram.from_data(scores, y_calib)]
        # Multiclass classification: One-vs-Rest
        else:
            y_binarized = label_binarize(y_calib, classes=fitted_estimator.classes_)
            histograms = [
                Histogram.from_data(scores[:, k], y_binarized[:, k])
                for k in range(n_classes)
            ]

        # Fit the linear calibration curves
        curves = None
        if self.method == "khiops-linear":
            curves = [
                _fit_linear_curve(histogram, self.force_edges)
                for histogram in histograms
            ]

        # Publish matching estimator and calibration state only after success
        self.fitted_estimator_ = fitted_estimator
        self.histograms_ = histograms
        self.curves_ = curves
        return self

    @property
    def classes_(self):
        """Class labels in probability column order."""
        check_is_fitted(self, ["fitted_estimator_", "histograms_"])
        return self.fitted_estimator_.classes_

    def predict(self, X):  # noqa: N803
        """Predicts class labels from calibrated probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def predict_proba(self, X):  # noqa: N803
        """Estimates calibrated class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input features.

        Returns
        -------
        P : array-like of shape (n_samples, n_classes)
            Estimated calibrated probabilities per class.

        Raises
        ------
        ValueError
            If features or scores violate the :ref:`input-requirements`,
            multiclass decision scores use an unsupported layout, or zero-sum
            calibrated probabilities have no valid fallback.

        Warns
        -----
        UserWarning
            If multiclass calibrated probabilities sum to zero. Uncalibrated
            probabilities are returned for those samples instead.

        Notes
        -----
        .. rubric:: Score layout

        Multiclass decision scores must not use ``decision_function_shape="ovo"``,
        including inside pipelines or searches. Features can be sparse.

        .. rubric:: Zero-sum probabilities

        If all calibrated class probabilities for a sample are zero, the fitted
        estimator must provide finite, nonnegative ``predict_proba`` values
        summing to one, which are used for the affected samples.
        """
        # Check that is fitted
        check_is_fitted(self, ["fitted_estimator_", "histograms_", "curves_"])
        _check_classifier_features(X)

        # Estimate the uncalibrated scores
        scores = _get_classifier_scores(self.fitted_estimator_, X)
        curves = self.curves_ or [None] * len(self.histograms_)

        # Binary classification
        if len(self.histograms_) == 1:
            y_scores = _as_1d_array(_as_score_array(scores, "y_scores"), "y_scores")
            calibrated_probas = _map_binary_scores(
                y_scores, self.histograms_[0], curves[0]
            )
        # Multiclass classification: One-vs-Rest
        else:
            calibrated_probas = np.empty(scores.shape)
            for k, (histogram, curve) in enumerate(
                zip(self.histograms_, curves, strict=True)
            ):
                y_scores = _as_1d_array(
                    _as_score_array(scores[:, k], "y_scores"), "y_scores"
                )
                calibrated_probas[:, k] = _map_binary_scores(
                    y_scores, histogram, curve
                )[:, 1]

            # Detect zero-sum calibration
            normalization_factors = calibrated_probas.sum(axis=1)
            zero_sum_rows = np.flatnonzero(normalization_factors == 0)
            if zero_sum_rows.size:
                # Decision scores cannot serve as fallback probabilities
                if not hasattr(self.fitted_estimator_, "predict_proba"):
                    raise ValueError(
                        "Cannot fall back to uncalibrated probabilities for samples "
                        f"{zero_sum_rows.tolist()}: the fitted estimator does not "
                        "provide predict_proba."
                    )

                # Require valid probabilities for the fallback
                fallback_probas = scores[zero_sum_rows]
                if (
                    not np.all(np.isfinite(fallback_probas))
                    or np.any(fallback_probas < 0)
                    or not np.allclose(fallback_probas.sum(axis=1), 1)
                ):
                    raise ValueError(
                        "Cannot fall back to uncalibrated probabilities for samples "
                        f"{zero_sum_rows.tolist()}: predict_proba returned invalid "
                        "probabilities."
                    )

                # Fall back only for affected samples
                warnings.warn(
                    "Calibrated probabilities sum to zero for samples "
                    f"{zero_sum_rows.tolist()}; using uncalibrated probabilities "
                    "for those samples.",
                    UserWarning,
                    stacklevel=2,
                )
                calibrated_probas[zero_sum_rows] = fallback_probas

            # Normalize only the calibrated samples
            nonzero_sum_rows = normalization_factors != 0
            calibrated_probas[nonzero_sum_rows] /= normalization_factors[
                nonzero_sum_rows, np.newaxis
            ]

        return calibrated_probas


def calibrate_binary(
    y_scores,
    histogram: Histogram,
    only_positive: bool = False,
    method: str = "khiops-linear",
    force_edges: bool = True,
):
    """Calibrates binary scores with a histogram.

    Calibrates binary classification scores directly without fitting a
    `KhalibClassifier` estimator.

    Parameters
    ----------
    y_scores : array-like of shape (n_samples,) or (n_samples, 1)
        Scores for the second class in ``histogram.classes``.
    histogram : `Histogram`
        Binary histogram with target statistics. Its class order defines the
        output probability-column order; the second class is positive.
    only_positive : bool, default=False
        If ``True``, returns a 1-D array of positive-class probabilities;
        otherwise returns a 2-D array of probabilities for both classes.
    method : {"khiops-linear", "khiops"}, default="khiops-linear"
        Calibration method:

        - "khiops-linear": Piecewise-linear calibration based on the
          positive-class bin probabilities, as described below.
        - "khiops": Maps each score to the positive-class probability of its
          bin (staircase calibration).
    force_edges : bool, default=True
        *"khiops-linear" only*: If ``True``, also pins the calibrated
        probability to 0 at score 0 and to 1 at score 1. Requires scores in
        [0, 1].

    Raises
    ------
    ValueError
        If ``method`` is unsupported, scores violate the :ref:`input-requirements`,
        or the histogram lacks binary target statistics. For "khiops-linear",
        also if the histogram lacks score statistics or the calibration
        constraints are unsatisfiable. For "khiops", also if scores map to
        empty bins.
    RuntimeError
        If the linearization optimizer fails.
    TypeError
        ``only_positive`` or ``force_edges`` is not a boolean.

    Notes
    -----
    .. rubric:: Input requirements

    The histogram must have target frequencies for two classes. Empty score
    arrays are accepted. See :ref:`input-requirements` for common score rules.

    .. rubric:: Linear calibration

    The calibration curve is piecewise linear, with nodes at the mean score of
    each nonempty bin and flat tails beyond the outer nodes. Node probabilities
    minimize the squared deviation from the bin probabilities over the
    histogram's scores, subject to [0, 1] bounds and a mean calibrated
    probability equal to the histogram's positive rate. Histograms built with
    `Histogram.from_data` or `Histogram.from_data_and_breakpoints` have the
    required score statistics. Scores mapping to empty bins are interpolated.
    The fit uses float64 arithmetic, so distinct integer scores closer than
    float64 precision share a node.

    With ``force_edges``, nodes at 0 and 1 are pinned to probabilities 0
    and 1. The positive rate must be reachable under these pins.

    .. rubric:: Bin lookup

    With ``method="khiops"``, finite scores outside the histogram range map to the
    nearest end bin. Scores mapping to empty bins are rejected.
    """
    # Check the inputs
    for name, value in (
        ("only_positive", only_positive),
        ("force_edges", force_edges),
    ):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"'{name}' must be a boolean.")
    _check_calibration_method(method)
    y_scores = _as_1d_array(_as_score_array(y_scores, "y_scores"), "y_scores")
    if not histogram.classes or not histogram.target_freqs:
        raise ValueError("'histogram' must have target statistics.")
    if (n_classes := len(histogram.classes)) != 2:
        raise ValueError(f"'histogram' must have only 2 classes (it has {n_classes})")
    is_linear = method == "khiops-linear"
    if is_linear and not len(histogram.score_means):
        raise ValueError(
            "'histogram' must have score statistics to linearize calibration; "
            'build it with a factory method or use method="khiops".'
        )

    # Map each score to its class probabilities
    curve = _fit_linear_curve(histogram, force_edges) if is_linear else None
    calibrated_probas = _map_binary_scores(y_scores, histogram, curve)
    if only_positive:
        return calibrated_probas[:, 1]
    return calibrated_probas


def build_reliability_diagram(
    y_scores,
    y,
    dirac_threshold=1.0e-06,
    log_plot_threshold=3.0,
    min_density_bar_width=2.5e-03,
    method="khiops-linear",
    force_edges=True,
):
    """Builds a reliability diagram with the score distribution below.

    Builds the reliability diagram from a Khiops supervised histogram and the
    score distribution from a Khiops unsupervised histogram. Detects Dirac
    point-mass score distributions from the unsupervised histogram and adapts the
    score plot accordingly.

    Parameters
    ----------
    y_scores : array-like of shape (n_samples,) or (n_samples, 1) or (n_samples, 2)
        Positive-class scores or probabilities in [0, 1]. For a two-column array,
        column 1 is used; a single-column array is flattened.
    y : array-like of shape (n_samples,) or (n_samples, 1)
        Target values containing two distinct class labels.
    dirac_threshold : float, default=1.0e-06
        Isolated nonempty bins in the unsupervised score histogram narrower than
        ``dirac_threshold`` are treated as Dirac point masses.
    log_plot_threshold : float, default=3.0
        *Density plot only*: Uses a logarithmic y-axis when the base-10 log
        difference between the maximum and minimum positive densities exceeds
        ``log_plot_threshold``.
    min_density_bar_width : float, default=2.5e-03
        *Density plot only*: Plots bins narrower than ``min_density_bar_width``
        with width ``min_density_bar_width``.
    method : {"khiops-linear", "khiops"}, default="khiops-linear"
        Use the piecewise-linear calibration curve, or the histogram bin
        probabilities (the previous staircase diagram). For all-Dirac
        distributions, plot the selected calibration at the Dirac locations.
    force_edges : bool, default=True
        *Linear method only*: Pins the calibration curve to probabilities 0 and 1 at
        scores 0 and 1. Otherwise the curve has flat tails outside its outer nodes.

    Returns
    -------
    tuple
        2-tuple containing:

        - A `matplotlib.figure.Figure`.
        - A `dict` of two `matplotlib.axes.Axes` keyed by
          ``"reliability_diagram"`` and ``"score_distribution"``.

    Raises
    ------
    ValueError
        If inputs violate the :ref:`input-requirements`, scores fall outside
        [0, 1], labels are not binary, sample counts differ, or plotting
        thresholds or ``method`` are invalid.
    TypeError
        A plotting threshold is not a real number or ``force_edges`` is not a boolean.
    RuntimeError
        If the linear calibration optimizer fails.

    Notes
    -----
    .. rubric:: Input requirements

    All score columns must contain values in [0, 1], including unused columns.
    Labels must contain two distinct classes and match the score sample count.
    Plotting thresholds must be finite, positive real numbers, not booleans. See
    :ref:`input-requirements` for common score and label rules.

    .. rubric:: Linear calibration

    The linear curve is fitted as in `calibrate_binary` with
    ``method="khiops-linear"`` and the given ``force_edges``. Without
    ``force_edges``, it has flat tails outside its outer nodes.

    .. rubric:: Figure lifecycle

    The figure remains open on success and is closed if construction fails after
    creating the base plot.
    """
    # Check the input parameters
    _check_calibration_method(method)
    if not isinstance(force_edges, (bool, np.bool_)):
        raise TypeError("'force_edges' must be a boolean.")
    for name, value in (
        ("dirac_threshold", dirac_threshold),
        ("log_plot_threshold", log_plot_threshold),
        ("min_density_bar_width", min_density_bar_width),
    ):
        _check_real_values(value, name)
        try:
            is_valid = (
                not isinstance(value, (bool, np.bool_))
                and math.isfinite(value)
                and value > 0.0
            )
        except TypeError as error:
            raise TypeError(f"'{name}' must be a real number.") from error
        except OverflowError:
            is_valid = False
        if not is_valid:
            raise ValueError(f"'{name}' must be finite and positive.")
    y_scores = _as_score_array(y_scores, "y_scores")
    if y_scores.ndim not in (1, 2) or (
        y_scores.ndim == 2 and y_scores.shape[1] not in (1, 2)
    ):
        raise ValueError(
            "'y_scores' must be 1-D or 2-D with one or two columns, "
            f"but its shape is {y_scores.shape}"
        )
    y = _as_1d_array(y, "y")
    _check_no_missing_values(y, "y")
    check_consistent_length(y_scores, y)
    _check_no_infinite_values(y_scores, "y_scores")
    if np.any(y_scores < 0) or np.any(y_scores > 1):
        raise ValueError("'y_scores' must be in the range [0, 1].")
    if len(np.unique(y)) != 2:
        raise ValueError(
            "Reliability diagrams require exactly two distinct target labels in 'y'."
        )
    # Normalize positive-class scores for all histogram computations
    if y_scores.ndim == 2:
        y_scores = y_scores[:, -1]

    # Create the base plot
    fig, axs = plt.subplot_mosaic(
        [["reliability_diagram"], ["score_distribution"]],
        figsize=(6, 6),
        height_ratios=(4, 1),
        sharex=True,
    )
    try:
        fig.subplots_adjust(hspace=0)
        fig.suptitle("Reliability Diagram")

        # Staircase plots use the finest histogram; linear plots use the
        # interpretable histogram for both Dirac detection and density bars.
        uhist_y_scores = Histogram.from_data(y_scores, use_finest=method == "khiops")
        dirac_indexes = compute_dirac_indexes(uhist_y_scores, dirac_threshold)

        # Compute the supervised score histogram
        hist_y_scores = Histogram.from_data(y_scores, y)
        curve = (
            _fit_linear_curve(hist_y_scores, force_edges)
            if method == "khiops-linear"
            else None
        )

        # Case where are only dirac masses
        n_nonzero_bins = sum(freq > 0 for freq in uhist_y_scores.freqs)
        if sum(dirac_indexes) == n_nonzero_bins:
            # Compute the dirac masses plot data
            dirac_masses = [
                freq / sum(uhist_y_scores.freqs)
                for freq, is_dirac in zip(
                    uhist_y_scores.freqs, dirac_indexes, strict=False
                )
                if is_dirac
            ]
            dirac_locations = [
                (left + right) / 2
                for (left, right), is_dirac in zip(
                    uhist_y_scores.bins, dirac_indexes, strict=False
                )
                if is_dirac
            ]
            if curve is None:
                indexes = hist_y_scores.vfind(dirac_locations)
                target_probas = [hist_y_scores.target_probas[i][1] for i in indexes]
            else:
                target_probas = np.interp(dirac_locations, *curve)
            axs["reliability_diagram"].scatter(
                dirac_locations, target_probas, color="tab:red", alpha=0.8
            )
            axs["reliability_diagram"].plot(
                (0, 1), (0, 1), color="tab:grey", linestyle="dotted"
            )
            for loc, mass in zip(dirac_locations, dirac_masses, strict=False):
                axs["score_distribution"].annotate(
                    "",
                    xy=(loc, mass),
                    xytext=(loc, 0.0),
                    label="dirac masses",
                    arrowprops={
                        "arrowstyle": "-|>",
                        "shrinkA": 0,
                        "shrinkB": 0,
                        "color": "tab:blue",
                    },
                )
            axs["score_distribution"].grid(color="gainsboro")
            axs["score_distribution"].set_xlabel("Score Positive Class")
            axs["score_distribution"].set_ylabel("Probability")
        # Case where there are only proper densities or a mix of both
        else:
            # Plot the reliability diagram
            if curve is None:
                x = []
                for intv in hist_y_scores.bins:
                    x.extend(intv)
                x[0] = 0
                x[-1] = 1
                y = []
                for probas in hist_y_scores.target_probas:
                    y.extend((probas[1], probas[1]))
            else:
                x = np.unique(np.concatenate(([0.0], curve[0], [1.0])))
                y = np.interp(x, *curve)
            axs["reliability_diagram"].plot(x, y)
            axs["reliability_diagram"].plot(x, x, linestyle="dotted", color="gray")
            axs["reliability_diagram"].fill_between(x, x, y, color="tab:red", alpha=0.2)
            axs["reliability_diagram"].set_ylabel("Positive Class Probability")
            axs["reliability_diagram"].grid(color="gainsboro")

            # Use interpretable bins for the staircase density plot.
            if method == "khiops":
                uhist_y_scores = Histogram.from_data(y_scores, use_finest=False)

            # Plot the density
            populated_bins = [
                (left, right, density)
                for (left, right), density, freq in zip(
                    uhist_y_scores.bins,
                    uhist_y_scores.densities,
                    uhist_y_scores.freqs,
                    strict=True,
                )
                if freq > 0
            ]
            density_bar_starts = [left for left, _, _ in populated_bins]
            density_bar_widths = [
                right - left
                if right - left >= min_density_bar_width
                else min_density_bar_width
                for left, right, _ in populated_bins
            ]
            density_bar_heights = [density for _, _, density in populated_bins]
            density_bar_log_range = 0
            if density_bar_heights:
                density_bar_log_range = math.log10(
                    max(density_bar_heights)
                ) - math.log10(min(density_bar_heights))
            axs["score_distribution"].bar(
                x=density_bar_starts,
                height=density_bar_heights,
                width=density_bar_widths,
                align="edge",
                label="Density",
            )
            axs["score_distribution"].grid(color="gainsboro")
            axs["score_distribution"].set_xlabel("Score Positive Class")
            axs["score_distribution"].set_ylabel("Density")
            if density_bar_log_range > log_plot_threshold:
                axs["score_distribution"].set_yscale("log")
                axs["score_distribution"].yaxis.set_major_locator(
                    LogLocator(base=10, subs=[1], numticks=5)
                )
    except Exception:
        plt.close(fig)
        raise

    return fig, axs


def compute_dirac_indexes(uhist, dirac_threshold):
    """Identifies Dirac point-mass bins in an unsupervised histogram.

    A bin is classified as a Dirac point mass if:

    - it contains observations,
    - all existing neighboring bins are empty, and
    - its width is less than ``dirac_threshold``.

    Raises
    ------
    ValueError
        If ``dirac_threshold`` is complex.
    """
    _check_real_values(dirac_threshold, "dirac_threshold")

    # Apply the same isolation rule to interior, edge, and single bins
    dirac_indexes = []
    for i, (freq, (left, right)) in enumerate(
        zip(uhist.freqs, uhist.bins, strict=True)
    ):
        dirac_indexes.append(
            bool(
                freq > 0
                and (i == 0 or uhist.freqs[i - 1] == 0)
                and (i == uhist.n_bins - 1 or uhist.freqs[i + 1] == 0)
                and right - left < dirac_threshold
            )
        )

    return dirac_indexes
