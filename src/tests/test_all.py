import dataclasses
import json
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import cache, partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from khiops.sklearn import KhiopsClassifier
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse import coo_matrix, csr_matrix, dok_matrix, lil_matrix
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from khalib import (
    Histogram,
    KhalibClassifier,
    build_reliability_diagram,
    calibrate_binary,
    calibration_error,
)
from khalib import main as khalib_main
from khalib.main import compute_dirac_indexes

plugin_ece = partial(
    calibration_error, calibrator="khiops", estimator="plugin", n_splits=1
)


def ce_v2(y_scores, y, n_splits=5, method="khiops-linear", **kwargs):
    return calibration_error(
        y_scores,
        y,
        n_splits=n_splits,
        calibrator=method,
        estimator="plugin",
        **kwargs,
    )


@pytest.fixture(
    name="score_api",
    params=["histogram", "manual", "calibrate", "ece", "diagram", "vfind"],
)
def fixture_score_api(request):
    """Returns a score API with valid non-score inputs."""
    histogram = Histogram([0.0, 1.0], [2], [(1, 1)], [0, 1])
    return {
        "histogram": partial(Histogram.from_data, y=[0, 1]),
        "manual": partial(
            Histogram.from_data_and_breakpoints, breakpoints=[0.0, 1.0], y=[0, 1]
        ),
        "calibrate": partial(calibrate_binary, histogram=histogram),
        "ece": partial(plugin_ece, y=[0, 1]),
        "diagram": partial(build_reliability_diagram, y=[0, 1]),
        "vfind": histogram.vfind,
    }[request.param]


@pytest.mark.parametrize(
    "scores",
    [
        [0.1 + 100j, 0.9 - 100j],
        np.array([0.1 + 100j, 0.9 - 100j]),
        np.array([0.1 + 100j, 0.9 - 100j], dtype=object),
        np.array([0.1 + 0j, 0.9 + 0j]),
        np.array([[0.1 + 100j], [0.9 - 100j]]),
    ],
)
def test_score_apis_reject_complex_values(scores, score_api):
    with pytest.raises(ValueError, match="must contain only real values"):
        score_api(scores)


@pytest.mark.parametrize(
    "scores",
    [[True, False], np.array([True, False]), np.array([0.1, True], dtype=object)],
)
def test_score_apis_reject_boolean_values(scores, score_api):
    with pytest.raises(ValueError, match="must not contain boolean values"):
        score_api(scores)


@pytest.mark.parametrize(
    "scores",
    [
        ["0.1", "0.9"],
        np.array(["0.1", "0.9"]),
        np.array([0.1, "0.9"], dtype=object),
    ],
)
def test_score_apis_reject_numeric_strings(scores, score_api):
    with pytest.raises(ValueError, match="must contain only numeric values"):
        score_api(scores)


def test_score_apis_reject_missing_values(score_api):
    scores = np.array([0.1, pd.NA], dtype=object)
    with pytest.raises(ValueError, match="must not contain NaN or missing values"):
        score_api(scores)


@pytest.mark.parametrize("dtype", [complex, np.complex64, np.complex128])
@pytest.mark.parametrize("imaginary", [0, 1])
@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "breakpoints",
        "freqs",
        "target_freqs",
        "classes",
        "score_means",
        "score_ranges",
        "score_lower_moments",
        "score_upper_moments",
    ],
)
def test_histogram_rejects_complex_fields(dtype, imaginary, as_object, field):
    kwargs = {
        "breakpoints": [0.0, 1.0],
        "freqs": [2],
        "target_freqs": [(1, 1)],
        "classes": [0, 1],
        "score_means": [0.5],
        "score_ranges": [(0.0, 1.0)],
        "score_lower_moments": [(1, 0.5, 0.25)],
        "score_upper_moments": [(1, 0.5, 0.25)],
    }
    values = np.array(kwargs[field], dtype=dtype)
    values.flat[0] += imaginary * 1j
    kwargs[field] = list(values.astype(object) if as_object else values)
    with pytest.raises(ValueError, match=rf"'{field}' must contain only real values"):
        Histogram(**kwargs)


@pytest.mark.parametrize("breakpoints", [[0j, 1], np.array([0j, 1], dtype=object)])
def test_manual_histogram_rejects_complex_breakpoints(breakpoints):
    with pytest.raises(ValueError, match="'breakpoints' must contain only real values"):
        Histogram.from_data_and_breakpoints([0.1, 0.9], breakpoints)


@pytest.mark.parametrize(
    "matrix_type", [coo_matrix, csr_matrix, dok_matrix, lil_matrix]
)
def test_sparse_scores_are_rejected(matrix_type, score_api):
    scores = matrix_type(np.array([[0.1], [0.9]]))
    with pytest.raises(ValueError, match="must not be a sparse matrix"):
        score_api(scores)


@pytest.mark.parametrize(
    "matrix_type", [coo_matrix, csr_matrix, dok_matrix, lil_matrix]
)
def test_sparse_multiclass_scores_are_rejected(matrix_type):
    scores = matrix_type([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
    with pytest.raises(ValueError, match="must not be a sparse matrix"):
        calibration_error(scores, [0, 1, 2])


@pytest.mark.parametrize(
    "matrix_type", [coo_matrix, csr_matrix, dok_matrix, lil_matrix]
)
def test_sparse_labels_are_rejected(matrix_type):
    labels = matrix_type([[0], [1]])
    with pytest.raises(ValueError, match="must not be a sparse matrix"):
        Histogram.from_data([0.1, 0.9], labels)


def test_sparse_histogram_fields_are_rejected():
    with pytest.raises(ValueError, match="must not be a sparse matrix"):
        Histogram(breakpoints=csr_matrix([[0.0, 1.0]]), freqs=[2])

    histogram = Histogram([0.0, 1.0], [2])
    with pytest.raises(ValueError, match="must not be a sparse matrix"):
        histogram.find(csr_matrix([[0.5]]))


@pytest.mark.parametrize(
    "function",
    [Histogram.from_data, calibration_error, build_reliability_diagram],
)
@pytest.mark.parametrize("labels", [[0j, 1], np.array([0, 1j], dtype=object)])
def test_score_apis_reject_complex_labels(function, labels):
    with pytest.raises(ValueError, match="'y' must contain only real values"):
        function([0.1, 0.9], labels)


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(partial(Histogram.from_data, [0.1, 0.9]), id="histogram-khiops"),
        pytest.param(
            partial(Histogram.from_data, [0.1, 0.9], method="eq-width"),
            id="histogram-eq-width",
        ),
        pytest.param(
            partial(Histogram.from_data_and_breakpoints, [0.1, 0.9], [0.0, 1.0]),
            id="histogram-manual",
        ),
        pytest.param(
            partial(calibration_error, [0.1, 0.9], calibrator="eq-width"),
            id="ece-eq-width",
        ),
        pytest.param(
            partial(calibration_error, [0.1, 0.9], calibrator="eq-freq"),
            id="ece-eq-freq",
        ),
        pytest.param(partial(build_reliability_diagram, [0.1, 0.9]), id="diagram"),
    ],
)
@pytest.mark.parametrize(
    "labels",
    [
        [0, np.nan],
        np.array(["class", np.nan], dtype=object),
        np.array(["class", pd.NA], dtype=object),
    ],
)
def test_histogram_and_score_apis_reject_missing_labels(function, labels):
    with pytest.raises(ValueError, match="'y' must not contain NaN or missing values"):
        function(labels)


@pytest.mark.parametrize("missing", [np.nan, pd.NA])
def test_histogram_rejects_missing_classes(missing):
    with pytest.raises(
        ValueError, match="'classes' must not contain NaN or missing values"
    ):
        Histogram(
            [0.0, 1.0],
            [2],
            target_freqs=[(1, 1)],
            classes=[0, missing],
        )


@pytest.mark.parametrize(
    ("function", "parameter"),
    [
        (Histogram.from_data, "max_bins"),
        (calibration_error, "max_bins"),
        (build_reliability_diagram, "dirac_threshold"),
        (build_reliability_diagram, "log_plot_threshold"),
        (build_reliability_diagram, "min_density_bar_width"),
    ],
)
@pytest.mark.parametrize("value", [1 + 0j, np.complex128(1 + 2j)])
def test_score_apis_reject_complex_options(function, parameter, value):
    with pytest.raises(
        ValueError, match=rf"'{parameter}' must contain only real values"
    ):
        function([0.1, 0.9], [0, 1], **{parameter: value})


@pytest.mark.parametrize(
    "value", [1.5, 1.0, np.inf, np.nan, True, np.bool_(False), "2"]
)
def test_histogram_rejects_noninteger_max_bins(value):
    with pytest.raises(ValueError, match="'max_bins' must be a nonnegative integer"):
        Histogram.from_data([0.1, 0.9], max_bins=value)


def test_histogram_rejects_negative_max_bins():
    with pytest.raises(ValueError, match="'max_bins' must be nonnegative"):
        Histogram.from_data([0.1, 0.9], max_bins=-1)


@pytest.mark.parametrize("value", [1.5, 1.0, np.inf, np.nan, True, "2", -1])
def test_calibration_error_rejects_invalid_max_bins(value):
    with pytest.raises(ValueError, match="'max_bins'.*nonnegative"):
        calibration_error([0.1, 0.9], [0, 1], max_bins=value)


def test_histogram_accepts_numpy_integer_max_bins():
    histogram = Histogram.from_data([0.1, 0.9], method="eq-width", max_bins=np.int64(2))
    assert histogram.n_bins <= 2


@pytest.mark.parametrize("use_finest", ["yes", 1, None])
def test_histogram_rejects_nonboolean_use_finest(use_finest):
    with pytest.raises(TypeError, match="'use_finest' must be a boolean"):
        Histogram.from_data([0.1, 0.9], method="eq-width", use_finest=use_finest)


def test_histogram_accepts_numpy_boolean_use_finest():
    histogram = Histogram.from_data(
        [0.1, 0.9], method="eq-width", use_finest=np.bool_(True)
    )
    assert histogram.n_bins > 0


def test_dirac_rejects_complex_threshold():
    histogram = Histogram([0.0, 1.0], [2])
    with pytest.raises(
        ValueError, match="'dirac_threshold' must contain only real values"
    ):
        compute_dirac_indexes(histogram, np.complex128(1e-6))


@pytest.fixture(name="data_root_dir")
def fixture_data_root_dir():
    return os.path.join(os.path.dirname(__file__), "data")


@pytest.fixture(name="adult_scores_df")
def fixture_adult_scores_df(data_root_dir):
    return pd.read_csv(f"{data_root_dir}/tables/adult_scores_sample.tsv", sep="\t")


@pytest.fixture(name="y_fixtures")
def fixture_y_fixtures(adult_scores_df):
    rng = np.random.default_rng(seed=1234567)
    return {
        "int": adult_scores_df.y,
        "str": np.where(adult_scores_df.y == 0, "zero", "one"),
        "intnl": np.where(adult_scores_df.y == 0, 10, 2),
        "bool": np.where(adult_scores_df.y == 0, False, True),
        "float": np.where(adult_scores_df.y == 0, 10.1, 2.1),
        "random": rng.integers(low=0, high=2, size=adult_scores_df.shape[0]),
    }


@pytest.fixture(name="y_scores_fixtures")
def fixture_y_scores_fixtures(adult_scores_df):
    y_scores = adult_scores_df.y_score
    return {
        "original": y_scores,
        "original-2d": np.transpose(np.vstack([1 - y_scores, y_scores])),
        "original-fake-2d": np.array(y_scores).reshape(y_scores.shape[0], 1),
        "constant": np.full(y_scores.shape[0], 0.5),
    }


@pytest.fixture(name="vehicles_scores_df")
def fixture_vehicles_scores_df(data_root_dir):
    return pd.read_csv(f"{data_root_dir}/tables/vehicles_scores.tsv", sep="\t")


@pytest.fixture(name="short_test_id")
def fixture_data_df(request):
    trans_table = str.maketrans("[", "_", "]")
    return request.node.nodeid.split("::")[-1].translate(trans_table)


@pytest.fixture(name="ref_histogram")
def fixture_ref_histogram(data_root_dir, short_test_id):
    with open(f"{data_root_dir}/histogram/ref/{short_test_id}.json") as ref_json_file:
        yield read_histogram_from_json_data(json.load(ref_json_file))


def read_histogram_from_json_data(json_data):
    return Histogram(
        breakpoints=json_data["breakpoints"],
        freqs=json_data["freqs"],
        target_freqs=[tuple(cur_freqs) for cur_freqs in json_data["target_freqs"]],
        classes=json_data["classes"],
    )


def assert_matches_reference(histogram, ref_histogram, x):
    """Checks reference bins and score statistics recomputed from the scores."""
    score_fields = dict.fromkeys(khalib_main._SCORE_STATS, [])
    assert dataclasses.replace(histogram, **score_fields) == ref_histogram

    # Recompute each bin's statistics, splitting the sides at the stored mean
    x = np.asarray(x, dtype=float).reshape(-1)
    bin_indexes = histogram.vfind(x)
    for i, freq in enumerate(histogram.freqs):
        mean = histogram.score_means[i]
        scores = x[bin_indexes == i]
        lower = mean - scores[scores <= mean]
        upper = scores[scores > mean] - mean
        expected = [0.0] * 9
        if freq:
            expected = [np.mean(scores), scores.min(), scores.max()]
            for deviations in (lower, upper):
                expected += [len(deviations), deviations.sum(), (deviations**2).sum()]
        actual = [
            mean,
            *histogram.score_ranges[i],
            *histogram.score_lower_moments[i],
            *histogram.score_upper_moments[i],
        ]
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12), f"bin {i}"


def is_target_inverted(y_fixture):
    return y_fixture in ["float", "intnl", "str"]


class TestSingleCoreRunner:
    def test_sample_warnings_are_filtered_only_during_initialization(self, monkeypatch):
        sample_warning = "Sample datasets location does not exist (/missing/samples)."
        runner = object()

        def initialize_runner():
            warnings.warn(sample_warning, UserWarning, stacklevel=2)
            warnings.warn("Unrelated runner warning", UserWarning, stacklevel=2)
            return runner

        monkeypatch.setattr(khalib_main, "khiops_single_core_runner", None)
        monkeypatch.setattr(khalib_main, "KhiopsLocalRunner", initialize_runner)
        monkeypatch.setattr(khalib_main.kh, "get_runner", initialize_runner)
        monkeypatch.setattr(khalib_main.kh, "set_runner", lambda runner: None)

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with khalib_main.single_core_khiops_runner():
                warnings.warn(sample_warning, UserWarning, stacklevel=2)
            warnings.warn(sample_warning, UserWarning, stacklevel=2)

        assert [str(warning.message) for warning in captured] == [
            "Unrelated runner warning",
            "Unrelated runner warning",
            sample_warning,
            sample_warning,
        ]

    @pytest.mark.parametrize(
        ("platform", "original_btl", "expected_btl"),
        [
            ("linux", None, "self,tcp"),
            ("linux", "self,vader", "self,tcp"),
            ("darwin", None, None),
            ("darwin", "self,vader", "self,vader"),
            ("win32", None, None),
            ("win32", "self,vader", "self,vader"),
        ],
    )
    @pytest.mark.parametrize(
        ("error", "expectation"),
        [
            pytest.param(None, nullcontext(), id="success"),
            pytest.param(
                RuntimeError("Execution failed"),
                pytest.raises(RuntimeError, match="Execution failed"),
                id="failure",
            ),
        ],
    )
    def test_context_restores_mpi_environment(
        self, monkeypatch, platform, original_btl, expected_btl, error, expectation
    ):
        monkeypatch.setattr(khalib_main.sys, "platform", platform)
        if original_btl is None:
            monkeypatch.delenv("OMPI_MCA_btl", raising=False)
        else:
            monkeypatch.setenv("OMPI_MCA_btl", original_btl)
        runner = object()
        monkeypatch.setattr(khalib_main, "khiops_single_core_runner", runner)
        monkeypatch.setattr(khalib_main.kh, "get_runner", lambda: runner)
        monkeypatch.setattr(khalib_main.kh, "set_runner", lambda runner: None)
        with expectation, khalib_main.single_core_khiops_runner():
            assert os.environ.get(khalib_main._OMPI_BTL_ENV) == expected_btl
            with khalib_main.single_core_khiops_runner():
                assert os.environ.get(khalib_main._OMPI_BTL_ENV) == expected_btl
            assert os.environ.get(khalib_main._OMPI_BTL_ENV) == expected_btl
            if error is not None:
                raise error
        assert os.environ.get(khalib_main._OMPI_BTL_ENV) == original_btl

    @pytest.mark.parametrize("original_btl", [None, "self,vader"])
    def test_context_initialization_failure_restores_mpi_environment(
        self, monkeypatch, original_btl
    ):
        monkeypatch.setattr(khalib_main.sys, "platform", "linux")
        if original_btl is None:
            monkeypatch.delenv("OMPI_MCA_btl", raising=False)
        else:
            monkeypatch.setenv("OMPI_MCA_btl", original_btl)
        monkeypatch.setattr(khalib_main, "khiops_single_core_runner", None)

        def failing_runner():
            assert os.environ[khalib_main._OMPI_BTL_ENV] == "self,tcp"
            raise RuntimeError("Runner initialization failed")

        monkeypatch.setattr(khalib_main, "KhiopsLocalRunner", failing_runner)
        with (
            pytest.raises(RuntimeError, match="Runner initialization failed"),
            khalib_main.single_core_khiops_runner(),
        ):
            pytest.fail("Runner initialization should fail before entering")
        assert os.environ.get(khalib_main._OMPI_BTL_ENV) == original_btl

    def test_context_serializes_runner_changes(self, monkeypatch):
        default_runner = object()
        single_core_runner = object()
        active_runner = [default_runner]
        first_entered = threading.Event()
        release_first = threading.Event()
        second_attempting = threading.Event()
        second_entered = threading.Event()

        monkeypatch.setattr(
            khalib_main, "khiops_single_core_runner", single_core_runner
        )
        monkeypatch.setattr(khalib_main.kh, "get_runner", lambda: active_runner[0])
        monkeypatch.setattr(
            khalib_main.kh,
            "set_runner",
            lambda runner: active_runner.__setitem__(0, runner),
        )

        def first_call():
            with khalib_main.single_core_khiops_runner():
                first_entered.set()
                assert release_first.wait(timeout=5)

        def second_call():
            second_attempting.set()
            with khalib_main.single_core_khiops_runner():
                second_entered.set()

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(first_call)
            assert first_entered.wait(timeout=5)
            second = executor.submit(second_call)
            assert second_attempting.wait(timeout=5)
            assert not second_entered.wait(timeout=0.1)
            release_first.set()
            first.result(timeout=5)
            second.result(timeout=5)

        assert second_entered.is_set()
        assert active_runner[0] is default_runner

    @pytest.mark.parametrize("core_limit", [None, "8"])
    def test_initialization_failure_restores_environment(self, monkeypatch, core_limit):
        # Preserve both an absent core limit and an explicitly configured one
        if core_limit is None:
            monkeypatch.delenv("KHIOPS_PROC_NUMBER", raising=False)
        else:
            monkeypatch.setenv("KHIOPS_PROC_NUMBER", core_limit)
        monkeypatch.setattr(khalib_main, "khiops_single_core_runner", None)
        error = RuntimeError("Runner initialization failed")

        def failing_runner():
            assert os.environ["KHIOPS_PROC_NUMBER"] == "1"
            raise error

        monkeypatch.setattr(khalib_main, "KhiopsLocalRunner", failing_runner)
        with pytest.raises(RuntimeError, match="Runner initialization failed") as exc:
            khalib_main.build_single_core_khiops_runner()
        assert exc.value is error
        assert os.environ.get("KHIOPS_PROC_NUMBER") == core_limit
        assert khalib_main.khiops_single_core_runner is None

    @pytest.mark.parametrize("core_limit", [None, "8"])
    def test_initialization_restores_environment(self, monkeypatch, core_limit):
        # Build a real runner while keeping the cached runner isolated
        if core_limit is None:
            monkeypatch.delenv("KHIOPS_PROC_NUMBER", raising=False)
        else:
            monkeypatch.setenv("KHIOPS_PROC_NUMBER", core_limit)
        monkeypatch.setattr(khalib_main, "khiops_single_core_runner", None)
        khalib_main.build_single_core_khiops_runner()
        assert khalib_main.khiops_single_core_runner is not None
        assert os.environ.get("KHIOPS_PROC_NUMBER") == core_limit


class TestHistogram:
    @pytest.mark.parametrize(
        ("score", "expected"),
        [
            pytest.param(1.2345678905, 1.234567891, id="positive-tie"),
            pytest.param(-1.2345678905, -1.234567891, id="negative-tie"),
            pytest.param(1.2345678904, 1.23456789, id="below-tie"),
            pytest.param(9.9999999995, 10.0, id="rounding-carry"),
            pytest.param(1e101, 1e100, id="positive-clipping"),
            pytest.param(-1e101, -1e100, id="negative-clipping"),
            pytest.param(1e-101, 0.0, id="positive-underflow"),
            pytest.param(-1e-101, 0.0, id="negative-underflow"),
            pytest.param(1e-100, 1e-100, id="smallest-magnitude"),
            pytest.param(12345678905, 12345678910.0, id="integer-tie"),
        ],
    )
    def test_khiops_score_normalization(self, score, expected):
        assert khalib_main._normalize_khiops_scores(score).item() == expected

    def test_khiops_lookup_matches_report_counts(self):
        scores = np.repeat([0.017788651574, 0.017788651584, 0.017788651594], 30)
        labels = np.repeat([0, 1, 1], 30)
        freqs = [30, 60]
        target_freqs = [(30, 0), (0, 60)]
        histogram = Histogram.from_data(scores, labels, max_bins=2)
        assert histogram.freqs == freqs
        assert histogram.target_freqs == target_freqs
        indexes = histogram.vfind(scores)
        np.testing.assert_array_equal(np.bincount(indexes), freqs)
        np.testing.assert_array_equal(
            histogram.vfind(scores.reshape(-1, 1)).reshape(-1), indexes
        )
        assert [histogram.find(value) for value in scores] == indexes.tolist()
        assert [
            tuple(np.bincount(labels[indexes == i], minlength=2))
            for i in range(histogram.n_bins)
        ] == target_freqs

    @pytest.mark.parametrize("method", ["manual", "eq-freq", "eq-width"])
    def test_non_khiops_lookup_keeps_raw_precision(self, method):
        scores = [0.12345678902, 0.12345678904]
        if method == "manual":
            histogram = Histogram.from_data_and_breakpoints(
                scores, [0.0, 0.12345678903, 1.0]
            )
        else:
            histogram = Histogram.from_data(scores, method=method, max_bins=2)
        np.testing.assert_array_equal(histogram.vfind(scores), [0, 1])
        assert [histogram.find(value) for value in scores] == [0, 1]

    @pytest.mark.parametrize(
        ("freqs", "densities"),
        [
            pytest.param([1, 1], [float(np.finfo(float).max), 0.5], id="nonempty"),
            pytest.param([0, 1], [0.0, 1.0], id="empty"),
        ],
    )
    def test_singleton_first_bin(self, freqs, densities):
        histogram = Histogram([0.0, 0.0, 1.0], freqs)
        assert histogram.densities == densities
        scores = [-0.1, 0.0, float(np.nextafter(0.0, np.inf)), 1.0]
        np.testing.assert_array_equal(histogram.vfind(scores), [0, 0, 1, 1])
        assert [histogram.find(value) for value in scores] == [0, 0, 1, 1]

    @pytest.mark.parametrize("breakpoints", [[1.0, 0.0], [0.0, 1.0, 1.0], [0, 0, 0]])
    def test_rejects_decreasing_or_later_duplicate_breakpoints(self, breakpoints):
        with pytest.raises(ValueError, match="`breakpoints` must be increasing"):
            Histogram(breakpoints, [1] * (len(breakpoints) - 1))

    @pytest.mark.parametrize("method", ["typo", "", None, []])
    def test_rejects_invalid_binning_method(self, method):
        with pytest.raises(ValueError, match="method must be in") as exc:
            Histogram.from_data([0.1, 0.9], method=method)
        assert str(exc.value) == (
            f"method must be in ['khiops', 'eq-freq', 'eq-width']. It is '{method}'"
        )

    @pytest.mark.parametrize("classes", [["cat", "cat"], [0, 0]])
    def test_rejects_duplicate_classes_with_target_statistics(self, classes):
        with pytest.raises(
            ValueError,
            match="`classes` must contain unique labels",
        ):
            Histogram(
                breakpoints=[0.0, 1.0],
                freqs=[2],
                target_freqs=[(1, 1)],
                classes=classes,
            )

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width"])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_from_data_rejects_empty_samples(self, method, supervised):
        with pytest.raises(ValueError, match="'x' must contain at least one sample"):
            Histogram.from_data([], y=[] if supervised else None, method=method)

    @pytest.mark.parametrize("supervised", [False, True])
    def test_manual_histogram_rejects_empty_samples(self, supervised):
        with pytest.raises(ValueError, match="'x' must contain at least one sample"):
            Histogram.from_data_and_breakpoints(
                [], [0.0, 1.0], y=[] if supervised else None
            )

    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(list, id="list"),
            pytest.param(np.array, id="array"),
            pytest.param(partial(np.array, dtype=object), id="object"),
            pytest.param(lambda scores: np.array(scores).reshape(-1, 1), id="column"),
        ],
    )
    @pytest.mark.parametrize("base", [2**60, 2**63])
    def test_large_integer_scores_retain_bin_assignments(self, convert, base):
        scores = convert([base, base + 2])
        histogram = Histogram.from_data_and_breakpoints(
            scores, [base - 1, base + 1, base + 3], [0, 1]
        )
        assert histogram.freqs == [1, 1]
        assert histogram.target_freqs == [(1, 0), (0, 1)]
        np.testing.assert_array_equal(histogram.vfind(scores).reshape(-1), [0, 1])
        np.testing.assert_array_equal(
            calibrate_binary(scores, histogram, method="khiops"),
            [[1.0, 0.0], [0.0, 1.0]],
        )

    def test_mixed_signed_unsigned_integer_lookup(self):
        base = 2**63
        scores = [np.int64(-1), np.uint64(base), np.uint64(base + 2)]
        histogram = Histogram.from_data_and_breakpoints(
            scores, [-2, 0, base + 1, base + 3], [0, 0, 1]
        )
        assert histogram.freqs == [1, 1, 1]
        np.testing.assert_array_equal(histogram.vfind(scores), [0, 1, 2])
        assert [histogram.find(value) for value in scores] == [0, 1, 2]

    def test_exact_large_integer_boundaries_and_clamping(self):
        base = 2**60
        histogram = Histogram([base, base + 2, base + 4], [1, 1])
        scores = [base - 1, base, base + 1, base + 2, base + 3, base + 4, base + 5]
        expected = [0, 0, 0, 0, 1, 1, 1]
        np.testing.assert_array_equal(histogram.vfind(scores), expected)
        assert [histogram.find(value) for value in scores] == expected

    @pytest.mark.parametrize("breakpoints", [[], [0.0]])
    def test_constructor_rejects_insufficient_breakpoints(self, breakpoints):
        with pytest.raises(ValueError, match="`breakpoints` must contain at least two"):
            Histogram(breakpoints=breakpoints, freqs=[])

    @pytest.mark.parametrize("breakpoints", [[], [0.0]])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_manual_histogram_rejects_insufficient_breakpoints(
        self, breakpoints, supervised
    ):
        with pytest.raises(ValueError, match="`breakpoints` must contain at least two"):
            Histogram.from_data_and_breakpoints(
                [0.1, 0.9], breakpoints, y=[0, 1] if supervised else None
            )

    @pytest.mark.parametrize("breakpoint_index", [0, 1, 2])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_constructor_rejects_nan_breakpoints(self, breakpoint_index, supervised):
        breakpoints = [0.0, 0.5, 1.0]
        breakpoints[breakpoint_index] = np.nan
        with pytest.raises(
            ValueError, match=rf"`breakpoints` contains NaN at index {breakpoint_index}"
        ):
            Histogram(
                breakpoints=breakpoints,
                freqs=[1, 1],
                target_freqs=[(1, 0), (0, 1)] if supervised else [],
                classes=[0, 1] if supervised else [],
            )

    @pytest.mark.parametrize("breakpoint_index", [0, 1, 2])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_manual_histogram_rejects_nan_breakpoints(
        self, breakpoint_index, supervised
    ):
        breakpoints = [0.0, 0.5, 1.0]
        breakpoints[breakpoint_index] = np.nan
        with pytest.raises(
            ValueError, match=rf"`breakpoints` contains NaN at index {breakpoint_index}"
        ):
            Histogram.from_data_and_breakpoints(
                [0.1, 0.9], breakpoints, y=[0, 1] if supervised else None
            )

    @pytest.mark.parametrize("value", [-np.inf, np.inf])
    @pytest.mark.parametrize("manual", [False, True])
    def test_rejects_infinite_breakpoints(self, value, manual):
        breakpoints = [0.0, value] if value > 0 else [value, 0.0]
        factory = Histogram.from_data_and_breakpoints if manual else Histogram
        args = ([0.1, 0.9], breakpoints) if manual else ()
        kwargs = {} if manual else {"breakpoints": breakpoints, "freqs": [2]}
        with pytest.raises(ValueError, match=r"`breakpoints` contains infinity"):
            factory(*args, **kwargs)

    @pytest.mark.parametrize("frequency", [np.inf, -np.inf, np.nan])
    @pytest.mark.parametrize("bin_index", [0, 1])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_rejects_nonfinite_bin_frequencies(self, frequency, bin_index, supervised):
        freqs = [2, 2]
        freqs[bin_index] = frequency
        with pytest.raises(
            ValueError, match=rf"`freqs` must be finite.*bin index {bin_index}"
        ):
            Histogram(
                breakpoints=[0.0, 0.5, 1.0],
                freqs=freqs,
                target_freqs=[(0, freq) for freq in freqs] if supervised else [],
                classes=[0, 1] if supervised else [],
            )

    @pytest.mark.parametrize("frequency", [np.inf, -np.inf, np.nan])
    @pytest.mark.parametrize("bin_index", [0, 1])
    @pytest.mark.parametrize("class_index", [0, 1])
    def test_rejects_nonfinite_target_frequencies(
        self, frequency, bin_index, class_index
    ):
        target_freqs = [(1, 1), (1, 1)]
        target_freqs[bin_index] = (frequency, 1) if class_index == 0 else (1, frequency)
        with pytest.raises(
            ValueError,
            match=(
                "`target_freqs` must be finite.*"
                rf"bin index {bin_index}, class index {class_index}"
            ),
        ):
            Histogram(
                breakpoints=[0.0, 0.5, 1.0],
                freqs=[2, 2],
                target_freqs=target_freqs,
                classes=[0, 1],
            )

    @pytest.mark.parametrize("bin_index", [0, 1])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_rejects_negative_bin_frequencies(self, bin_index, supervised):
        # Matching target sums must not allow a negative bin frequency
        freqs = [2, 2]
        freqs[bin_index] = -1
        target_freqs = [(0, freq) for freq in freqs] if supervised else []
        with pytest.raises(
            ValueError, match=rf"`freqs` must be nonnegative.*bin index {bin_index}"
        ):
            Histogram(
                breakpoints=[0.0, 0.5, 1.0],
                freqs=freqs,
                target_freqs=target_freqs,
                classes=[0, 1] if supervised else [],
            )

    @pytest.mark.parametrize("bin_index", [0, 1])
    @pytest.mark.parametrize("class_index", [0, 1])
    def test_rejects_negative_target_frequencies(self, bin_index, class_index):
        # Negative counts can still sum to a valid positive bin frequency
        target_freqs = [(1, 1), (1, 1)]
        target_freqs[bin_index] = (-1, 3) if class_index == 0 else (3, -1)
        with pytest.raises(
            ValueError,
            match=(
                "`target_freqs` must be nonnegative.*"
                rf"bin index {bin_index}, class index {class_index}"
            ),
        ):
            Histogram(
                breakpoints=[0.0, 0.5, 1.0],
                freqs=[2, 2],
                target_freqs=target_freqs,
                classes=[0, 1],
            )

    @pytest.mark.parametrize("n_bins", [1, 2])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_rejects_zero_total_frequency(self, n_bins, supervised):
        with pytest.raises(ValueError, match="`freqs` must have a positive total"):
            Histogram(
                breakpoints=list(range(n_bins + 1)),
                freqs=[0] * n_bins,
                target_freqs=[(0, 0)] * n_bins if supervised else [],
                classes=[0, 1] if supervised else [],
            )

    @pytest.mark.parametrize("supervised", [False, True])
    def test_rejects_overflowing_total_frequency(self, supervised):
        with pytest.raises(ValueError, match="`freqs` must have a finite total"):
            Histogram(
                breakpoints=[0.0, 0.5, 1.0],
                freqs=[1e308, 1e308],
                target_freqs=[(1e308, 0), (0, 1e308)] if supervised else [],
                classes=[0, 1] if supervised else [],
            )

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            pytest.param(
                {"score_upper_moments": []},
                r"all omitted; missing \['score_upper_moments'\]",
                id="partial",
            ),
            pytest.param(
                {"score_means": [0.2, 0.0]},
                "`score_means` must have one entry per bin: 2 != 3",
                id="length",
            ),
            pytest.param(
                {"score_ranges": [(0.1,), (0.0, 0.0), (1.1, 1.3)]},
                r"`score_ranges` at bin index 0 must be a \(min, max\) pair",
                id="range-shape",
            ),
            pytest.param(
                {"score_lower_moments": [(1, 0.1), (0, 0.0, 0.0), (1, 0.1, 0.01)]},
                "`score_lower_moments` at bin index 0 must be an .* triple",
                id="moment-shape",
            ),
            pytest.param(
                {"score_means": [np.nan, 0.0, 1.2]},
                "must be finite, but at bin index 0",
                id="nan-mean",
            ),
            pytest.param(
                {"score_ranges": [(0.1, 0.3), (0.0, 0.0), (1.1, np.inf)]},
                "must be finite, but at bin index 2",
                id="infinite-range",
            ),
            pytest.param(
                {"score_lower_moments": [(1, np.nan, 0.01), (0, 0, 0), (1, 0.1, 0.01)]},
                "deviation sums must not be NaN at bin index 0",
                id="nan-deviation",
            ),
            pytest.param(
                {"score_lower_moments": [(-1, 0.1, 0.01), (0, 0, 0), (1, 0.1, 0.01)]},
                "must be nonnegative, but at bin index 0",
                id="negative-count",
            ),
            pytest.param(
                {"score_upper_moments": [(1, -0.1, 0.01), (0, 0, 0), (1, 0.1, 0.01)]},
                "must be nonnegative, but at bin index 0",
                id="negative-deviation",
            ),
            pytest.param(
                {"score_upper_moments": [(2, 0.1, 0.01), (0, 0, 0), (1, 0.1, 0.01)]},
                "at bin index 0 sum different from the bin frequency: 3 != 2",
                id="count-mismatch",
            ),
            pytest.param(
                {"score_means": [0.2, 0.5, 1.2]},
                "must be zero at empty bin index 1",
                id="nonzero-empty-bin",
            ),
            pytest.param(
                {
                    "score_lower_moments": [(0, 0, 0), (0, 0, 0), (1, 0.1, 0.01)],
                    "score_upper_moments": [(2, 0.2, 0.02), (0, 0, 0), (1, 0.1, 0.01)],
                },
                "must have a positive count in nonempty bins, but at bin index 0",
                id="zero-lower-count",
            ),
            pytest.param(
                {"score_means": [0.4, 0.0, 1.2]},
                r"at bin index 0 must lie within its score range: 0.4 is not in",
                id="mean-outside-range",
            ),
            pytest.param(
                {"score_ranges": [(0.1, 0.3), (0.0, 0.0), (0.25, 1.3)]},
                "must be ordered across nonempty bins, but at bin index 2",
                id="unordered-ranges",
            ),
        ],
    )
    def test_rejects_invalid_score_statistics(self, changes, message):
        # Start from valid statistics with an empty middle bin
        kwargs = {
            "breakpoints": [0.0, 0.5, 1.0, 1.5],
            "freqs": [2, 0, 2],
            "score_means": [0.2, 0.0, 1.2],
            "score_ranges": [(0.1, 0.3), (0.0, 0.0), (1.1, 1.3)],
            "score_lower_moments": [(1, 0.1, 0.01), (0, 0, 0), (1, 0.1, 0.01)],
            "score_upper_moments": [(1, 0.1, 0.01), (0, 0, 0), (1, 0.1, 0.01)],
        }
        Histogram(**kwargs)
        with pytest.raises(ValueError, match=message):
            Histogram(**(kwargs | changes))

    def test_infinite_score_deviations_reject_linearization(self):
        # Deviation sums beyond the float range remain valid statistics
        scores = [-np.finfo(float).max, np.finfo(float).max]
        histogram = Histogram.from_data_and_breakpoints(scores, scores, [0, 1])
        assert histogram.score_lower_moments == [(1, np.finfo(float).max, np.inf)]
        with pytest.raises(ValueError, match="exceed the floating-point range"):
            calibrate_binary([0.0], histogram)

    def test_large_finite_total_frequency(self):
        histogram = Histogram(
            breakpoints=[0.0, 0.5, 1.0],
            freqs=[5e307, 5e307],
            target_freqs=[(5e307, 0), (0, 5e307)],
            classes=[0, 1],
        )
        assert histogram.densities == [1.0, 1.0]
        assert histogram.target_probas == [(1.0, 0.0), (0.0, 1.0)]

    def test_arbitrary_precision_integer_frequencies(self):
        frequency = 10**400
        histogram = Histogram(
            breakpoints=[0.0, 0.5, 1.0],
            freqs=[frequency, frequency],
            target_freqs=[(frequency // 2, frequency // 2)] * 2,
            classes=[0, 1],
        )
        assert histogram.densities == [1.0, 1.0]
        assert histogram.target_probas == [(0.5, 0.5), (0.5, 0.5)]

    @pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64, np.uint64])
    @pytest.mark.parametrize("manual", [False, True])
    def test_numpy_integer_breakpoint_widths(self, dtype, manual):
        limits = np.iinfo(dtype)
        breakpoints = [dtype(limits.min), dtype(limits.max)]
        if manual:
            histogram = Histogram.from_data_and_breakpoints([0], breakpoints)
        else:
            histogram = Histogram(breakpoints=breakpoints, freqs=[1])
        expected_width = int(limits.max) - int(limits.min)
        assert histogram.bins[0][1] - histogram.bins[0][0] == expected_width
        assert histogram.densities[0] == pytest.approx(
            1 / expected_width, rel=1e-12, abs=0
        )

    def test_adjacent_large_integer_breakpoints_remain_distinct(self):
        right = np.iinfo(np.int64).max
        histogram = Histogram(
            breakpoints=[np.int64(right - 1), np.int64(right)], freqs=[1]
        )
        assert histogram.bins == [(right - 1, right)]
        assert histogram.densities == [1.0]

    def test_arbitrary_precision_integer_breakpoints(self):
        base = 2**1024
        histogram = Histogram([base, base + 1], [1])
        assert histogram.bins == [(base, base + 1)]
        assert histogram.densities == [1.0]
        with pytest.raises(ValueError, match="'value' must contain values within"):
            histogram.find(base)
        with pytest.raises(ValueError, match="'x' must contain values within"):
            Histogram.from_data_and_breakpoints(
                [base, base + 1], [base, base + 1], [0, 1]
            )

    @pytest.mark.parametrize("scores", [[10**400, 10**400 + 1], [10**400, 0.5]])
    @pytest.mark.parametrize(
        "api", ["histogram", "manual", "vfind", "ece", "calibrate", "diagram"]
    )
    def test_rejects_scores_outside_finite_float_range(self, scores, api):
        histogram = Histogram([0.0, 1.0], [2], target_freqs=[(1, 1)], classes=[0, 1])
        function = {
            "histogram": partial(Histogram.from_data, method="eq-width"),
            "manual": partial(
                Histogram.from_data_and_breakpoints, breakpoints=[0.0, 1.0]
            ),
            "vfind": histogram.vfind,
            "ece": partial(plugin_ece, y=[0, 1]),
            "calibrate": partial(calibrate_binary, histogram=histogram),
            "diagram": partial(build_reliability_diagram, y=[0, 1]),
        }[api]
        with pytest.raises(ValueError, match="within the finite floating-point range"):
            function(scores)

    def test_density_for_arbitrary_precision_integer_width(self):
        endpoint = 2**1024
        histogram = Histogram([-endpoint, endpoint], [1])
        assert histogram.densities == [1 / (2 * endpoint)]

    @pytest.mark.parametrize(
        ("dtype", "frequency", "n_bins"),
        [(np.int64, 2**62, 2), (np.int64, 2**62, 5), (np.uint64, 2**63, 3)],
    )
    def test_numpy_integer_frequency_totals(self, dtype, frequency, n_bins):
        histogram = Histogram(
            breakpoints=list(range(n_bins + 1)),
            freqs=[dtype(frequency)] * n_bins,
        )
        assert histogram.densities == pytest.approx([1 / n_bins] * n_bins)

    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_numpy_integer_target_frequency_totals(self, dtype):
        frequency = 2**62
        histogram = Histogram(
            breakpoints=[0.0, 1.0],
            freqs=[2 * frequency],
            target_freqs=[(dtype(frequency), dtype(frequency))],
            classes=[0, 1],
        )
        assert histogram.densities == [1.0]
        assert histogram.target_probas == [(0.5, 0.5)]

    def test_rejects_wrapped_target_frequency_sum(self):
        with pytest.raises(ValueError, match="sums different from the bin frequency"):
            Histogram(
                breakpoints=[0.0, 1.0],
                freqs=[2**62],
                target_freqs=[(np.int64(2**62),) * 5],
                classes=list(range(5)),
            )

    def test_nonnegative_frequencies_allow_empty_bins(self):
        histogram = Histogram(
            breakpoints=[0.0, 0.5, 1.0],
            freqs=[0, 2],
            target_freqs=[(0, 0), (0, 2)],
            classes=[0, 1],
        )
        assert histogram.densities == [0.0, 2.0]
        assert histogram.target_probas == [(0, 0), (0.0, 1.0)]

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width", "manual"])
    @pytest.mark.parametrize("supervised", [False, True])
    @pytest.mark.parametrize("scores", [[0.1, np.nan], [[0.1], [np.nan]]])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_rejects_nan_scores(self, method, supervised, scores, dtype):
        scores = np.array(scores, dtype=dtype)
        y = [0, 1] if supervised else None
        if method == "manual":
            factory = Histogram.from_data_and_breakpoints
            kwargs = {"breakpoints": [0.0, 0.5, 1.0]}
        else:
            factory = Histogram.from_data
            kwargs = {"method": method}
        with pytest.raises(ValueError, match="'x' must not contain NaN"):
            factory(scores, y=y, **kwargs)

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width"])
    @pytest.mark.parametrize("supervised", [False, True])
    @pytest.mark.parametrize("value", [-np.inf, np.inf])
    def test_from_data_rejects_infinite_scores(self, method, supervised, value):
        x = [0.1, value]
        y = [0, 1] if supervised else None
        with pytest.raises(ValueError, match="'x' must not contain infinite values"):
            Histogram.from_data(x, y=y, method=method)

    @pytest.mark.parametrize("dtype", [float, object])
    @pytest.mark.parametrize("value", [-np.inf, np.inf])
    def test_manual_histogram_rejects_infinite_scores(self, dtype, value):
        x = np.array([0.1, value], dtype=dtype)
        with pytest.raises(ValueError, match="'x' must not contain infinite values"):
            Histogram.from_data_and_breakpoints(x, [0.0, 0.5, 1.0], [0, 1])

    @pytest.mark.parametrize(
        ("interpretable_histogram_number", "expected_index"),
        [(1, 0), (None, -1)],
        ids=["interpretable", "missing-interpretable"],
    )
    def test_interpretable_histogram_number_selects_histogram(
        self, monkeypatch, interpretable_histogram_number, expected_index
    ):
        # Neither candidate has an information rate of 100.
        read_report = khalib_main.kh.read_analysis_results_file
        candidates = []

        def capture_report(path):
            report = read_report(path)
            histograms = report.preparation_report.variables_statistics[
                0
            ].modl_histograms
            assert histograms.information_rates == [0, 0]
            if interpretable_histogram_number is None:
                del histograms.interpretable_histogram_number
            else:
                histograms.interpretable_histogram_number = (
                    interpretable_histogram_number
                )
            candidates.extend(histograms.histograms)
            return report

        monkeypatch.setattr(
            khalib_main.kh, "read_analysis_results_file", capture_report
        )
        histogram = Histogram.from_data(
            np.repeat([0.1, 0.9], 50), method="khiops", max_bins=10
        )
        assert histogram.breakpoints == candidates[expected_index].bounds
        assert histogram.freqs == candidates[expected_index].frequencies

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width", "manual"])
    @pytest.mark.parametrize(
        ("x", "y"),
        [([0.1], [0, 1]), ([0.1, 0.9], [0]), ([0.1, 0.5, 0.9], [0, 1])],
    )
    def test_rejects_mismatched_sample_counts(self, method, x, y):
        if method == "manual":
            factory = Histogram.from_data_and_breakpoints
            kwargs = {"breakpoints": [0.0, 1.0]}
        else:
            factory = Histogram.from_data
            kwargs = {"method": method}
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            factory(x, y=y, **kwargs)

    @pytest.mark.parametrize("constant_scores", [False, True])
    def test_numeric_multiclass_target_order(self, constant_scores):
        # Use labels whose numeric and alphanumeric orders differ
        y = np.repeat([2, 3, 10], [30, 50, 80])
        x = (
            np.full(len(y), 0.5)
            if constant_scores
            else np.repeat([0.1, 0.5, 0.9], [30, 50, 80])
        )
        histogram = Histogram.from_data(x, y)

        # Compare report statistics with counts computed in numeric class order
        expected = Histogram.from_data_and_breakpoints(x, histogram.breakpoints, y)
        assert histogram.classes == [2, 3, 10]
        assert histogram == expected

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width", "manual"])
    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(lambda x, y: (x.tolist(), y.tolist()), id="list"),
            pytest.param(lambda x, y: (x, y), id="array"),
            pytest.param(lambda x, y: (pd.Series(x), pd.Series(y)), id="series"),
            pytest.param(
                lambda x, y: (x.reshape(-1, 1), y.reshape(-1, 1)), id="column"
            ),
            pytest.param(lambda x, y: (x.astype(object), y), id="object"),
            pytest.param(
                lambda x, y: (x.astype(object).reshape(-1, 1), y),
                id="object-column",
            ),
        ],
    )
    @pytest.mark.parametrize("use_y", [False, True])
    def test_array_like_inputs(self, method, convert, use_y):
        # Compare supported representations with a one-dimensional array
        x = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        y = np.array(["a", "a", "b", "a", "b", "b"])
        if method == "manual":
            factory = Histogram.from_data_and_breakpoints
            kwargs = {"breakpoints": [0.0, 0.3, 0.7, 1.0]}
        else:
            factory = Histogram.from_data
            kwargs = {"method": method}
        expected = factory(x, y=y if use_y else None, **kwargs)
        x, y = convert(x, y)

        # Check frequencies, target statistics and class labels remain unchanged
        assert factory(x, y=y if use_y else None, **kwargs) == expected

    @pytest.mark.parametrize(
        "factory",
        [
            pytest.param(Histogram.from_data, id="automatic"),
            pytest.param(
                partial(
                    Histogram.from_data_and_breakpoints,
                    breakpoints=[0.0, 0.5, 1.0],
                ),
                id="manual",
            ),
        ],
    )
    @pytest.mark.parametrize("argument", ["x", "y"])
    @pytest.mark.parametrize(
        "invalid",
        [np.array(0.5), np.empty((2, 0)), np.ones((2, 2)), np.ones((2, 1, 1))],
    )
    def test_invalid_input_shapes(self, factory, argument, invalid):
        inputs = {"x": np.array([0.2, 0.8]), "y": np.array([0, 1])}
        inputs[argument] = invalid
        with pytest.raises(ValueError, match=f"{argument} must be 1-D"):
            factory(**inputs)

    @pytest.mark.parametrize(
        ("x", "max_bins", "edges", "counts"),
        [
            pytest.param([0, 1, 2, 3, 4], 2, [0, 2.5, 4], [3, 2], id="midpoint"),
            pytest.param([0, 0, 0, 1], 4, [0, 0.5, 1], [3, 1], id="duplicate-splits"),
            pytest.param(
                [0, 1, 1, 1, 10, 20],
                3,
                [0, 0.5, 5.5, 20],
                [1, 3, 2],
                id="ties-at-split",
            ),
            pytest.param([0, 2], 0, [0, 1, 2], [1, 1], id="default-bin-limit"),
            pytest.param([0, 2], 20, [0, 1, 2], [1, 1], id="more-bins-than-samples"),
            pytest.param([0, 1, 2], 1, [0, 2], [3], id="single-bin"),
            pytest.param(
                list(range(8)),
                7,
                [0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7],
                [2, 1, 1, 1, 1, 1, 1],
                id="exact-quantile-ranks",
            ),
            pytest.param(
                [1.0, np.nextafter(1.0, np.inf)],
                2,
                [1.0, np.nextafter(1.0, np.inf)],
                [2],
                id="no-representable-midpoint",
            ),
            pytest.param(
                [2**53, 2**53 + 2, 2**53 + 4],
                2,
                [2**53, 2**53 + 3, 2**53 + 4],
                [2, 1],
                id="exact-integer-midpoint",
            ),
        ],
    )
    def test_equal_frequency_quantiles(self, x, max_bins, edges, counts):
        histogram = Histogram.from_data(x, method="eq-freq", max_bins=max_bins)
        assert histogram.breakpoints == edges
        assert histogram.freqs == counts

    @pytest.mark.parametrize(
        ("x", "midpoint"),
        [
            pytest.param(
                [-(2**100), 2**100 - 1], -0.5, id="negative-midpoint-cancellation"
            ),
            pytest.param(
                [-(2**100) + 1, 2**100], 0.5, id="positive-midpoint-cancellation"
            ),
            pytest.param([0.025, 0.2], 0.1125, id="rounded-float-midpoint"),
            pytest.param(
                [-5.0e-324, 1.5e-323], 5.0e-324, id="subnormal-float-midpoint"
            ),
            pytest.param([1.0e308, 1.6e308], 1.3e308, id="overflowing-float-midpoint"),
        ],
    )
    def test_equal_frequency_midpoints(self, x, midpoint):
        histogram = Histogram.from_data(x, method="eq-freq", max_bins=2)
        assert histogram.breakpoints == [x[0], midpoint, x[1]]
        assert histogram.freqs == [1, 1]

    @pytest.mark.parametrize(
        ("score_counts", "edges", "counts", "target_freqs"),
        [
            pytest.param(
                [49, 50, 1],
                [0, 0.25, 1],
                [49, 51],
                [(49, 0), (0, 51)],
                id="near-balanced",
            ),
            pytest.param(
                [40, 50, 10],
                [0, 0.25, 1],
                [40, 60],
                [(40, 0), (0, 60)],
                id="closer-left",
            ),
            pytest.param(
                [10, 50, 40],
                [0, 0.75, 1],
                [60, 40],
                [(10, 50), (0, 40)],
                id="closer-right",
            ),
            pytest.param(
                [1, 0, 99],
                [0, 0.5, 1],
                [1, 99],
                [(1, 0), (0, 99)],
                id="dominant-maximum",
            ),
            pytest.param(
                [99, 0, 1],
                [0, 0.5, 1],
                [99, 1],
                [(99, 0), (0, 1)],
                id="dominant-minimum",
            ),
        ],
    )
    def test_equal_frequency_balances_tied_scores(
        self, score_counts, edges, counts, target_freqs
    ):
        x = np.repeat([0.0, 0.5, 1.0], score_counts)
        y = np.repeat([0, 1, 1], score_counts)
        histogram = Histogram.from_data(x, y, method="eq-freq", max_bins=2)
        assert histogram.breakpoints == edges
        assert histogram.freqs == counts
        assert histogram.target_freqs == target_freqs

    def test_supervised_equal_frequency_does_not_run_khiops(self, monkeypatch):
        def unexpected_execution(*args, **kwargs):
            pytest.fail("Equal-frequency binning must not invoke Khiops")

        monkeypatch.setattr(khalib_main.kh, "train_predictor", unexpected_execution)
        histogram = Histogram.from_data(
            [0, 1, 2, 3, 4], [10, 2, 3, 10, 2], method="eq-freq", max_bins=2
        )
        assert histogram.breakpoints == [0, 2.5, 4]
        assert histogram.freqs == [3, 2]
        assert histogram.classes == [2, 3, 10]
        assert histogram.target_freqs == [(1, 1, 1), (1, 0, 1)]

    @pytest.mark.parametrize(
        ("x", "max_bins", "edges", "counts"),
        [
            pytest.param([0, 1, 2, 3, 4], 2, [0, 2, 4], [3, 2], id="right-closed"),
            pytest.param(
                [0, 0, 0, 1],
                4,
                [0, 0.25, 0.5, 0.75, 1],
                [3, 0, 0, 1],
                id="empty-bins",
            ),
            pytest.param(
                [0, 10],
                0,
                list(range(11)),
                [1] + [0] * 8 + [1],
                id="default-bin-limit",
            ),
            pytest.param(
                [0, 2],
                4,
                [0, 0.5, 1, 1.5, 2],
                [1, 0, 0, 1],
                id="more-bins-than-samples",
            ),
            pytest.param([0, 1, 2], 1, [0, 2], [3], id="single-bin"),
            pytest.param(
                [1.0, np.nextafter(1.0, np.inf)],
                10,
                [1.0, np.nextafter(1.0, np.inf)],
                [2],
                id="duplicate-float-edges",
            ),
            pytest.param(
                [2**60, 2**60 + 1, 2**60 + 2],
                2,
                [2**60, 2**60 + 1, 2**60 + 2],
                [2, 1],
                id="exact-integer-edges",
            ),
            pytest.param(
                [-(2**100), 2**100 - 1],
                2,
                [-(2**100), -0.5, 2**100 - 1],
                [1, 1],
                id="integer-cancellation",
            ),
        ],
    )
    def test_equal_width_bins(self, x, max_bins, edges, counts):
        histogram = Histogram.from_data(x, method="eq-width", max_bins=max_bins)
        assert histogram.breakpoints == edges
        assert histogram.freqs == counts
        np.testing.assert_array_equal(
            np.bincount(histogram.vfind(x), minlength=histogram.n_bins), counts
        )
        assert [histogram.find(value) for value in x] == histogram.vfind(x).tolist()

    @pytest.mark.parametrize("supervised", [False, True])
    def test_equal_width_does_not_run_khiops(self, monkeypatch, supervised):
        def unexpected_execution(*args, **kwargs):
            pytest.fail("Equal-width binning must not invoke Khiops")

        monkeypatch.setattr(khalib_main.kh, "DictionaryDomain", unexpected_execution)
        monkeypatch.setattr(
            khalib_main, "single_core_khiops_runner", unexpected_execution
        )
        x = np.array([[0], [1], [2], [4]])
        y = np.array([[10], [2], [3], [10]]) if supervised else None
        histogram = Histogram.from_data(x, y, method="eq-width", max_bins=4)
        assert histogram.breakpoints == [0, 1, 2, 3, 4]
        assert histogram.freqs == [2, 1, 0, 1]
        if supervised:
            assert histogram.classes == [2, 3, 10]
            assert histogram.target_freqs == [
                (1, 0, 1),
                (0, 1, 0),
                (0, 0, 0),
                (0, 0, 1),
            ]
            assert histogram.target_probas[2] == (0.0, 0.0, 0.0)
        else:
            assert histogram.classes == []
            assert histogram.target_freqs == []

    @pytest.mark.parametrize(
        "x",
        [
            pytest.param([np.finfo(float).max] * 2, id="constant-float-limit"),
            pytest.param([-np.finfo(float).max, np.finfo(float).max], id="float-span"),
            pytest.param([2**53 + i for i in range(1, 32)], id="large-integers"),
        ],
    )
    @pytest.mark.parametrize("method", ["eq-freq", "eq-width"])
    def test_fixed_bin_extreme_scores_preserve_statistics(self, x, method):
        y = np.arange(len(x)) % 2
        histogram = Histogram.from_data(x, y, method=method, max_bins=2)
        assert histogram.n_bins <= 2
        assert np.isfinite(histogram.breakpoints).all()
        assert histogram.breakpoints[0] <= min(x)
        assert histogram.breakpoints[-1] >= max(x)
        assert histogram == Histogram.from_data_and_breakpoints(
            x, histogram.breakpoints, y
        )

    all_cases = [
        ("eq-freq", "bool", True),
        ("eq-freq", "float", True),
        ("eq-freq", "int", False),
        ("eq-freq", "int", True),
        ("eq-freq", "intnl", True),
        ("eq-width", "bool", True),
        ("eq-width", "float", True),
        ("eq-width", "int", False),
        ("eq-width", "int", True),
        ("eq-width", "intnl", True),
        ("khiops", "bool", True),
        ("khiops", "float", True),
        ("khiops", "int", False),
        ("khiops", "int", True),
        ("khiops", "intnl", True),
    ]

    @pytest.mark.parametrize(("method", "y_fixture", "use_y"), all_cases)
    def test_happy_path(
        self, y_fixtures, y_scores_fixtures, ref_histogram, method, y_fixture, use_y
    ):
        for y_scores_fixture in ["original", "original-fake-2d"]:
            # Prepare the input data for the histogram
            y = y_fixtures[y_fixture] if use_y else None
            y_scores = y_scores_fixtures[y_scores_fixture]

            # Compute the histogram with the test settings, check it against the
            # reference
            histogram = Histogram.from_data(y_scores, y=y, method=method)
            assert_matches_reference(histogram, ref_histogram, y_scores)

    @pytest.mark.parametrize(("method", "y_fixture", "use_y"), all_cases)
    def test_single_value_score(
        self, y_fixtures, y_scores_fixtures, ref_histogram, method, y_fixture, use_y
    ):
        # Prepare the input data for the histogram
        y = y_fixtures[y_fixture] if use_y else None
        y_scores = y_scores_fixtures["constant"]

        # Compute the histogram with the test settings, check it against the reference
        histogram = Histogram.from_data(y_scores, y=y, method=method)
        assert_matches_reference(histogram, ref_histogram, y_scores)

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width"])
    @pytest.mark.parametrize("value", [-1.0e8, 1.0e8])
    @pytest.mark.parametrize("supervised", [False, True])
    def test_large_constant_scores(self, method, value, supervised):
        # Large constants need a representable interval with unchanged statistics
        x = np.full(4, value)
        y = np.array([0, 0, 0, 1]) if supervised else None
        histogram = Histogram.from_data(x, y, method=method)
        lower, upper = histogram.breakpoints
        assert np.isfinite([lower, upper]).all()
        assert lower < upper
        assert lower <= value <= upper
        assert histogram.freqs == [4]
        np.testing.assert_array_equal(histogram.vfind(x), [0, 0, 0, 0])
        if supervised:
            assert histogram.classes == [0, 1]
            assert histogram.target_freqs == [(3, 1)]
            np.testing.assert_allclose(histogram.target_probas, [[0.75, 0.25]])

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width"])
    def test_constant_zero_density_is_capped(self, method):
        histogram = Histogram.from_data([0.0, 0.0], [0, 1], method=method)
        assert histogram.densities == [float(np.finfo(float).max)]
        assert histogram.breakpoints == [0.0, float(np.nextafter(0.0, np.inf))]
        assert histogram.freqs == [2]
        assert histogram.target_probas == [(0.5, 0.5)]

    def test_only_overflowing_densities_are_capped(self):
        # Keep empty and ordinary bins unchanged beside an overflowing density
        tiny = float(np.nextafter(0.0, np.inf))
        histogram = Histogram(breakpoints=[0.0, tiny, 2 * tiny, 1.0], freqs=[1, 0, 1])
        assert histogram.densities == [float(np.finfo(float).max), 0.0, 0.5]

    @pytest.mark.parametrize(
        ("left", "right"),
        [(-1e308, 1e308), (-1e308, 1.7e308), (-1.7e308, 1e308)],
    )
    @pytest.mark.parametrize("dtype", [float, np.float64])
    def test_overflowing_bin_width_preserves_density(self, left, right, dtype):
        histogram = Histogram([dtype(left), dtype(right)], [1])
        expected = 0.5 / (right / 2 - left / 2)
        assert histogram.densities[0] > 0
        assert histogram.densities[0] == pytest.approx(expected, rel=1e-12, abs=0)

    def test_overflowing_width_with_empty_and_ordinary_bins(self):
        histogram = Histogram([-1e308, 1e308, 1.1e308, 1.2e308], [1, 0, 1])
        assert histogram.densities == pytest.approx(
            [0.25 / 1e308, 0.0, 0.5 / (1.2e308 - 1.1e308)],
            rel=1e-12,
            abs=0,
        )

    def test_constant_report_at_float_limit(self, monkeypatch):
        # Exercise the float limit independently of Khiops' narrower numeric range
        read_report = khalib_main.kh.read_analysis_results_file
        value = float(np.finfo(float).max)

        def read_report_at_float_limit(path):
            report = read_report(path)
            stats = report.preparation_report.variables_statistics[0]
            stats.min = stats.max = value
            return report

        monkeypatch.setattr(
            khalib_main.kh, "read_analysis_results_file", read_report_at_float_limit
        )
        histogram = Histogram.from_data([0.5, 0.5], method="khiops")
        lower, upper = histogram.breakpoints
        assert np.isfinite([lower, upper]).all()
        assert lower < upper == value
        assert histogram.freqs == [2]

    @pytest.mark.parametrize("method", ["eq-freq", "eq-width", "khiops"])
    def test_no_info_target(self, y_fixtures, y_scores_fixtures, ref_histogram, method):
        # Prepare the input data for the histogram
        y = y_fixtures["random"]
        y_scores = y_scores_fixtures["original"]

        # Compute the histogram with the test settings, check it against the reference
        histogram = Histogram.from_data(y_scores, y=y, method=method)
        assert_matches_reference(histogram, ref_histogram, y_scores)

    @pytest.mark.parametrize(
        "value", [float("nan"), np.float32("nan"), np.float64("nan"), pd.NA, None]
    )
    def test_find_rejects_missing_values(self, value):
        histogram = Histogram([0.0, 0.5, 1.0], [1, 1])
        with pytest.raises(
            ValueError, match="'value' must not contain NaN or missing values"
        ):
            histogram.find(value)

    def test_find_rejects_boolean_values(self):
        histogram = Histogram([0.0, 0.5, 1.0], [1, 1])
        with pytest.raises(ValueError, match="'value' must not contain boolean values"):
            histogram.find(True)

    @pytest.mark.parametrize("value", [[0.1], [0.1, 0.9], np.array([[0.1]])])
    def test_find_rejects_nonscalar_values(self, value):
        histogram = Histogram([0.0, 0.5, 1.0], [1, 1])
        with pytest.raises(ValueError, match="'value' must be a scalar"):
            histogram.find(value)

    @pytest.mark.parametrize("dtype", [complex, np.complex64, np.complex128])
    @pytest.mark.parametrize("value", [0.1 + 100j, 0.9 - 100j, 0.5 + 0j])
    def test_find_rejects_complex(self, dtype, value):
        histogram = Histogram([0.0, 0.5, 1.0], [1, 1])
        with pytest.raises(ValueError, match="'value' must contain only real values"):
            histogram.find(dtype(value))

    @pytest.mark.parametrize("value", [-np.inf, np.inf])
    def test_find_rejects_infinities(self, value):
        histogram = Histogram([0.0, 0.5, 1.0], [1, 1])
        with pytest.raises(ValueError, match="'value' must not contain infinite"):
            histogram.find(value)
        with pytest.raises(ValueError, match="'values' must not contain infinite"):
            histogram.vfind([0.1, value, 0.9])

    def test_find_vfind_coherence(self, y_fixtures, y_scores_fixtures):
        # Prepare the input data for the histogram
        y = y_fixtures["int"]
        y_scores = y_scores_fixtures["original"]

        # Create an equal width histogram
        histogram = Histogram.from_data(y_scores, y=y, method="eq-width")

        # Check the coherence for some test points
        test_scores = [i / 10 for i in range(-1, 12)]
        np.testing.assert_array_equal(
            histogram.vfind(test_scores),
            [histogram.find(score) for score in test_scores],
        )

        # Check the coherence for the histogram breakpoints
        np.testing.assert_array_equal(
            histogram.vfind(histogram.breakpoints),
            [histogram.find(score) for score in histogram.breakpoints],
        )

    def test_find_vfind_boundary_coherence(self):
        """Test find/vfind agree on all boundary edge cases"""
        histogram = Histogram(
            breakpoints=[0.0, 0.3, 0.7, 1.0],
            freqs=[10, 20, 15],
        )
        # Test: below min, at each breakpoint, between bins, above max
        edge_values = [-0.5, 0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0, 1.5]
        expected_bins = [0, 0, 0, 0, 1, 1, 2, 2, 2]
        np.testing.assert_array_equal(
            histogram.vfind(edge_values),
            expected_bins,
        )
        assert [histogram.find(value) for value in edge_values] == expected_bins

    def test_exact_breakpoints_match_histogram_construction(self):
        x = np.array([0.3, 0.7])
        y = np.array([0, 1])
        histogram = Histogram.from_data_and_breakpoints(
            x, breakpoints=[0.0, 0.3, 0.7, 1.0], y=y
        )

        assert histogram.freqs == [1, 1, 0]
        assert histogram.target_freqs == [(1, 0), (0, 1), (0, 0)]
        np.testing.assert_array_equal(
            calibrate_binary(x, histogram, only_positive=True, method="khiops"), [0, 1]
        )

    @pytest.mark.parametrize("y_scores_fixture", ["original", "constant"])
    @pytest.mark.parametrize("method", ["eq-freq", "eq-width", "khiops"])
    def test_manual_vs_khiops_coherence(
        self, y_fixtures, y_scores_fixture, y_scores_fixtures, method
    ):
        # Prepare the input data for the histogram
        y = y_fixtures["int"]
        y_scores = y_scores_fixtures[y_scores_fixture]

        # Obtain the histogram first with Khiops
        histogram_ref = Histogram.from_data(y_scores, y=y, method=method)

        # Rebuild it with the `from_data_and_breakpoints` method and check
        histogram = Histogram.from_data_and_breakpoints(
            y_scores, histogram_ref.breakpoints, y=y
        )
        assert histogram == histogram_ref


def sigmoid_stair(x):
    return (
        0.2 / (1 + np.exp(-400 * (x - 0.11)))
        + 0.3 / (1 + np.exp(-400 * (x - 0.19)))
        + 0.1 / (1 + np.exp(-400 * (x - 0.39)))
        + 0.25 / (1 + np.exp(-400 * (x - 0.75)))
        + 0.15 / (1 + np.exp(-400 * (x - 0.91)))
    )


def sine_cube_root(x):
    return 0.5 * (np.power(x, 1 / 3) * (1 + np.cos(16 * np.pi * x)))


def identity(x):
    return x


@pytest.fixture(name="distorted_scores", scope="session")
def fixture_distorted_scores():
    # Create the random scores
    rng = np.random.default_rng(seed=1234567)
    y_scores = rng.beta(a=0.4, b=0.6, size=100_000)
    y_scores_fixtures = {
        "1d": y_scores,
        "2d": np.transpose(np.vstack([1 - y_scores, y_scores])),
        "fake-2d": np.array(y_scores).reshape(y_scores.shape[0], 1),
    }
    # Build the fixture data dictionary
    data = {"y_scores_fixtures": y_scores_fixtures}

    # Expected ECE values were calculated with a grid of 1e-8 intervals
    for distortion_fun, expected_ece in (
        (sigmoid_stair, 0.07390433812747241),
        (sine_cube_root, 0.2381850813972994),
        (identity, 0),
    ):
        # Sample a binary distribution according to the distorted probabilities
        y_cond_probas = distortion_fun(y_scores)
        y = rng.binomial(1, y_cond_probas)

        # Store the label variants and their calibration expectation
        data[distortion_fun.__name__] = {
            "y_fixtures": {
                "int": (y, False),
                "str": (np.where(y == 0, "zero", "one"), True),
            },
            "theoretical_ece": expected_ece,
        }

    return data


@pytest.fixture(name="fixed_folds")
def fixture_fixed_folds(monkeypatch):
    """Replaces V-ECE shuffling with two fixed halves, swapping train and eval."""
    folds = (
        (np.array([2, 3]), np.array([0, 1])),
        (np.array([0, 1]), np.array([2, 3])),
    )

    class FixedKFold:
        def __init__(self, n_splits, shuffle, random_state):
            self.params = (n_splits, shuffle, random_state)

        def split(self, x):
            assert self.params == (2, True, 0)
            return iter(folds)

    monkeypatch.setattr(khalib_main, "KFold", FixedKFold)


class TestCEV2:
    def test_one_split_fits_and_evaluates_on_full_sample(self, monkeypatch):
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([0, 1, 1, 1])
        histogram = Histogram.from_data(scores, y=labels, method="eq-freq")
        expected = np.mean(
            np.abs(
                khalib_main.calibrate_binary(
                    scores, histogram, only_positive=True, method="khiops"
                )
                - scores
            )
        )

        def unexpected_kfold(*args, **kwargs):
            pytest.fail("n_splits=1 must not construct KFold.")

        monkeypatch.setattr(khalib_main, "KFold", unexpected_kfold)
        assert ce_v2(scores, labels, n_splits=1, method="eq-freq") == pytest.approx(
            expected
        )

    @pytest.mark.parametrize(
        "method", ["khiops-linear", "khiops", "eq-freq", "eq-width"]
    )
    def test_methods_cross_fit(self, method, fixed_folds):
        scores = np.array([0.2, 0.8, 0.2, 0.8])
        labels = np.array([1, 0, 1, 0])
        result = ce_v2(scores, labels, n_splits=2, method=method)
        if method in ("khiops", "eq-freq", "eq-width"):
            assert result == pytest.approx(0.8)
        else:
            assert 0 <= result <= 1

    def test_unequal_fold_means_and_calibrate_binary_reuse(self, monkeypatch):
        calls = []

        def calibrate(scores, histogram, only_positive, method):
            calls.append((np.array(scores), histogram, only_positive, method))
            return np.zeros(len(scores))

        monkeypatch.setattr(khalib_main, "calibrate_binary", calibrate)
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.9])
        labels = [0, 1, 0, 1, 0]
        result = ce_v2(scores, labels, n_splits=2, method="eq-freq")
        # KFold(random_state=0) holds out [0, 1, 2], then [3, 4].
        assert result == pytest.approx((0.2 + 0.65) / 2)
        assert len(calls) == 2
        assert all(call[2:] == (True, "khiops") for call in calls)
        np.testing.assert_array_equal(calls[0][0], scores[:3])
        np.testing.assert_array_equal(calls[1][0], scores[3:])

    def test_empty_equal_width_bins_use_interpolated_center(self, monkeypatch):
        scores = np.array([0.0, 1.0, 0.1, 0.26, 0.49, 0.51, 0.74, 0.9])
        labels = np.array([0, 1, 0, 0, 0, 0, 0, 0])
        original = khalib_main.calibrate_binary
        calls = []

        def calibrate(*args, **kwargs):
            calls.append(np.array(args[0]))
            return original(*args, **kwargs)

        monkeypatch.setattr(khalib_main, "calibrate_binary", calibrate)
        for index, probability in [
            (2, 0),
            (3, 1 / 3),
            (4, 1 / 3),
            (5, 2 / 3),
            (6, 2 / 3),
            (7, 1),
        ]:
            result = khalib_main._cross_fitted_ce(
                scores, labels, [(np.array([0, 1]), np.array([index]))], "eq-width", 4
            )
            assert result == pytest.approx(abs(probability - scores[index]))
        assert len(calls) == 6
        np.testing.assert_array_equal(calls[0], [0.1])
        assert calls[1].size == 0

    def test_empty_bin_centers_remain_distinct_at_float_precision(self):
        lower = 0.9
        edges = lower + np.spacing(lower) * np.arange(5)
        scores = np.array([edges[0], edges[-1], edges[2], edges[3]])
        labels = np.array([0, 1, 0, 0])
        for index, probability in [(2, 1 / 3), (3, 2 / 3)]:
            result = khalib_main._cross_fitted_ce(
                scores, labels, [(np.array([0, 1]), np.array([index]))], "eq-width", 4
            )
            assert result == pytest.approx(abs(probability - scores[index]))

    @pytest.mark.parametrize(
        "method", ["khiops-linear", "khiops", "eq-freq", "eq-width"]
    )
    def test_single_class_training_folds(self, method, fixed_folds):
        assert ce_v2(
            [0.2, 0.3, 0.7, 0.8], [0, 0, 1, 1], n_splits=2, method=method
        ) == pytest.approx(0.75)

    def test_binary_score_shapes_and_seed(self):
        scores = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
        labels = np.array(["no", "yes", "no", "yes", "no", "yes"])
        kwargs = {"n_splits": 3, "method": "eq-freq", "random_state": 42}
        expected = ce_v2(scores, labels, **kwargs)
        assert ce_v2(scores[:, None], labels[:, None], **kwargs) == expected
        assert (
            ce_v2(np.column_stack((1 - scores, scores)), labels, **kwargs) == expected
        )
        np.testing.assert_array_equal(scores, [0.05, 0.2, 0.4, 0.6, 0.8, 0.95])

    def test_default_linear_calibrator_reuses_calibrate_binary(
        self, fixed_folds, monkeypatch
    ):
        original = khalib_main.calibrate_binary
        methods = []

        def calibrate(*args, **kwargs):
            methods.append(kwargs["method"])
            return original(*args, **kwargs)

        monkeypatch.setattr(khalib_main, "calibrate_binary", calibrate)
        calibration_error([0.2, 0.8, 0.2, 0.8], [0, 1, 0, 1], n_splits=2)
        assert methods == ["khiops-linear", "khiops-linear"]

    def test_multiclass_modes(self, fixed_folds):
        scores = np.array(
            [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7], [0.6, 0.2, 0.2]]
        )
        labels = np.array([0, 2, 2, 1])
        kwargs = {"n_splits": 2, "method": "eq-freq", "max_bins": 2}
        assert ce_v2(scores, labels, **kwargs) == ce_v2(
            [0.8, 0.7, 0.7, 0.6], [1, 0, 1, 0], **kwargs
        )
        class_errors = [
            ce_v2(scores[:, k], (labels == k).astype(int), **kwargs) for k in range(3)
        ]
        assert ce_v2(scores, labels, multi_class_method="classwise", **kwargs) == (
            pytest.approx(np.dot(class_errors, [0.25, 0.25, 0.5]))
        )

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"n_splits": 0}, ValueError, "at least 1"),
            ({"n_splits": 5}, ValueError, "must not exceed"),
            ({"n_splits": True}, ValueError, "must be an integer"),
            ({"random_state": True}, TypeError, "must not be a boolean"),
            ({"method": "unknown"}, ValueError, "'calibrator'"),
            ({"method": "beta"}, ValueError, "'calibrator'"),
            ({"method": "khiops-linear", "max_bins": 2}, ValueError, "'max_bins'"),
            ({"method": "eq-width", "max_bins": -1}, ValueError, "'max_bins'"),
            ({"multi_class_method": "unknown"}, ValueError, "'multi_class_method'"),
        ],
    )
    def test_invalid_options(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            ce_v2([0.2, 0.8, 0.3, 0.7], [0, 1, 0, 1], **kwargs)

    @pytest.mark.parametrize("scores", [[-0.1, 0.8], [0.1, 1.1], [0.1, np.nan]])
    def test_invalid_scores(self, scores):
        with pytest.raises(ValueError, match="'y_scores'"):
            ce_v2(scores, [0, 1], n_splits=2)


class TestUnifiedCalibrationError:
    @pytest.mark.parametrize(
        ("estimator", "granularity", "expected"),
        [
            ("plugin", "sample", 0.3),
            ("plugin", "bin", 0.1),
            ("v-ece", "sample", 0.55),
            ("v-ece", "bin", 0.0),
        ],
    )
    def test_estimators_and_granularities(
        self, fixed_folds, estimator, granularity, expected
    ):
        assert calibration_error(
            [0.1, 0.9, 0.2, 0.4],
            [1, 0, 0, 1],
            calibrator="eq-freq",
            estimator=estimator,
            granularity=granularity,
            n_splits=2,
            max_bins=1,
        ) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("granularity", "expected"), [("sample", 0.35), ("bin", 0.25)]
    )
    def test_in_sample_histogram_error(self, granularity, expected):
        assert calibration_error(
            [0.1, 0.2, 0.8, 0.9],
            [0, 1, 1, 1],
            calibrator="eq-freq",
            estimator="plugin",
            granularity=granularity,
            n_splits=1,
            max_bins=1,
        ) == pytest.approx(expected)

    def test_bin_plugin_interpolates_empty_equal_width_bins(self, fixed_folds):
        assert calibration_error(
            [0.0, 1.0, 0.26, 0.74],
            [0, 1, 1, 0],
            calibrator="eq-width",
            estimator="plugin",
            granularity="bin",
            max_bins=4,
            n_splits=2,
        ) == pytest.approx((1 + (1 / 3 - 0.26)) / 2)

    @pytest.mark.parametrize("calibrator", ["khiops", "eq-freq", "eq-width"])
    def test_bin_plugin_handles_single_class_training(self, calibrator, fixed_folds):
        assert calibration_error(
            [0.2, 0.3, 0.7, 0.8],
            [0, 0, 1, 1],
            calibrator=calibrator,
            estimator="plugin",
            granularity="bin",
            n_splits=2,
        ) == pytest.approx(0.75)

    def test_variational_directions_from_fitted_probabilities(self, fixed_folds):
        scores = np.array([0.1, 0.9, 0.2, 0.8])
        labels = np.array([1, 0, 0, 1])
        predictions = np.empty(4)
        for train, held_out in [([2, 3], [0, 1]), ([0, 1], [2, 3])]:
            histogram = Histogram.from_data(scores[train], y=labels[train])
            predicted = calibrate_binary(
                scores[held_out],
                histogram,
                method="khiops-linear",
                only_positive=True,
            )
            predictions[held_out] = predicted
        expected = max(0.0, np.mean(np.sign(scores - predictions) * (scores - labels)))
        assert calibration_error(
            scores, labels, calibrator="khiops-linear", n_splits=2
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("estimator", ["plugin", "v-ece"])
    @pytest.mark.parametrize("granularity", ["sample", "bin"])
    def test_classwise_uses_prevalence_and_shared_folds(self, estimator, granularity):
        scores = np.array(
            [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7], [0.6, 0.2, 0.2]]
        )
        labels = np.array([0, 2, 2, 1])
        kwargs = {
            "calibrator": "eq-freq",
            "estimator": estimator,
            "granularity": granularity,
            "n_splits": 2,
            "random_state": 7,
            "max_bins": 2,
        }
        errors = [
            calibration_error(scores[:, k], labels == k, **kwargs) for k in range(3)
        ]
        assert calibration_error(
            scores, labels, multi_class_method="classwise", **kwargs
        ) == pytest.approx(np.dot(errors, [0.25, 0.25, 0.5]))

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"estimator": "v-ece", "n_splits": 1}, "'n_splits'"),
            ({"estimator": "invalid"}, "'estimator'"),
            ({"estimator": None}, "'estimator'"),
            ({"calibrator": "invalid"}, "'calibrator'"),
            ({"calibrator": "beta"}, "'calibrator'"),
            ({"granularity": "invalid"}, "'granularity'"),
            ({"granularity": "bin", "calibrator": "khiops-linear"}, "'granularity'"),
        ],
    )
    def test_rejects_invalid_combinations(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            calibration_error([0.2, 0.8], [0, 1], **kwargs)


class TestECE:
    @pytest.mark.parametrize(
        ("estimator", "calibrator"),
        [("plugin", "khiops-linear"), ("v-ece", "khiops")],
    )
    def test_khiops_normalization_preserves_raw_score_residuals(
        self, estimator, calibrator
    ):
        scores = np.full(40, 0.12345678904)
        labels = np.tile([0, 1], 20)
        assert calibration_error(
            scores, labels, estimator=estimator, calibrator=calibrator
        ) == pytest.approx(0.37654321096, rel=0, abs=1e-15)
        np.testing.assert_array_equal(scores, np.full(40, 0.12345678904))

    def test_v_ece_uses_sample_and_bin_level_directions(self, fixed_folds, monkeypatch):
        histogram_inputs = []

        def fit_histogram(x, y, method, max_bins):
            histogram_inputs.append((x.copy(), y.copy(), method, max_bins))
            return Histogram.from_data_and_breakpoints(x, breakpoints=[0.0, 1.0], y=y)

        monkeypatch.setattr(Histogram, "from_data", fit_histogram)
        scores = [0.2, 0.8, 0.2, 0.8]
        labels = [1, 0, 1, 0]

        assert calibration_error(
            scores,
            labels,
            estimator="v-ece",
            granularity="sample",
            calibrator="eq-freq",
            n_splits=2,
        ) == pytest.approx(0.8)
        assert (
            calibration_error(
                scores,
                labels,
                estimator="v-ece",
                granularity="bin",
                calibrator="eq-freq",
                n_splits=2,
            )
            == 0.0
        )
        assert len(histogram_inputs) == 4
        assert all(item[2:] == ("eq-freq", 0) for item in histogram_inputs)
        np.testing.assert_array_equal(histogram_inputs[0][0], [0.2, 0.8])
        np.testing.assert_array_equal(histogram_inputs[0][1], [1, 0])
        np.testing.assert_array_equal(histogram_inputs[1][0], [0.2, 0.8])
        np.testing.assert_array_equal(histogram_inputs[1][1], [1, 0])

    def test_v_ece_clips_only_after_aggregating_folds(self, fixed_folds, monkeypatch):
        def fit_histogram(x, y, method, max_bins):
            return Histogram.from_data_and_breakpoints(x, breakpoints=[0.0, 1.0], y=y)

        monkeypatch.setattr(Histogram, "from_data", fit_histogram)
        assert (
            calibration_error(
                [0.1, 0.3, 0.3, 0.7],
                [0, 1, 0, 1],
                estimator="v-ece",
                granularity="sample",
                calibrator="eq-freq",
                n_splits=2,
            )
            == 0.0
        )

    def test_v_ece_gives_empty_training_bins_zero_direction(
        self, fixed_folds, monkeypatch
    ):
        def fit_histogram(x, y, method, max_bins):
            return Histogram.from_data_and_breakpoints(
                x, breakpoints=[0.0, 0.5, 1.0], y=y
            )

        monkeypatch.setattr(Histogram, "from_data", fit_histogram)
        assert (
            calibration_error(
                [0.8, 0.9, 0.1, 0.2],
                [0, 1, 0, 1],
                estimator="v-ece",
                calibrator="eq-freq",
                n_splits=2,
            )
            == 0.0
        )

    def test_v_ece_bin_granularity_with_equal_width_empty_bins(
        self, fixed_folds, monkeypatch
    ):
        histogram_inputs = []

        def fit_histogram(x, y, method, max_bins):
            histogram_inputs.append((method, max_bins))
            return Histogram.from_data_and_breakpoints(
                x, breakpoints=[0.0, 0.3, 0.7, 1.0], y=y
            )

        monkeypatch.setattr(Histogram, "from_data", fit_histogram)
        assert (
            calibration_error(
                [0.1, 0.9, 0.5, 0.5],
                [0, 1, 1, 0],
                estimator="v-ece",
                calibrator="eq-width",
                granularity="bin",
                max_bins=3,
                n_splits=2,
            )
            == 0.0
        )
        assert histogram_inputs == [("eq-width", 3), ("eq-width", 3)]

    def test_v_ece_supports_single_class_training_complements(self, fixed_folds):
        ece = calibration_error(
            [0.2, 0.3, 0.7, 0.8],
            [0, 0, 1, 1],
            estimator="v-ece",
            n_splits=2,
        )
        assert isinstance(ece, float)

    def test_v_ece_supports_top_label_multiclass_scores(self, fixed_folds, monkeypatch):
        fitted = []

        def fit_histogram(x, y, method, max_bins):
            fitted.append((x.copy(), y.copy()))
            return Histogram.from_data_and_breakpoints(x, breakpoints=[0.0, 1.0], y=y)

        monkeypatch.setattr(Histogram, "from_data", fit_histogram)
        scores = [
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.2, 0.7],
            [0.6, 0.2, 0.2],
        ]
        assert (
            calibration_error(
                scores,
                [0, 2, 2, 1],
                estimator="v-ece",
                calibrator="eq-freq",
                n_splits=2,
            )
            >= 0.0
        )
        np.testing.assert_array_equal(fitted[0][0], [0.7, 0.6])
        np.testing.assert_array_equal(fitted[0][1], [1, 0])

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"n_splits": 1}, ValueError, "at least 2"),
            ({"n_splits": 3}, ValueError, "must not exceed"),
            ({"n_splits": 2.5}, ValueError, "must be an integer"),
            ({"n_splits": True}, ValueError, "must be an integer"),
            ({"random_state": True}, TypeError, "must not be a boolean"),
        ],
    )
    def test_v_ece_rejects_unsupported_options(self, kwargs, error, match):
        with pytest.raises(error, match=match):
            calibration_error(
                [0.2, 0.8],
                [0, 1],
                estimator="v-ece",
                calibrator="khiops-linear",
                **kwargs,
            )

    @pytest.mark.parametrize(
        ("scores", "match"),
        [
            ([-0.1, 0.8], r"values in \[0, 1\]"),
            ([0.2, 1.1], r"values in \[0, 1\]"),
        ],
    )
    def test_v_ece_rejects_scores_outside_probability_range(self, scores, match):
        with pytest.raises(ValueError, match=match):
            calibration_error(
                scores,
                [0, 1],
                estimator="v-ece",
                calibrator="eq-freq",
                n_splits=2,
            )

    def test_v_ece_is_the_default_estimator(self):
        scores = [0.1, 0.4, 0.7, 0.9, 0.2, 0.6]
        labels = [0, 1, 1, 0, 0, 1]
        kwargs = {"calibrator": "eq-freq", "n_splits": 2}
        assert calibration_error(scores, labels, **kwargs) == calibration_error(
            scores, labels, estimator="v-ece", **kwargs
        )
        assert calibration_error(scores, labels, **kwargs) != plugin_ece(
            scores, labels, **kwargs
        )

    @pytest.mark.parametrize("parameter", ["granularity", "multi_class_method"])
    @pytest.mark.parametrize("invalid", ["typo", "", None])
    @pytest.mark.parametrize(
        ("scores", "labels"),
        [
            ([0.1, 0.9], [0, 1]),
            ([[0.4, 0.4, 0.2], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]], [0, 1, 2]),
        ],
    )
    def test_rejects_invalid_estimation_methods(
        self, parameter, invalid, scores, labels
    ):
        with pytest.raises(ValueError, match=rf"'{parameter}' must be"):
            plugin_ece(scores, labels, **{parameter: invalid})

    @pytest.mark.parametrize(
        ("scores", "labels"),
        [
            ([np.nan, 0.9], [0, 1]),
            ([[np.nan], [0.9]], [0, 1]),
            ([[np.nan, 0.1], [0.1, 0.9]], [0, 1]),
            ([[0.8, 0.1, np.nan], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], [0, 1, 2]),
        ],
    )
    @pytest.mark.parametrize("dtype", [float, object])
    def test_rejects_nan_scores(self, scores, labels, dtype):
        # Reject NaN in every score shape, including unused columns
        scores = np.array(scores, dtype=dtype)
        with pytest.raises(ValueError, match="'y_scores' must not contain NaN"):
            calibration_error(scores, labels)

    @pytest.mark.parametrize("granularity", ["bin", "sample"])
    @pytest.mark.parametrize(
        ("scores", "labels", "multi_class_method"),
        [
            ([np.nan, 0.9], [0, 1], "top-label"),
            (
                [[0.8, 0.1, np.nan], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
                [0, 1, 2],
                "top-label",
            ),
            (
                [[0.8, 0.1, np.nan], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
                [0, 1, 2],
                "classwise",
            ),
        ],
    )
    def test_ece_modes_do_not_bypass_nan_validation(
        self, granularity, scores, labels, multi_class_method
    ):
        with pytest.raises(ValueError, match="'y_scores' must not contain NaN"):
            plugin_ece(
                scores,
                labels,
                granularity=granularity,
                multi_class_method=multi_class_method,
            )

    @pytest.mark.parametrize(
        "scores",
        [
            [-np.inf, 0.9],
            [[0.9, -np.inf, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]],
        ],
    )
    def test_rejects_infinite_scores(self, scores):
        labels = [0, 1] if np.asarray(scores).ndim == 1 else [0, 1, 2]
        with pytest.raises(ValueError, match="'y_scores' must not contain infinite"):
            calibration_error(scores, labels)

    @pytest.mark.parametrize("granularity", ["bin", "sample"])
    @pytest.mark.parametrize("multi_class_method", ["top-label", "classwise"])
    @pytest.mark.parametrize(
        ("scores", "labels"),
        [
            ([0.1, 0.9], [0, 1]),
            ([[0.1], [0.9]], [0, 1]),
            ([[0.9, 0.1], [0.1, 0.9]], [0, 1]),
            ([[0.4, 0.4, 0.2], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]], [0, 1, 2]),
        ],
    )
    def test_numeric_object_scores(
        self, granularity, multi_class_method, scores, labels
    ):
        # Object scores must behave like floating-point scores in every ECE mode
        kwargs = {"granularity": granularity, "multi_class_method": multi_class_method}
        expected = plugin_ece(np.array(scores, dtype=float), labels, **kwargs)
        assert plugin_ece(
            np.array(scores, dtype=object), labels, **kwargs
        ) == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("granularity", "expected"), [("bin", 1 / 30), ("sample", 13 / 90)]
    )
    @pytest.mark.parametrize("labels", [[0, 1, 2], ["bird", "cat", "dog"]])
    def test_top_label_ties_select_first_class(self, granularity, expected, labels):
        # The tied first row is correct only when the first maximum is selected
        scores = [[0.4, 0.4, 0.2], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]]
        assert plugin_ece(
            scores, labels, granularity=granularity, calibrator="eq-width", max_bins=1
        ) == pytest.approx(expected)

    @pytest.mark.parametrize("multi_class_method", ["top-label", "classwise"])
    @pytest.mark.parametrize(
        ("scores", "y"),
        [
            ([0.1], [0, 1]),
            ([0.1, 0.9], [0]),
            ([[0.9, 0.1]], [0, 1]),
            ([[0.1, 0.2, 0.7]], [0, 1, 2]),
            ([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]], [0]),
            ([0.1, 0.5, 0.9], [0, 1]),
        ],
    )
    def test_rejects_mismatched_sample_counts(self, scores, y, multi_class_method):
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            plugin_ece(scores, y, multi_class_method=multi_class_method)

    @pytest.mark.parametrize("granularity", ["bin", "sample"])
    @pytest.mark.parametrize("multi_class_method", ["top-label", "classwise"])
    @pytest.mark.parametrize(
        "y",
        [
            [0, 0, 0, 0],
            [0, 2, 0, 2],
            ["cat", "dog", "cat", "dog"],
            [0, 1, 2, 3],
        ],
    )
    def test_multiclass_rejects_mismatched_classes(
        self, granularity, multi_class_method, y
    ):
        # Reject missing or extra labels before mapping score columns to classes
        scores = np.array(
            [[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.3, 0.3, 0.4]]
        )
        with pytest.raises(
            ValueError,
            match="Number of distinct labels in 'y' must match.*"
            rf"{len(set(y))} != 3",
        ):
            plugin_ece(
                scores,
                y,
                granularity=granularity,
                multi_class_method=multi_class_method,
            )

    @pytest.mark.parametrize("granularity", ["bin", "sample"])
    @pytest.mark.parametrize("all_correct", [False, True])
    def test_top_label_rejects_single_correctness_outcome(
        self, granularity, all_correct
    ):
        # Vary confidence while keeping every prediction correct or incorrect
        scores = np.array([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.2, 0.2, 0.6]])
        y = np.array([0, 1, 2]) if all_correct else np.array([1, 2, 0])
        with pytest.raises(
            ValueError, match="Top-label CE requires both correct and incorrect"
        ):
            plugin_ece(scores, y, granularity=granularity)

    @pytest.mark.parametrize(
        "scores", [[0.8, 0.9], [[0.8], [0.9]], [[0.2, 0.8], [0.1, 0.9]]]
    )
    def test_binary_rejects_single_class_target(self, scores):
        with pytest.raises(ValueError, match="Binary CE requires exactly two"):
            plugin_ece(np.array(scores), np.array(["cat", "cat"]))

    @pytest.mark.parametrize("granularity", ["bin", "sample"])
    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(lambda values: values[:, np.newaxis], id="column"),
            pytest.param(lambda values: values.tolist(), id="list"),
        ],
    )
    def test_binary_vector_inputs(self, granularity, convert):
        # Compare list and single-column inputs with vector inputs
        scores = np.array([0.1, 0.9])
        y = np.array([0, 1])
        expected = plugin_ece(scores, y, granularity=granularity)
        scores, y = convert(scores), convert(y)

        assert plugin_ece(scores, y, granularity=granularity) == pytest.approx(expected)

    @pytest.mark.parametrize("y_fixture", ["bool", "float", "int", "intnl", "str"])
    @pytest.mark.parametrize("y_scores_fixture", ["original", "original-2d"])
    @pytest.mark.parametrize(
        ("granularity", "expected_ece"),
        [("bin", 0.036162213), ("sample", 0.086438357)],
    )
    def test_fast_binary_ece(
        self,
        granularity,
        expected_ece,
        y_fixture,
        y_fixtures,
        y_scores_fixture,
        y_scores_fixtures,
    ):
        # Prepare the input data for the ECE estimation
        y = y_fixtures[y_fixture]
        y_scores = y_scores_fixtures[y_scores_fixture].copy()
        if is_target_inverted(y_fixture):
            if len(y_scores.shape) == 1:
                y_scores = 1 - y_scores
            else:
                y_scores[:, [0, 1]] = y_scores[:, [1, 0]]

        # Estimate the ECE
        ece = plugin_ece(y_scores, y, granularity=granularity)
        assert ece == pytest.approx(expected_ece)

    @pytest.mark.parametrize(
        ("multi_class_method", "expected_ece"),
        [("top-label", 0.0723944), ("classwise", 0.04642129)],
    )
    @pytest.mark.parametrize("as_list", [False, True])
    def test_fast_multi_class_ece(
        self, multi_class_method, expected_ece, as_list, vehicles_scores_df
    ):
        # Preserve multiclass score matrices while normalizing target vectors
        scores = vehicles_scores_df.drop("y", axis=1).to_numpy()
        y = vehicles_scores_df.y.to_numpy()
        if as_list:
            scores, y = scores.tolist(), y.tolist()
        else:
            y = y[:, np.newaxis]
        ece = plugin_ece(
            scores,
            y,
            multi_class_method=multi_class_method,
        )
        assert ece == pytest.approx(expected_ece)

    @pytest.mark.slow
    @pytest.mark.parametrize("y_fixture_name", ["int", "str"])
    @pytest.mark.parametrize("y_scores_fixture_name", ["1d", "2d", "fake-2d"])
    @pytest.mark.parametrize(
        "distortion_fun_name", ["sine_cube_root", "sigmoid_stair", "identity"]
    )
    # Bin-level estimators are lower bounds, and V-ECE is noisier from cross-fitting
    @pytest.mark.parametrize(
        ("estimator", "granularity", "tolerances"),
        [
            pytest.param(
                "plugin",
                "sample",
                {"sigmoid_stair": 1e-3, "sine_cube_root": 1e-3, "identity": 2.5e-2},
                id="ece",
            ),
            pytest.param(
                "plugin",
                "bin",
                {"sigmoid_stair": 2e-2, "sine_cube_root": 1e-3, "identity": 2.5e-2},
                id="ece-bin",
            ),
            pytest.param(
                "v-ece",
                "sample",
                {"sigmoid_stair": 5e-3, "sine_cube_root": 5e-3, "identity": 2.5e-2},
                id="v-ece-label-bin",
            ),
            pytest.param(
                "v-ece",
                "bin",
                {"sigmoid_stair": 2e-2, "sine_cube_root": 5e-3, "identity": 2.5e-2},
                id="v-ece-bin",
            ),
        ],
    )
    def test_accuracy_binary_ece(
        self,
        distorted_scores,
        distortion_fun_name,
        y_scores_fixture_name,
        y_fixture_name,
        estimator,
        granularity,
        tolerances,
    ):
        # Prepare the input data for the ECE estimation
        y_scores = distorted_scores["y_scores_fixtures"][y_scores_fixture_name].copy()
        y, inverted_target = distorted_scores[distortion_fun_name]["y_fixtures"][
            y_fixture_name
        ]
        if inverted_target:
            if len(y_scores.shape) == 1 or y_scores.shape[1] == 1:
                y_scores = 1 - y_scores
            else:
                y_scores[:, [0, 1]] = y_scores[:, [1, 0]]

        # Estimate the ECE
        ece = calibration_error(
            y_scores,
            y,
            estimator=estimator,
            granularity=granularity,
            calibrator="khiops",
        )
        assert ece == pytest.approx(
            distorted_scores[distortion_fun_name]["theoretical_ece"],
            abs=tolerances[distortion_fun_name],
        )


def _clf_data_builder(n_train, n_calib, n_test, n_classes, n_features, n_informative):
    # Note, we build this way to ensure reproducibility for the not_fitted/None case
    x, y = make_classification(
        n_samples=n_train + n_calib + n_test,
        n_classes=n_classes,
        n_features=n_features,
        n_informative=n_informative,
        random_state=1,
        return_X_y=True,
    )
    x_train, x_not_train, y_train, y_not_train = train_test_split(
        x, y, train_size=n_train, random_state=2
    )
    x_calib, x_test, y_calib, y_test = train_test_split(
        x_not_train, y_not_train, train_size=n_calib, random_state=3
    )

    return x_train, x_calib, x_test, y_train, y_calib, y_test


@pytest.fixture(name="clf_data", scope="session")
def fixture_clf_data():
    """Builds each requested dataset once per session."""

    @cache
    def build_data(class_mode, train_mode):
        n_classes = {"binary": 2, "multi_class": 4}[class_mode]
        n_train, n_calib, n_test = {
            "fast": (1_000, 1_000, 1_000),
            "slow": (10_000, 10_000, 30_000),
        }[train_mode]
        return _clf_data_builder(
            n_train=n_train,
            n_calib=n_calib,
            n_test=n_test,
            n_classes=n_classes,
            n_features=10,
            n_informative=n_classes,
        )

    return build_data


def _fail_second_histogram(monkeypatch):
    """Injects a failure after one real histogram has been built."""
    build_histogram = Histogram.from_data
    calls = 0

    def failing_histogram(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("Histogram construction failed")
        return build_histogram(*args, **kwargs)

    monkeypatch.setattr(Histogram, "from_data", failing_histogram)


def _ovo_svc(probability):
    # SVC(probability=True) is deprecated; wrap it to get predict_proba instead
    svc = SVC(decision_function_shape="ovo", random_state=0)
    return CalibratedClassifierCV(svc, ensemble=False) if probability else svc


class TestKhalibClassifier:
    def test_sample_warnings_are_filtered_during_estimator_fit(self, monkeypatch):
        sample_warning = "Sample datasets location does not exist (/missing/samples)."

        def failing_fit(self, x, y):
            warnings.warn_explicit(
                sample_warning,
                UserWarning,
                filename="runner.py",
                lineno=1,
                module="khiops.core.internals.runner",
            )
            warnings.warn("Unrelated fit warning", UserWarning, stacklevel=2)
            raise RuntimeError("Estimator fit failed")

        monkeypatch.setattr(KhiopsClassifier, "fit", failing_fit)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="Estimator fit failed"):
                KhalibClassifier(random_state=0).fit(
                    np.arange(20).reshape(-1, 1), np.tile([0, 1], 10)
                )
            warnings.warn_explicit(
                sample_warning,
                UserWarning,
                filename="runner.py",
                lineno=1,
                module="khiops.core.internals.runner",
            )

        assert [str(warning.message) for warning in captured] == [
            "Unrelated fit warning",
            sample_warning,
        ]

    @pytest.mark.parametrize("random_state", [True, np.bool_(True)])
    def test_fit_rejects_boolean_random_state(self, random_state):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        calibrator = KhalibClassifier(LogisticRegression(), random_state=random_state)
        with pytest.raises(TypeError, match="'random_state' must not be a boolean"):
            calibrator.fit(x, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize(
        ("params", "error", "message"),
        [
            pytest.param(
                {"method": "linear"},
                ValueError,
                r"method must be in \['khiops-linear', 'khiops'\]",
                id="unknown-method",
            ),
            pytest.param(
                {"force_edges": "yes"},
                TypeError,
                "'force_edges' must be a boolean",
                id="string-force-edges",
            ),
            pytest.param(
                {"force_edges": 1},
                TypeError,
                "'force_edges' must be a boolean",
                id="integer-force-edges",
            ),
        ],
    )
    def test_fit_rejects_invalid_calibration_options(self, params, error, message):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1], 30)
        calibrator = KhalibClassifier(LogisticRegression(), **params)
        with pytest.raises(error, match=message):
            calibrator.fit(x, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize("n_classes", [2, 3])
    @pytest.mark.parametrize("force_edges", [False, True])
    def test_linear_method_interpolates_fitted_curves(self, n_classes, force_edges):
        # Fit a linear calibration on probability scores
        rng = np.random.default_rng(7)
        x = rng.normal(size=(600, 2))
        y = np.argmax(x @ rng.normal(size=(2, n_classes)), axis=1)
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator, force_edges=force_edges).fit(x, y)

        # Check each class mapping against its curve and the edge constraints
        scores = estimator.predict_proba(x)[:, -1 if n_classes == 2 else slice(None)]
        scores = scores.reshape(len(x), -1)
        assert len(calibrator.curves_) == len(calibrator.histograms_) == scores.shape[1]
        expected = np.column_stack(
            [
                np.interp(scores[:, k], *calibrator.curves_[k])
                for k in range(scores.shape[1])
            ]
        )
        if n_classes == 2:
            expected = np.column_stack((1 - expected[:, 0], expected[:, 0]))
        else:
            expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(calibrator.predict_proba(x), expected)
        for nodes, node_probas in calibrator.curves_:
            assert np.all(np.diff(nodes) > 0)
            assert np.all((node_probas >= 0) & (node_probas <= 1))
            if force_edges:
                assert (nodes[0], nodes[-1]) == (0.0, 1.0)
                assert (node_probas[0], node_probas[-1]) == (0.0, 1.0)

    def test_khiops_method_has_no_curves(self):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1], 30)
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator, method="khiops").fit(x, y)
        assert calibrator.curves_ is None
        scores = estimator.predict_proba(x)[:, 1]
        np.testing.assert_array_equal(
            calibrator.predict_proba(x),
            calibrate_binary(scores, calibrator.histograms_[0], method="khiops"),
        )

    def test_linear_method_defaults_to_forced_edges(self):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1], 30)
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator).fit(x, y)
        assert calibrator.force_edges is True
        assert all(
            (nodes[0], nodes[-1], node_probas[0], node_probas[-1])
            == (0.0, 1.0, 0.0, 1.0)
            for nodes, node_probas in calibrator.curves_
        )

    def test_classifier_accepts_sparse_feature_matrices(self):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        x_sparse = csr_matrix(x)
        calibrator = KhalibClassifier(LogisticRegression()).fit(x_sparse, y)
        assert calibrator.predict_proba(x_sparse[:5]).shape == (5, 3)

    def test_fit_clones_unfitted_estimator(self):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        estimator = LogisticRegression()
        calibrator = KhalibClassifier(estimator, random_state=0).fit(x, y)

        assert not hasattr(estimator, "classes_")
        assert calibrator.fitted_estimator_ is not estimator
        assert calibrator.predict_proba(x[:5]).shape == (5, 3)

    def test_fit_copies_prefitted_estimator(self):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator).fit(x, y)
        probabilities = calibrator.predict_proba(x[:5])

        estimator.fit(x, np.tile([0, 1], 30))

        assert calibrator.fitted_estimator_ is not estimator
        np.testing.assert_array_equal(calibrator.classes_, [0, 1, 2])
        np.testing.assert_allclose(calibrator.predict_proba(x[:5]), probabilities)

    @pytest.mark.parametrize("missing", [np.nan, pd.NA])
    def test_fit_rejects_missing_labels(self, missing):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20).astype(object)
        y[0] = missing
        calibrator = KhalibClassifier(LogisticRegression())
        with pytest.raises(
            ValueError, match="'y' must not contain NaN or missing values"
        ):
            calibrator.fit(x, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize("parameter", ["X", "y", "train_size", "random_state"])
    @pytest.mark.parametrize("as_object", [False, True])
    def test_fit_rejects_complex_inputs(self, parameter, as_object):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        inputs = {"X": x, "y": y, "train_size": 0.75, "random_state": 0}
        value = np.asarray(inputs[parameter], dtype=complex)
        inputs[parameter] = value.astype(object) if as_object else value
        calibrator = KhalibClassifier(
            LogisticRegression(),
            train_size=inputs["train_size"],
            random_state=inputs["random_state"],
        )
        with pytest.raises(
            ValueError, match=rf"'{parameter}' must contain only real values"
        ):
            calibrator.fit(inputs["X"], inputs["y"])
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize("sparse", [False, True])
    def test_predict_rejects_complex_features(self, sparse):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile([0, 1, 2], 20)
        calibrator = KhalibClassifier(LogisticRegression().fit(x, y)).fit(x, y)
        features = x[:2].astype(complex)
        if sparse:
            features = csr_matrix(features)
        with pytest.raises(ValueError, match="'X' must contain only real values"):
            calibrator.predict_proba(features)

    @pytest.mark.parametrize("n_classes", [2, 3])
    @pytest.mark.parametrize("during_fit", [False, True])
    def test_rejects_complex_estimator_scores(self, monkeypatch, n_classes, during_fit):
        x = np.arange(60).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 60 // n_classes)
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator)
        if not during_fit:
            calibrator.fit(x, y)
        target = estimator if during_fit else calibrator.fitted_estimator_
        predict_proba = target.predict_proba

        def complex_proba(features):
            return predict_proba(features).astype(complex)

        monkeypatch.setattr(target, "predict_proba", complex_proba)
        operation = calibrator.fit if during_fit else calibrator.predict_proba
        args = (x, y) if during_fit else (x[:2],)
        with pytest.raises(ValueError, match="'scores' must contain only real values"):
            operation(*args)

    @pytest.mark.parametrize("search_type", [GridSearchCV, RandomizedSearchCV])
    @pytest.mark.parametrize("n_classes", [3, 4])
    @pytest.mark.parametrize("prefitted", [False, True])
    @pytest.mark.parametrize("pipeline_outside", [False, True])
    def test_rejects_search_ovo_decision_scores(
        self, search_type, n_classes, prefitted, pipeline_outside
    ):
        # Exercise delegation in both directions between pipelines and searches
        x = np.arange(120).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 120 // n_classes)
        estimator = search_type(
            make_pipeline(StandardScaler(), SVC(decision_function_shape="ovo")),
            {"svc__C": [1.0]},
            cv=2,
            **({"n_iter": 1} if search_type is RandomizedSearchCV else {}),
        )
        if pipeline_outside:
            estimator = make_pipeline(StandardScaler(), estimator)
        if prefitted:
            estimator.fit(x, y)
        calibrator = KhalibClassifier(estimator, random_state=0)
        with pytest.raises(ValueError, match='decision_function_shape="ovo"'):
            calibrator.fit(x, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize("search_type", [GridSearchCV, RandomizedSearchCV])
    @pytest.mark.parametrize(
        ("n_classes", "probability"), [(2, False), (3, True), (4, True)]
    )
    def test_search_ovo_setting_allows_binary_scores_and_probabilities(
        self, search_type, n_classes, probability
    ):
        x = np.arange(120).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 120 // n_classes)
        estimator = search_type(
            _ovo_svc(probability),
            {"estimator__C": [1.0]} if probability else {"C": [1.0]},
            cv=2,
            **({"n_iter": 1} if search_type is RandomizedSearchCV else {}),
        ).fit(x, y)
        calibrator = KhalibClassifier(estimator, force_edges=probability).fit(x, y)
        probabilities = calibrator.predict_proba(x[:5])
        assert probabilities.shape == (5, n_classes)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    @pytest.mark.parametrize("search_type", [GridSearchCV, RandomizedSearchCV])
    @pytest.mark.parametrize("n_classes", [3, 4])
    def test_predict_uses_snapshot_after_search_mutation(self, search_type, n_classes):
        # Mutating the caller's fitted search does not alter calibrated predictions
        x = np.arange(120).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 120 // n_classes)
        estimator = search_type(
            SVC(decision_function_shape="ovr"),
            {"C": [1.0]},
            cv=2,
            **({"n_iter": 1} if search_type is RandomizedSearchCV else {}),
        ).fit(x, y)
        calibrator = KhalibClassifier(estimator, force_edges=False).fit(x, y)
        probabilities = calibrator.predict_proba(x[:5])
        estimator.best_estimator_.set_params(decision_function_shape="ovo")
        np.testing.assert_allclose(calibrator.predict_proba(x[:5]), probabilities)

    @pytest.mark.parametrize("n_classes", [3, 4])
    @pytest.mark.parametrize("prefitted", [False, True])
    @pytest.mark.parametrize("pipeline_depth", [0, 1, 2])
    def test_rejects_multiclass_ovo_decision_scores(
        self, n_classes, prefitted, pipeline_depth
    ):
        # Three-class pairwise scores have the same shape as classwise scores
        x = np.arange(120).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 120 // n_classes)
        estimator = SVC(decision_function_shape="ovo")
        for _ in range(pipeline_depth):
            estimator = make_pipeline(StandardScaler(), estimator)
        if prefitted:
            estimator.fit(x, y)
        calibrator = KhalibClassifier(estimator, random_state=0)
        with pytest.raises(ValueError, match='decision_function_shape="ovo"'):
            calibrator.fit(x, y)
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize(
        ("n_classes", "probability"), [(2, False), (3, True), (4, True)]
    )
    @pytest.mark.parametrize("pipeline_depth", [0, 1, 2])
    def test_ovo_setting_allows_binary_scores_and_probabilities(
        self, n_classes, probability, pipeline_depth
    ):
        # The OVO setting does not affect binary scores or predict_proba columns
        x = np.arange(120).reshape(-1, 1)
        y = np.tile(np.arange(n_classes), 120 // n_classes)
        estimator = _ovo_svc(probability)
        for _ in range(pipeline_depth):
            estimator = make_pipeline(StandardScaler(), estimator)
        estimator.fit(x, y)
        calibrator = KhalibClassifier(estimator, force_edges=probability).fit(x, y)
        probabilities = calibrator.predict_proba(x[:5])
        assert probabilities.shape == (5, n_classes)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    @pytest.mark.parametrize("n_classes", [3, 4])
    @pytest.mark.parametrize("pipeline_depth", [0, 1, 2])
    def test_predict_uses_snapshot_after_estimator_mutation(
        self, n_classes, pipeline_depth
    ):
        # Mutating the caller's estimator does not alter calibrated predictions
        x = np.arange(60).reshape(-1, 1)
        y = np.repeat(np.arange(n_classes), 60 // n_classes)
        classifier = SVC(decision_function_shape="ovr")
        estimator = classifier
        for _ in range(pipeline_depth):
            estimator = make_pipeline(StandardScaler(), estimator)
        estimator.fit(x, y)
        calibrator = KhalibClassifier(estimator, force_edges=False).fit(x, y)
        probabilities = calibrator.predict_proba(x[:5])
        classifier.set_params(decision_function_shape="ovo")
        np.testing.assert_allclose(calibrator.predict_proba(x[:5]), probabilities)

    @pytest.mark.parametrize(
        ("classes", "calibration_labels"),
        [
            ([10, 20], [10, 10]),
            ([10, 20], [20, 20]),
            (["a", "b", "c"], ["a", "c"]),
            (["a", "b", "c"], ["a", "b", "d"]),
        ],
    )
    def test_fit_rejects_mismatched_calibration_classes(
        self, classes, calibration_labels
    ):
        # Use a fitted estimator whose classes differ from the calibration labels
        x = np.arange(60).reshape(-1, 1)
        y = np.repeat(classes, 60 // len(classes))
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator)
        with pytest.raises(ValueError, match="Calibration labels must.*exactly match"):
            calibrator.fit(x[: len(calibration_labels)], calibration_labels)
        assert not hasattr(calibrator, "histograms_")
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)
        with pytest.raises(NotFittedError):
            calibrator.predict_proba(x[:1])

    @pytest.mark.parametrize("n_classes", [2, 3])
    def test_fit_rejects_split_missing_calibration_class(self, n_classes):
        # The fixed split puts the only example of the last class in training
        x = np.arange(12).reshape(-1, 1)
        y = np.zeros(12, dtype=int)
        y[0] = n_classes - 1
        if n_classes == 3:
            y[1:6] = 1
        calibrator = KhalibClassifier(LogisticRegression(), random_state=0)
        with pytest.raises(ValueError, match="Calibration labels must.*exactly match"):
            calibrator.fit(x, y)
        assert not hasattr(calibrator.estimator, "classes_")
        assert not hasattr(calibrator, "histograms_")
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)

    @pytest.mark.parametrize("failure", ["labels", "histogram"])
    def test_failed_refit_preserves_state(self, monkeypatch, failure):
        # Retain a working model while fitting a replacement with different labels
        x = np.arange(60).reshape(-1, 1)
        y = np.repeat([0, 1, 2], 20)
        calibrator = KhalibClassifier(LogisticRegression().fit(x, y))
        calibrator.fit(x, y)
        old_estimator = calibrator.fitted_estimator_
        old_histograms = calibrator.histograms_
        old_curves = calibrator.curves_
        old_probas = calibrator.predict_proba(x)
        new_y = np.repeat(["a", "b", "c"], 20)
        calibrator.set_params(estimator=LogisticRegression().fit(x, new_y))

        # Reject calibration labels missing two estimator classes
        if failure == "labels":
            new_y = np.repeat("a", len(x))
            message = "Calibration labels must"
        # Fail after the first class histogram has already been built
        else:
            _fail_second_histogram(monkeypatch)
            message = "Histogram construction failed"
        with pytest.raises(ValueError, match=message):
            calibrator.fit(x, new_y)

        # Preserve the previous model's calibration and class mapping
        assert calibrator.fitted_estimator_ is old_estimator
        assert calibrator.histograms_ is old_histograms
        assert calibrator.curves_ is old_curves
        np.testing.assert_allclose(calibrator.predict_proba(x), old_probas)
        np.testing.assert_array_equal(calibrator.classes_, [0, 1, 2])

    @pytest.mark.parametrize("failure", ["labels", "histogram"])
    def test_failed_first_fit_remains_unfitted(self, monkeypatch, failure):
        # Start with a fitted base estimator but no calibration state
        x = np.arange(60).reshape(-1, 1)
        y = np.repeat(["a", "b", "c"], 20)
        calibrator = KhalibClassifier(LogisticRegression().fit(x, y))

        # Reject calibration labels missing two estimator classes
        if failure == "labels":
            y = np.repeat("a", len(x))
            message = "Calibration labels must"
        # Fail after the first class histogram has already been built
        else:
            _fail_second_histogram(monkeypatch)
            message = "Histogram construction failed"
        with pytest.raises(ValueError, match=message):
            calibrator.fit(x, y)

        # No partial fitted state is exposed after the failure
        with pytest.raises(NotFittedError):
            check_is_fitted(calibrator)
        with pytest.raises(NotFittedError):
            calibrator.predict_proba(x)
        with pytest.raises(NotFittedError):
            _ = calibrator.classes_
        assert not hasattr(calibrator, "curves_")

    @pytest.mark.parametrize("classes", [[10, 20], ["a", "b", "c"]])
    def test_predict_uses_calibrated_probabilities(self, classes):
        # Fit the calibrator with non-positional class labels
        x = np.arange(60).reshape(-1, 1)
        y = np.repeat(classes, 60 // len(classes))
        estimator = LogisticRegression().fit(x, y)
        calibrator = KhalibClassifier(estimator, method="khiops").fit(x, y)
        np.testing.assert_array_equal(calibrator.classes_, estimator.classes_)
        assert calibrator.classes_ is not estimator.classes_

        # Force calibration to favor the last class
        n_histograms = 1 if len(classes) == 2 else len(classes)
        calibrator.histograms_ = [
            Histogram(
                breakpoints=[0.0, 1.0],
                freqs=[1],
                target_freqs=[(0, 1) if k == n_histograms - 1 else (1, 0)],
                classes=[0, 1],
            )
            for k in range(n_histograms)
        ]

        # Check class mapping and sklearn accuracy interfaces
        expected = np.repeat(classes[-1], 3)
        assert estimator.predict(x[:3])[0] != expected[0]
        np.testing.assert_array_equal(calibrator.predict(x[:3]), expected)
        assert calibrator.score(x[:3], expected) == 1
        assert get_scorer("accuracy")(calibrator, x[:3], expected) == 1

    def test_predict_requires_fit(self):
        with pytest.raises(NotFittedError):
            KhalibClassifier().predict(np.array([[0.0]]))

    def test_classes_requires_fit(self):
        with pytest.raises(NotFittedError):
            _ = KhalibClassifier().classes_

    @pytest.mark.parametrize(
        "curves",
        [
            pytest.param(None, id="staircase"),
            pytest.param([(np.array([0.0]), np.array([0.0]))] * 3, id="linear"),
        ],
    )
    def test_multiclass_zero_calibrated_probabilities_fall_back(self, curves):
        # Prepare a fitted estimator and zero-positive calibration bins
        x = np.array([[0.0], [1.0], [2.0]])
        y = np.array([0, 1, 2])
        estimator = LogisticRegression().fit(x, y)
        x_test = np.array([[0.5], [1.5]])
        calibrator = KhalibClassifier()
        calibrator.fitted_estimator_ = estimator
        histogram = Histogram(
            breakpoints=[0.0, 1.0], freqs=[1], target_freqs=[(1, 0)], classes=[0, 1]
        )
        calibrator.histograms_ = [histogram] * 3
        calibrator.curves_ = curves

        # Check the warning and fallback probabilities
        with pytest.warns(UserWarning, match=r"samples \[0, 1\]"):
            probabilities = calibrator.predict_proba(x_test)
        np.testing.assert_allclose(probabilities, estimator.predict_proba(x_test))

    @pytest.mark.parametrize(
        "curves",
        [
            pytest.param(None, id="staircase"),
            pytest.param([(np.array([0.0]), np.array([0.0]))] * 3, id="linear"),
        ],
    )
    def test_multiclass_zero_calibration_requires_predict_proba(self, curves):
        # Prepare a decision-only estimator and zero-positive calibration bins
        x = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]])
        y = np.array([0, 0, 1, 1, 2, 2])
        estimator = SVC().fit(x, y)
        calibrator = KhalibClassifier()
        calibrator.fitted_estimator_ = estimator
        histogram = Histogram(
            breakpoints=[0.0, 1.0], freqs=[1], target_freqs=[(1, 0)], classes=[0, 1]
        )
        calibrator.histograms_ = [histogram] * 3
        calibrator.curves_ = curves

        # Reject decision scores as fallback probabilities
        with pytest.raises(ValueError, match="does not provide predict_proba"):
            calibrator.predict_proba(np.array([[-1.5], [1.5]]))

    @pytest.mark.filterwarnings("ignore:'force_all_finite' was renamed")
    # Notes:
    # - SVC does not have predict_proba
    # - MC LR OVR+normalization worsens the calibration
    @pytest.mark.parametrize(
        ("clf_factory", "train_clf", "class_mode", "expected_ece"),
        [
            (KhiopsClassifier, False, "binary", 0.005826),
            (KhiopsClassifier, True, "binary", 0.005826),
            (KhiopsClassifier, False, "multi_class", 0.017015),
            (KhiopsClassifier, True, "multi_class", 0.017015),
            (LogisticRegression, False, "binary", 0.009168),
            (LogisticRegression, True, "binary", 0.009168),
            (LogisticRegression, False, "multi_class", 0.103714),
            (LogisticRegression, True, "multi_class", 0.103714),
            (SVC, False, "binary", 0.006882),
            (SVC, True, "binary", 0.006882),
            (SVC, False, "multi_class", 0.052011),
            (SVC, True, "multi_class", 0.052011),
            (None, False, "binary", 0.005826),
            (None, False, "multi_class", 0.017015),
        ],
    )
    @pytest.mark.parametrize(
        ("train_mode", "train_size"),
        [pytest.param("slow", 10000, marks=pytest.mark.slow), ("fast", 1000)],
    )
    def test_calibrator(
        self,
        train_clf,
        train_mode,
        train_size,
        clf_factory,
        class_mode,
        expected_ece,
        clf_data,
    ):
        # Prepare fresh estimator state and reproducible train/calibration data
        clf = clf_factory() if clf_factory is not None else None
        x_train, x_calib, x_test, y_train, y_calib, y_test = clf_data(
            class_mode, train_mode
        )

        # Create the calibrated classifier
        train_calib_split_state = 2
        if train_clf:
            # Control the train/calib split: This is only for reproducibility of the
            # case where the classifier is fitted or None versos the pre-fitted case
            x_not_test = np.vstack([x_train, x_calib])
            y_not_test = np.hstack([y_train, y_calib])
            x_train, x_calib, y_train, y_calib = train_test_split(
                x_not_test,
                y_not_test,
                test_size=x_train.shape[0],
                random_state=train_calib_split_state,
            )

            # Fit the classifier and calibrator
            clf.fit(x_train, y_train)
            cclf = KhalibClassifier(clf, method="khiops")
            cclf.fit(x_calib, y_calib)
        else:
            cclf = KhalibClassifier(
                clf,
                train_size=train_size,
                random_state=train_calib_split_state,
                method="khiops",
            )
            cclf.fit(np.vstack([x_train, x_calib]), np.hstack([y_train, y_calib]))
        check_is_fitted(cclf)

        # We check the ECE only in "slow" mode because the train data is large enough
        # The "fast" mode is only to test the correct execution
        if train_mode == "slow":
            # Check the resulting ECE is in the nominal range
            y_scores_calib_test = cclf.predict_proba(x_test)
            ece = plugin_ece(
                y_scores_calib_test, y_test, multi_class_method="top-label"
            )
            assert ece == pytest.approx(expected_ece, rel=1e-2)


def _sample_level_linear_fit(scores, histogram, force_edges):
    """Fits linear calibration nodes with a dense per-sample interpolation basis."""
    # Place the nodes at the bin score means and, if forced, at the edges
    bin_indexes = histogram.vfind(scores)
    targets = np.asarray(histogram.target_probas)[bin_indexes, 1]
    _, inverse, counts = np.unique(bin_indexes, return_inverse=True, return_counts=True)
    nodes = np.bincount(inverse, weights=scores) / counts
    nodes = np.unique(np.r_[0.0, nodes, 1.0] if force_edges else nodes)

    # Build the basis with flat tails and solve the constrained least squares
    right = np.clip(np.searchsorted(nodes, scores, side="right"), 1, len(nodes) - 1)
    left = right - 1
    weights = np.clip((scores - nodes[left]) / (nodes[right] - nodes[left]), 0, 1)
    basis = np.zeros((len(scores), len(nodes)))
    np.add.at(basis, (np.arange(len(scores)), left), 1 - weights)
    np.add.at(basis, (np.arange(len(scores)), right), weights)
    bounds = [(0.0, 1.0)] * len(nodes)
    if force_edges:
        bounds[0], bounds[-1] = (0.0, 0.0), (1.0, 1.0)
    result = minimize(
        lambda q: np.mean((basis @ q - targets) ** 2),
        np.full(len(nodes), targets.mean()),
        method="SLSQP",
        bounds=bounds,
        constraints=[
            LinearConstraint(basis.mean(axis=0), targets.mean(), targets.mean())
        ],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    assert result.success, result.message
    return nodes, result.x


class TestCalibrateBinary:
    @pytest.mark.parametrize("method", ["invalid", False, True, None, ["khiops"]])
    def test_rejects_invalid_method(self, method):
        histogram = Histogram.from_data_and_breakpoints([0.1, 0.9], [0.0, 1.0], [0, 1])
        with pytest.raises(
            ValueError, match=r"method must be in \['khiops-linear', 'khiops'\]"
        ):
            calibrate_binary([0.1, 0.9], histogram, method=method)

    @pytest.mark.parametrize("parameter", ["only_positive", "force_edges"])
    @pytest.mark.parametrize("value", ["yes", 1, None])
    def test_rejects_nonboolean_options(self, parameter, value):
        histogram = Histogram.from_data_and_breakpoints([0.1, 0.9], [0.0, 1.0], [0, 1])
        with pytest.raises(TypeError, match=f"'{parameter}' must be a boolean"):
            calibrate_binary([0.1, 0.9], histogram, **{parameter: value})

    @pytest.mark.parametrize("method", ["khiops", "khiops-linear"])
    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("scores", [[], np.empty((0, 1))])
    def test_empty_scores_return_empty_probabilities(
        self, method, only_positive, scores
    ):
        histogram = Histogram.from_data_and_breakpoints([0.1, 0.9], [0.0, 1.0], [0, 1])
        probabilities = calibrate_binary(
            scores, histogram, only_positive=only_positive, method=method
        )
        assert probabilities.shape == ((0,) if only_positive else (0, 2))

    @pytest.mark.parametrize("method", ["khiops", "khiops-linear"])
    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("classes", [[], [0, 1]])
    def test_rejects_missing_target_statistics(self, method, only_positive, classes):
        histogram = Histogram(breakpoints=[0.0, 1.0], freqs=[2], classes=classes)
        with pytest.raises(ValueError, match="'histogram' must have target statistics"):
            calibrate_binary(
                [0.5], histogram, only_positive=only_positive, method=method
            )

    def test_linearize_rejects_missing_score_statistics(self):
        histogram = Histogram(
            breakpoints=[0.0, 1.0], freqs=[2], target_freqs=[(1, 1)], classes=[0, 1]
        )
        with pytest.raises(
            ValueError, match=r'must have score statistics.*use method="khiops"'
        ):
            calibrate_binary([0.5], histogram)
        np.testing.assert_array_equal(
            calibrate_binary([0.5], histogram, method="khiops"), [[0.5, 0.5]]
        )

    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("scores", [[np.nan], [0.1, np.nan, 0.9], [[np.nan]]])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_rejects_nan_scores(self, only_positive, scores, dtype):
        scores = np.array(scores, dtype=dtype)
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.5, 1.0], [0, 1]
        )
        with pytest.raises(ValueError, match="'y_scores' must not contain NaN"):
            calibrate_binary(scores, histogram, only_positive=only_positive)

    @pytest.mark.parametrize(
        ("method", "name"), [("khiops", "values"), ("khiops-linear", "y_scores")]
    )
    @pytest.mark.parametrize("value", [-np.inf, np.inf])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_rejects_infinite_scores(self, method, name, value, dtype):
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.5, 1.0], [0, 1]
        )
        scores = np.array([0.1, value], dtype=dtype)
        with pytest.raises(ValueError, match=f"'{name}' must not contain infinite"):
            calibrate_binary(scores, histogram, method=method)

    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("as_column", [False, True])
    def test_staircase_rejects_scores_in_empty_bins(self, only_positive, as_column):
        # Mix populated bins with two empty bins, including repeated hits
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.2, 0.4, 0.6, 1.0], [0, 1]
        )
        scores = np.array([0.1, 0.3, 0.5, 0.3, 0.9])
        if as_column:
            scores = scores[:, np.newaxis]
        with pytest.raises(
            ValueError,
            match=(
                r"Cannot calibrate scores in empty histogram bins: "
                r"sample indices \[1, 2, 3\], bin indices \[1, 2, 1\]\."
            ),
        ):
            calibrate_binary(
                scores, histogram, only_positive=only_positive, method="khiops"
            )

    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_staircase_allows_unused_empty_bins(self, only_positive, dtype):
        # Empty bins are harmless when no input score maps to them
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.2, 0.4, 0.6, 1.0], [0, 1]
        )
        scores = np.array([-0.5, -0.1, 0.2, 0.9, 1.1, 1.5], dtype=dtype)
        expected = (
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            if only_positive
            else [[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3
        )
        np.testing.assert_array_equal(
            calibrate_binary(
                scores, histogram, only_positive=only_positive, method="khiops"
            ),
            expected,
        )

    @pytest.mark.parametrize("dtype", [float, object])
    def test_linearize_interpolates_empty_bins_and_flat_tails(self, dtype):
        # Nodes at the bin means 0.1 and 0.9 fit the bin probabilities exactly
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.2, 0.4, 0.6, 1.0], [0, 1]
        )
        scores = np.array([-0.5, 0.1, 0.3, 0.5, 0.9, 1.5], dtype=dtype)
        probabilities = calibrate_binary(scores, histogram, force_edges=False)
        np.testing.assert_allclose(
            probabilities[:, 1], [0.0, 0.0, 0.25, 0.5, 1.0, 1.0], atol=1e-9
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    @pytest.mark.parametrize(
        ("force_edges", "expected"),
        [
            pytest.param(False, [0.5, 0.5, 0.5, 0.5], id="single-node"),
            pytest.param(True, [0.0, 0.25, 0.5, 1.0], id="forced-edges"),
        ],
    )
    def test_linearize_single_bin(self, force_edges, expected):
        # Pinned edges leave a single free node whose value preserves the mean
        histogram = Histogram.from_data_and_breakpoints([0.4, 0.6], [0.0, 1.0], [0, 1])
        np.testing.assert_allclose(
            calibrate_binary(
                [0.0, 0.25, 0.5, 1.0],
                histogram,
                only_positive=True,
                force_edges=force_edges,
            ),
            expected,
            atol=1e-9,
        )

    def test_linearize_defaults_to_forced_edges(self):
        histogram = Histogram.from_data_and_breakpoints([0.4, 0.6], [0.0, 1.0], [0, 1])
        np.testing.assert_allclose(
            calibrate_binary([0.0, 0.25, 0.5, 1.0], histogram, only_positive=True),
            [0.0, 0.25, 0.5, 1.0],
            atol=1e-9,
        )

    @pytest.mark.parametrize("method", ["khiops", "eq-freq", "eq-width"])
    @pytest.mark.parametrize("force_edges", [False, True])
    def test_linearize_matches_sample_level_fit(self, method, force_edges):
        # Fit noisy beta-distributed scores with heavy ties
        rng = np.random.default_rng(12345)
        scores = np.round(rng.beta(2.0, 5.0, size=1000), 2)
        y = (rng.uniform(size=scores.size) < scores).astype(int)
        histogram = Histogram.from_data(scores, y, method=method)
        probabilities = calibrate_binary(
            scores, histogram, only_positive=True, force_edges=force_edges
        )

        # Match the optimum of a dense sample-level least-squares solution
        node_scores, node_probas = _sample_level_linear_fit(
            scores, histogram, force_edges
        )
        targets = calibrate_binary(
            scores, histogram, only_positive=True, method="khiops"
        )
        loss = np.mean((probabilities - targets) ** 2)
        expected_loss = np.mean(
            (np.interp(scores, node_scores, node_probas) - targets) ** 2
        )
        assert loss == pytest.approx(expected_loss, rel=1e-6, abs=1e-12)
        assert probabilities.mean() == pytest.approx(y.mean(), rel=0, abs=1e-9)
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        if force_edges:
            np.testing.assert_allclose(
                calibrate_binary(
                    [0.0, 1.0], histogram, only_positive=True, force_edges=True
                ),
                [0.0, 1.0],
                atol=0,
            )

    def test_force_edges_rejects_scores_outside_unit_interval(self):
        histogram = Histogram.from_data_and_breakpoints(
            [-1.0, 0.5], [-1.0, 0.0, 1.0], [0, 1]
        )
        with pytest.raises(ValueError, match=r"requires scores in \[0, 1\]"):
            calibrate_binary([0.5], histogram, force_edges=True)

    @pytest.mark.parametrize(
        ("only_positive", "expected"),
        [
            (False, [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
            (True, [1.0, 0.5, 0.0]),
        ],
    )
    def test_force_edges_falls_back_when_positive_rate_is_unreachable(
        self, only_positive, expected
    ):
        # Only the pinned edge nodes remain, reaching a mean of 1/3, not 2/3
        histogram = Histogram.from_data_and_breakpoints(
            [0.0, 0.0, 1.0], [0.0, 0.5, 1.0], [1, 1, 0]
        )
        with pytest.warns(UserWarning, match="Falling back to force_edges=False"):
            actual = calibrate_binary(
                [0.0, 0.5, 1.0],
                histogram,
                force_edges=True,
                only_positive=only_positive,
            )
        np.testing.assert_allclose(actual, expected, atol=1e-9)

    def test_force_edges_optimizer_failure_retries_without_edges(self, monkeypatch):
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.5, 1.0], [0, 1]
        )
        original_minimize = khalib_main.minimize
        calls = []

        def fail_first_fit(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                return SimpleNamespace(success=False, message="test failure")
            return original_minimize(*args, **kwargs)

        monkeypatch.setattr(khalib_main, "minimize", fail_first_fit)
        with pytest.warns(UserWarning, match="Falling back to force_edges=False"):
            actual = calibrate_binary([0.25, 0.75], histogram)
        assert len(calls) == 2
        np.testing.assert_allclose(actual, [[0.8125, 0.1875], [0.1875, 0.8125]])

    @pytest.mark.parametrize("force_edges", [False, True])
    @pytest.mark.parametrize(
        ("only_positive", "expected"),
        [
            (False, [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
            (True, [0.0, 0.0, 1.0, 1.0]),
        ],
    )
    @pytest.mark.parametrize(
        "result",
        [
            pytest.param(
                SimpleNamespace(success=False, message="test failure"), id="failure"
            ),
            pytest.param(
                SimpleNamespace(success=True, x=np.array([2.0, 2.0])),
                id="invalid-solution",
            ),
        ],
    )
    def test_linear_optimizer_failure_falls_back_to_staircase(
        self, monkeypatch, force_edges, only_positive, expected, result
    ):
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.5, 1.0], [0, 1]
        )
        monkeypatch.setattr(khalib_main, "minimize", lambda *args, **kwargs: result)
        with pytest.warns(UserWarning, match="Falling back to") as recorded:
            actual = calibrate_binary(
                [0.1, 0.25, 0.75, 0.9],
                histogram,
                force_edges=force_edges,
                only_positive=only_positive,
            )
        messages = [str(warning.message) for warning in recorded]
        assert len(messages) == (2 if force_edges else 1)
        if force_edges:
            assert "Falling back to force_edges=False" in messages[0]
        assert 'Falling back to method="khiops"' in messages[-1]
        np.testing.assert_array_equal(actual, expected)

    def test_staircase_fallback_rejects_scores_in_empty_bins(self, monkeypatch):
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.9], [0.0, 0.2, 0.8, 1.0], [0, 1]
        )
        monkeypatch.setattr(
            khalib_main,
            "minimize",
            lambda *args, **kwargs: SimpleNamespace(
                success=False, message="test failure"
            ),
        )
        with (
            pytest.warns(UserWarning, match='Falling back to method="khiops"'),
            pytest.raises(ValueError, match="scores in empty histogram bins"),
        ):
            calibrate_binary([0.5], histogram, force_edges=False)

    @pytest.mark.parametrize("method", ["khiops", "khiops-linear"])
    @pytest.mark.parametrize("only_positive", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_vector_inputs(self, method, only_positive, as_list, dtype):
        # Compare lists and single-column inputs with vector calibration
        scores = np.array([0.1, 0.3, 0.9])
        histogram = Histogram.from_data_and_breakpoints(
            [0.1, 0.2, 0.8, 0.9], [0.0, 0.5, 1.0], [0, 1, 0, 1]
        )
        options = {"only_positive": only_positive, "method": method}
        expected = calibrate_binary(scores, histogram, **options)
        scores = scores.astype(dtype)
        scores = scores.tolist() if as_list else scores[:, np.newaxis]
        np.testing.assert_array_equal(
            calibrate_binary(scores, histogram, **options), expected
        )

    @pytest.mark.parametrize("scores", [np.array(0.5), np.ones((2, 2))])
    def test_invalid_score_shapes(self, scores):
        histogram = Histogram(
            breakpoints=[0.0, 1.0], freqs=[2], target_freqs=[(1, 1)], classes=[0, 1]
        )
        with pytest.raises(ValueError, match="y_scores must be 1-D"):
            calibrate_binary(scores, histogram)


class TestReliabilityDiagram:
    @pytest.fixture(name="forbid_plotting")
    def fixture_forbid_plotting(self, monkeypatch):
        def unexpected_plot(*args, **kwargs):
            pytest.fail("Input validation must precede plotting")

        monkeypatch.setattr(plt, "subplot_mosaic", unexpected_plot)

    @pytest.fixture(name="diagram_histograms")
    def fixture_diagram_histograms(self, monkeypatch):
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        labels = np.array([0, 0, 1, 1, 1, 1])
        supervised = Histogram.from_data_and_breakpoints(scores, [0, 0.5, 1], labels)
        density = Histogram.from_data_and_breakpoints(scores, [0, 0.5, 1])
        dirac = Histogram.from_data_and_breakpoints(scores, [0.09, 0.32, 0.68, 0.93])

        def build_histogram(x, y=None, use_finest=False):
            if y is not None:
                return supervised
            calls.append(use_finest)
            return dirac if use_dirac else density

        use_dirac = False
        calls = []

        def select_dirac(value):
            nonlocal use_dirac
            use_dirac = value

        monkeypatch.setattr(Histogram, "from_data", build_histogram)
        return scores, labels, supervised, select_dirac, calls

    @pytest.mark.parametrize(
        ("options", "expected_x", "force_edges", "expected_y", "expected_fits"),
        [
            pytest.param(
                {}, [0.0, 0.2, 0.8, 1.0], True, None, [False], id="default-linear"
            ),
            pytest.param(
                {"method": "khiops-linear", "force_edges": True},
                [0.0, 0.2, 0.8, 1.0],
                True,
                None,
                [False],
                id="explicit-forced-edges",
            ),
            pytest.param(
                {"force_edges": False},
                [0.0, 0.2, 0.8, 1.0],
                False,
                None,
                [False],
                id="flat-tails",
            ),
            pytest.param(
                {"method": "khiops"},
                [0.0, 0.5, 0.5, 1.0],
                None,
                [1 / 3, 1 / 3, 1.0, 1.0],
                [True, False],
                id="staircase",
            ),
            pytest.param(
                {"method": "khiops", "force_edges": False},
                [0.0, 0.5, 0.5, 1.0],
                None,
                [1 / 3, 1 / 3, 1.0, 1.0],
                [True, False],
                id="staircase-ignores-force-edges",
            ),
        ],
    )
    def test_plots_selected_calibration_curve(
        self,
        diagram_histograms,
        options,
        expected_x,
        force_edges,
        expected_y,
        expected_fits,
    ):
        scores, labels, histogram, _, calls = diagram_histograms
        figure, axes = build_reliability_diagram(scores, labels, **options)
        try:
            assert calls == expected_fits
            line = axes["reliability_diagram"].lines[0]
            np.testing.assert_allclose(line.get_xdata(), expected_x)
            if expected_y is None:
                expected_y = calibrate_binary(
                    expected_x, histogram, only_positive=True, force_edges=force_edges
                )
                if force_edges:
                    assert expected_y[0] == pytest.approx(0.0)
                    assert expected_y[-1] == pytest.approx(1.0)
                else:
                    assert expected_y[0] == pytest.approx(expected_y[1])
                    assert expected_y[-1] == pytest.approx(expected_y[-2])
            np.testing.assert_allclose(line.get_ydata(), expected_y)
            assert len(axes["reliability_diagram"].collections) == 1
            assert len(axes["score_distribution"].patches) == 2
        finally:
            plt.close(figure)

    @pytest.mark.parametrize(
        ("method", "force_edges"),
        [
            pytest.param("khiops-linear", True, id="linear-forced-edges"),
            pytest.param("khiops-linear", False, id="linear-flat-tails"),
            pytest.param("khiops", True, id="staircase"),
        ],
    )
    def test_dirac_points_use_selected_calibration(
        self, diagram_histograms, method, force_edges
    ):
        scores, labels, histogram, select_dirac, calls = diagram_histograms
        select_dirac(True)
        figure, axes = build_reliability_diagram(
            scores,
            labels,
            dirac_threshold=0.26,
            method=method,
            force_edges=force_edges,
        )
        try:
            assert calls == [method == "khiops"]
            points = axes["reliability_diagram"].collections[0].get_offsets()
            np.testing.assert_allclose(points[:, 0], [0.205, 0.805])
            expected = calibrate_binary(
                points[:, 0],
                histogram,
                only_positive=True,
                method=method,
                force_edges=force_edges,
            )
            np.testing.assert_allclose(points[:, 1], expected)
            if method == "khiops-linear":
                assert points[0, 1] != pytest.approx(1 / 3)
            assert len(axes["score_distribution"].texts) == 2
        finally:
            plt.close(figure)

    def test_constant_scores_plot_single_linear_calibration_point(self):
        figure, axes = build_reliability_diagram([0.5, 0.5], [0, 1])
        try:
            points = axes["reliability_diagram"].collections[0].get_offsets()
            np.testing.assert_allclose(points, [[0.5, 0.5]], atol=1e-6)
        finally:
            plt.close(figure)

    @pytest.mark.parametrize("method", ["invalid", None, 1, ["khiops"]])
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_invalid_method(self, method):
        with pytest.raises(ValueError, match="method must be in"):
            build_reliability_diagram([0.1, 0.9], [0, 1], method=method)

    @pytest.mark.parametrize("force_edges", [None, 1, "True"])
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_non_boolean_force_edges(self, force_edges):
        with pytest.raises(TypeError, match="'force_edges' must be a boolean"):
            build_reliability_diagram([0.1, 0.9], [0, 1], force_edges=force_edges)

    def test_closes_figure_when_linear_fit_fails(self, monkeypatch, diagram_histograms):
        scores, labels, _, _, _ = diagram_histograms
        previous_figures = set(plt.get_fignums())
        error = RuntimeError("Linear fit failed")

        def fail_fit(*args, **kwargs):
            raise error

        monkeypatch.setattr(khalib_main, "_fit_linear_curve", fail_fit)
        with pytest.raises(RuntimeError, match="Linear fit failed") as exc:
            build_reliability_diagram(scores, labels)
        assert exc.value is error
        assert set(plt.get_fignums()) == previous_figures

    @pytest.mark.parametrize("failure_call", [1, 2])
    def test_closes_figure_when_histogram_construction_fails(
        self, monkeypatch, failure_call, y_scores_fixtures, y_fixtures
    ):
        previous_figures = set(plt.get_fignums())
        build_histogram = Histogram.from_data
        error = RuntimeError("Histogram construction failed")
        calls = 0

        def fail_histogram(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == failure_call:
                raise error
            return build_histogram(*args, **kwargs)

        monkeypatch.setattr(Histogram, "from_data", fail_histogram)
        with pytest.raises(RuntimeError, match="Histogram construction failed") as exc:
            build_reliability_diagram(y_scores_fixtures["original"], y_fixtures["int"])

        assert exc.value is error
        assert calls == failure_call
        assert set(plt.get_fignums()) == previous_figures

    @pytest.mark.parametrize(
        ("target", "method", "score_fixture"),
        [
            (Figure, "suptitle", "original"),
            (Axes, "scatter", "constant"),
            (Axes, "bar", "original"),
        ],
    )
    def test_closes_figure_when_plotting_fails(
        self, monkeypatch, target, method, score_fixture, y_scores_fixtures, y_fixtures
    ):
        previous_figures = set(plt.get_fignums())
        error = RuntimeError("Plotting failed")

        def fail_plot(*args, **kwargs):
            raise error

        monkeypatch.setattr(target, method, fail_plot)
        with pytest.raises(RuntimeError, match="Plotting failed") as exc:
            build_reliability_diagram(
                y_scores_fixtures[score_fixture], y_fixtures["int"]
            )

        assert exc.value is error
        assert set(plt.get_fignums()) == previous_figures

    @pytest.mark.parametrize(
        "threshold", ["dirac_threshold", "log_plot_threshold", "min_density_bar_width"]
    )
    @pytest.mark.parametrize(
        "value", [0.0, np.inf, -np.inf, np.nan, 10**400, True, np.bool_(True)]
    )
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_invalid_plotting_thresholds(self, threshold, value):
        with pytest.raises(
            ValueError, match=f"'{threshold}' must be finite and positive"
        ):
            build_reliability_diagram([0.1, 0.9], [0, 1], **{threshold: value})

    @pytest.mark.parametrize(
        "threshold", ["dirac_threshold", "log_plot_threshold", "min_density_bar_width"]
    )
    @pytest.mark.parametrize("value", ["0.1", None, [0.1, 0.2]])
    def test_rejects_non_numeric_plotting_thresholds(self, threshold, value):
        with pytest.raises(TypeError, match=f"'{threshold}' must be a real number"):
            build_reliability_diagram([0.1, 0.9], [0, 1], **{threshold: value})

    @pytest.mark.parametrize(
        "scores", [[np.nan, 0.9], [[np.nan], [0.9]], [[np.nan, 0.1], [0.1, 0.9]]]
    )
    @pytest.mark.parametrize("dtype", [float, object])
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_nan_scores_before_plotting(self, scores, dtype):
        # Reject NaN even in the unused column before allocating a figure
        with pytest.raises(ValueError, match="'y_scores' must not contain NaN"):
            build_reliability_diagram(np.array(scores, dtype=dtype), [0, 1])

    @pytest.mark.parametrize("scores", [[-np.inf, 0.9], [[0.9, -np.inf], [0.1, 0.9]]])
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_infinite_scores_before_plotting(self, scores):
        with pytest.raises(ValueError, match="'y_scores' must not contain infinite"):
            build_reliability_diagram(scores, [0, 1])

    @pytest.mark.parametrize(
        "scores",
        [
            [-0.1, 0.9],
            [0.1, 1.1],
            [[1.1, 0.5], [0.1, 0.9]],
            [[0.9, 0.1], [0.1, -0.1]],
        ],
    )
    @pytest.mark.usefixtures("forbid_plotting")
    def test_rejects_scores_outside_unit_interval_before_plotting(self, scores):
        with pytest.raises(
            ValueError, match="'y_scores' must be in the range \\[0, 1\\]"
        ):
            build_reliability_diagram(scores, [0, 1])

    @pytest.mark.parametrize("labels", [[0, 0, 0], ["cat"] * 3, [0, 1, 2]])
    @pytest.mark.parametrize("as_column", [False, True])
    def test_rejects_nonbinary_targets_before_plotting(
        self, monkeypatch, labels, as_column
    ):
        # Invalid targets must not create figures or launch histogram construction
        def unexpected_work(*args, **kwargs):
            pytest.fail("Target validation must precede plotting and histograms")

        monkeypatch.setattr(plt, "subplot_mosaic", unexpected_work)
        monkeypatch.setattr(Histogram, "from_data", unexpected_work)
        y = np.array(labels)
        if as_column:
            y = y[:, np.newaxis]
        with pytest.raises(ValueError, match="exactly two distinct target labels"):
            build_reliability_diagram([0.1, 0.5, 0.9], y)

    @pytest.mark.parametrize(
        ("scores", "y"),
        [([0.1], [0, 1]), ([0.1, 0.9], [0]), ([[0.9, 0.1]], [0, 1])],
    )
    def test_rejects_mismatched_sample_counts(self, scores, y):
        with pytest.raises(ValueError, match="inconsistent numbers of samples"):
            build_reliability_diagram(scores, y)

    @pytest.mark.parametrize("score_fixture", ["original", "constant"])
    @pytest.mark.parametrize("n_columns", [1, 2])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_score_shapes_produce_same_diagram(
        self, score_fixture, n_columns, dtype, y_scores_fixtures, y_fixtures
    ):
        # Compare supported matrix inputs with positive-class scores
        scores = np.asarray(y_scores_fixtures[score_fixture])
        matrix = (
            scores[:, np.newaxis]
            if n_columns == 1
            else np.column_stack([1 - scores, scores])
        )
        figures = []
        try:
            for values, labels in (
                (scores, y_fixtures["int"].tolist()),
                (matrix.astype(dtype), np.asarray(y_fixtures["int"])[:, np.newaxis]),
            ):
                figure, _ = build_reliability_diagram(values, labels)
                figures.append(figure)
                assert plt.fignum_exists(figure.number)
                figure.canvas.draw()
            np.testing.assert_array_equal(
                np.asarray(figures[0].canvas.buffer_rgba()),
                np.asarray(figures[1].canvas.buffer_rgba()),
            )
        finally:
            for figure in figures:
                plt.close(figure)

    @pytest.mark.parametrize(
        "scores", [np.array(0.5), np.empty((2, 0)), np.ones((2, 3)), np.ones((2, 1, 1))]
    )
    def test_invalid_score_shapes(self, scores):
        with pytest.raises(ValueError, match="one or two columns"):
            build_reliability_diagram(scores, np.array([0, 1]))


class TestDiracHeuristic:
    @pytest.mark.parametrize(
        ("freqs", "expected"),
        [
            ([1, 0], [True, False]),
            ([0, 1], [False, True]),
            ([1, 1], [False, False]),
            ([0, 0, 1, 0, 0], [False, False, True, False, False]),
            ([1, 0, 0, 0, 1], [True, False, False, False, True]),
            ([1, 1, 0, 1, 1], [False, False, False, False, False]),
        ],
    )
    def test_only_populated_isolated_bins_are_diracs(self, freqs, expected):
        histogram = Histogram(
            breakpoints=[i * 1e-8 for i in range(len(freqs) + 1)], freqs=freqs
        )
        assert compute_dirac_indexes(histogram, 1e-6) == expected

    @pytest.mark.parametrize(
        ("width", "expected"), [(1e-8, True), (1e-6, False), (1e-4, False)]
    )
    def test_single_bin_width_threshold(self, width, expected):
        histogram = Histogram(breakpoints=[0.0, width], freqs=[1])
        assert compute_dirac_indexes(histogram, 1e-6) == [expected]

    def test_uniform(self):
        # The uniform distribution should have only one bin and no diracs
        rng = np.random.default_rng(seed=1234567)
        y_scores = rng.uniform(size=2000)
        uhist = Histogram.from_data(y_scores, use_finest=True)
        assert compute_dirac_indexes(uhist, 1e-06) == [False]

    def test_dirac(self):
        y_scores = np.array([0.2] * 250 + [0.5] * 250 + [0.9] * 500)
        y = np.array(
            [0] * 200 + [1] * 50 + [0] * 125 + [1] * 125 + [0] * 50 + [1] * 450
        )
        hist = Histogram.from_data(y_scores, y=y)
        y_scores_calib = calibrate_binary(
            y_scores, hist, only_positive=True, method="khiops"
        )
        uhist = Histogram.from_data(y_scores_calib, use_finest=True)
        assert compute_dirac_indexes(uhist, 1e-06) == [True, False, True, False, True]

    def test_beta(self):
        # A sufficiently large continuous distribution sample should have no diracs
        rng = np.random.default_rng(seed=1234567)
        y_scores = rng.beta(a=0.5, b=0.5, size=2000)
        uhist = Histogram.from_data(y_scores, use_finest=True)
        assert not all(compute_dirac_indexes(uhist, 1e-06))
