import numpy as np
import pytest

from SALib.util import read_param_file
from SALib import ProblemSpec
from SALib.test_functions import Ishigami
from SALib.analyze import pawn
from SALib.analyze.pawn import _conditioning_slices

SUMMARY_KEYS = ("minimum", "mean", "median", "maximum", "CV", "stdev")
TOL = 1e-12


def _empirical_ks(sample, reference):
    """KS statistic computed directly from the empirical CDFs."""
    n1, n2 = len(sample), len(reference)
    sample_sorted = np.sort(sample)
    reference_sorted = np.sort(reference)
    grid = np.concatenate([sample, reference])
    cdf1 = np.searchsorted(sample_sorted, grid, side="right") / n1
    cdf2 = np.searchsorted(reference_sorted, grid, side="right") / n2
    return np.max(np.abs(cdf1 - cdf2))


def _summarize(ks_values):
    mean = np.mean(ks_values)
    stdev = np.std(ks_values)
    cv = stdev / mean if mean > 0.0 else 0.0
    return np.array(
        [
            np.min(ks_values),
            mean,
            np.median(ks_values),
            np.max(ks_values),
            cv,
            stdev,
        ]
    )


@pytest.fixture
def tied_data():
    rng = np.random.default_rng(0)
    n = 300
    # Coarse input with many repeated observations at the slice boundaries
    x_tied = rng.integers(0, 5, size=n).astype(float)
    x_free = rng.uniform(size=n)
    X = np.column_stack([x_tied, x_free])
    Y = x_tied * 2.0 + rng.normal(scale=0.1, size=n)
    problem = {
        "num_vars": 2,
        "names": ["influential_tied", "uninfluent"],
        "bounds": [[0, 4], [0, 1]],
    }
    return problem, X, Y


def test_analyze_pawn():
    param_file = "src/SALib/test_functions/params/Ishigami_groups.txt"
    problem = read_param_file(param_file)
    sp = ProblemSpec(problem)
    sp.sample_sobol(512).evaluate(Ishigami.evaluate).analyze_pawn()


def test_single_conditioning_interval_is_zero():
    """With one interval the conditional CDF coincides with the full CDF."""
    rng = np.random.default_rng(42)
    n = 250
    X = rng.uniform(size=(n, 2))
    Y = X[:, 0] + 0.1 * rng.normal(size=n)
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0, 1], [0, 1]],
    }
    Si = pawn.analyze(problem, X, Y, S=1)
    for key in SUMMARY_KEYS:
        assert np.all(np.abs(Si[key]) <= TOL)


def test_constant_input_has_no_influence():
    """An input without distinguishable conditions must not create influence."""
    rng = np.random.default_rng(42)
    n = 250
    X = rng.uniform(size=(n, 2))
    X[:, 1] = 3.14159
    Y = X[:, 0] + 0.1 * rng.normal(size=n)
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0, 1], [0, 1]],
    }
    Si = pawn.analyze(problem, X, Y, S=10)
    for key in SUMMARY_KEYS:
        assert abs(Si[key][1]) <= TOL
    # The genuinely influential factor is still detected
    assert Si["median"][0] > 0.1


def test_slices_conserve_mass_and_never_split_ties(tied_data):
    problem, X, Y = tied_data
    n = X.shape[0]
    for S in (1, 2, 3, 5, 10, 20):
        for d in range(problem["num_vars"]):
            order, edges = _conditioning_slices(X[:, d], S)
            # Every slice is non-empty
            assert np.all(np.diff(edges) > 0)
            # Every observation appears in exactly one slice
            covered = np.concatenate(
                [order[edges[s] : edges[s + 1]] for s in range(edges.shape[0] - 1)]
            )
            assert sorted(covered.tolist()) == list(range(n))
            # Observations sharing a value are never separated by a boundary
            x_sorted = X[:, d][order]
            for edge in edges[1:-1]:
                assert x_sorted[edge - 1] != x_sorted[edge]


def test_distances_match_empirical_cdfs_within_tolerance(tied_data):
    problem, X, Y = tied_data
    for S in (1, 3, 10):
        Si = pawn.analyze(problem, X, Y, S=S)
        for d in range(problem["num_vars"]):
            order, edges = _conditioning_slices(X[:, d], S)
            y_sorted = Y[order]
            ks_values = np.array(
                [
                    _empirical_ks(y_sorted[edges[s] : edges[s + 1]], Y)
                    for s in range(edges.shape[0] - 1)
                ]
            )
            expected = _summarize(ks_values)
            got = np.array([Si[key][d] for key in SUMMARY_KEYS])
            assert np.allclose(got, expected, atol=TOL, rtol=0)


def test_results_invariant_to_row_order(tied_data):
    problem, X, Y = tied_data
    rng = np.random.default_rng(123)
    perm = rng.permutation(X.shape[0])
    for S in (1, 3, 10):
        Si_a = pawn.analyze(problem, X, Y, S=S)
        Si_b = pawn.analyze(problem, X[perm], Y[perm], S=S)
        for key in SUMMARY_KEYS:
            assert np.allclose(Si_a[key], Si_b[key], atol=TOL, rtol=0)


def test_influential_tied_factor_ranks_first(tied_data):
    """Repeated observations must not scramble the importance ranking."""
    problem, X, Y = tied_data
    Si = pawn.analyze(problem, X, Y, S=10)
    assert Si["median"][0] > Si["median"][1]
    assert Si["mean"][0] > Si["mean"][1]


def test_nans_ignored_but_valid_mass_conserved():
    rng = np.random.default_rng(5)
    n = 200
    X = rng.uniform(size=(n, 2))
    Y = X[:, 0] + rng.normal(size=n)
    X[::7, 0] = np.nan
    Y[3::11] = np.nan
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0, 1], [0, 1]],
    }
    Si = pawn.analyze(problem, X, Y, S=5)
    valid = ~(np.isnan(X[:, 0]) | np.isnan(Y))
    order, edges = _conditioning_slices(X[valid, 0], 5)
    covered = np.concatenate(
        [order[edges[s] : edges[s + 1]] for s in range(edges.shape[0] - 1)]
    )
    assert sorted(covered.tolist()) == list(range(valid.sum()))
    assert np.isfinite(Si["mean"]).all()

    # A column without any valid observation stays NaN rather than
    # producing fabricated influence
    X_all_nan = X.copy()
    X_all_nan[:, 1] = np.nan
    Si_nan = pawn.analyze(problem, X_all_nan, Y, S=5)
    for key in SUMMARY_KEYS:
        assert np.isnan(Si_nan[key][1])


def test_group_results_are_member_means_and_order_stable():
    rng = np.random.default_rng(9)
    n = 400
    X = rng.uniform(size=(n, 3))
    Y = X[:, 0] * 3 + X[:, 1] + rng.normal(scale=0.2, size=n)
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[0, 1], [0, 1], [0, 1]],
        "groups": ["G1", "G2", "G2"],
    }
    Si_grouped = pawn.analyze(problem, X, Y, S=8)
    Si_flat = pawn.analyze({**problem, "groups": None}, X, Y, S=8)

    assert list(Si_grouped["names"]) == ["G1", "G2"]
    for key in SUMMARY_KEYS:
        assert np.isclose(Si_grouped[key][0], Si_flat[key][0], atol=TOL)
        assert np.isclose(
            Si_grouped[key][1],
            np.mean([Si_flat[key][1], Si_flat[key][2]]),
            atol=TOL,
        )

    # Reordering the grouped parameters preserves each group's statistics
    problem_reordered = {
        "num_vars": 3,
        "names": ["x2", "x3", "x1"],
        "bounds": [[0, 1], [0, 1], [0, 1]],
        "groups": ["G2", "G2", "G1"],
    }
    Si_reordered = pawn.analyze(problem_reordered, X[:, [1, 2, 0]], Y, S=8)
    for key in SUMMARY_KEYS:
        g1_first = Si_grouped[key][list(Si_grouped["names"]).index("G1")]
        g1_second = Si_reordered[key][list(Si_reordered["names"]).index("G1")]
        assert np.isclose(g1_first, g1_second, atol=TOL)


def test_more_slices_than_observations():
    rng = np.random.default_rng(11)
    X = rng.uniform(size=(6, 2))
    Y = X[:, 0] + rng.normal(size=6)
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0, 1], [0, 1]],
    }
    Si = pawn.analyze(problem, X, Y, S=10)
    assert np.isfinite(Si["mean"]).all()


@pytest.mark.parametrize("bad_S", [0, -1, 2.5])
def test_invalid_slice_count_raises(bad_S):
    rng = np.random.default_rng(11)
    X = rng.uniform(size=(20, 2))
    Y = rng.normal(size=20)
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0, 1], [0, 1]],
    }
    with pytest.raises(ValueError):
        pawn.analyze(problem, X, Y, S=bad_S)
