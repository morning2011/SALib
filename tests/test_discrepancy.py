import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import qmc

from SALib.sample import latin
from SALib.analyze import discrepancy
from SALib.test_functions import Ishigami


def _reference(problem, X, Y, method):
    """Reference discrepancy indices computed directly with scipy (O(n^2))."""
    D = problem["num_vars"]
    Yr = Y.reshape(-1, 1)
    bounds = np.asarray(problem["bounds"]).T
    Xs = qmc.scale(X, bounds[0], bounds[1], reverse=True)
    Ys = qmc.scale(Yr, np.min(Yr), np.max(Yr), reverse=True)
    raw = np.array(
        [
            qmc.discrepancy(np.concatenate([Xs[:, i, None], Ys], axis=1), method=method)
            for i in range(D)
        ]
    )
    return raw / raw.sum()


def test_discrepancy():
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi]] * 3,
    }
    X = latin.sample(problem, 1_000, seed=42)
    Y = Ishigami.evaluate(X)
    Si = discrepancy.analyze(problem, X, Y)

    assert_allclose(Si["s_discrepancy"], [0.33, 0.33, 0.33], atol=5e-3)


@pytest.mark.parametrize("method", ["WD", "CD", "MD", "L2-star"])
def test_discrepancy_matches_scipy(method):
    """All supported discrepancy measures match scipy to within 1e-9."""
    rng = np.random.default_rng(0)
    d = 4
    problem = {
        "num_vars": d,
        "names": [f"x{i}" for i in range(d)],
        "bounds": [[-2.0, 3.0]] * d,
    }
    X = rng.uniform(-2.0, 3.0, size=(500, d))
    Y = rng.normal(size=500)
    Si = discrepancy.analyze(problem, X, Y, method=method)
    expected = _reference(problem, X, Y, method)
    assert_allclose(Si["s_discrepancy"], expected, atol=1e-9)


def test_discrepancy_invalid_method():
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[0.0, 1.0]] * 2,
    }
    rng = np.random.default_rng(1)
    X = rng.random((50, 2))
    Y = rng.random(50)
    with pytest.raises(ValueError):
        discrepancy.analyze(problem, X, Y, method="nope")


def test_discrepancy_groups_report():
    """Grouped analyses produce one value and one name per group and print."""
    problem = {
        "num_vars": 4,
        "names": ["x1", "x2", "x3", "x4"],
        "bounds": [[-np.pi, np.pi]] * 4,
        "groups": ["g1", "g1", "g2", "g2"],
    }
    base_problem = {k: v for k, v in problem.items() if k != "groups"}
    X = latin.sample(base_problem, 2_000, seed=7)
    Y = Ishigami.evaluate(X[:, :3]) + 0.5 * X[:, 3]

    Si = discrepancy.analyze(problem, X, Y, print_to_console=True)

    assert list(Si["names"]) == ["g1", "g2"]
    assert Si["s_discrepancy"].shape == (2,)
    # The DataFrame index must match the (group) names; this used to raise a
    # ValueError because the result kept parameter names but group-length data.
    df = Si.to_df()
    assert list(df.index) == ["g1", "g2"]

    base = discrepancy.analyze(base_problem, X, Y)["s_discrepancy"]
    assert_allclose(Si["s_discrepancy"][0], np.mean(base[:2]))
    assert_allclose(Si["s_discrepancy"][1], np.mean(base[2:]))


def test_discrepancy_groups_three_groups():
    problem = {
        "num_vars": 4,
        "names": ["x1", "x2", "x3", "x4"],
        "bounds": [[0.0, 1.0]] * 4,
        "groups": ["a", "b", "a", "c"],
    }
    rng = np.random.default_rng(2)
    X = rng.random((300, 4))
    Y = rng.random(300)
    Si = discrepancy.analyze(problem, X, Y)
    assert list(Si["names"]) == ["a", "b", "c"]
    assert Si["s_discrepancy"].shape == (3,)
    Si.to_df()


def test_discrepancy_row_order_invariant():
    """Shuffling sample rows must not change the parameter importance."""
    problem = {
        "num_vars": 4,
        "names": ["x1", "x2", "x3", "x4"],
        "bounds": [[-np.pi, np.pi]] * 4,
    }
    X = latin.sample(problem, 3_000, seed=11)
    Y = Ishigami.evaluate(X[:, :3]) + 0.5 * X[:, 3]
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(Y))

    first = discrepancy.analyze(problem, X, Y)["s_discrepancy"]
    shuffled = discrepancy.analyze(problem, X[perm], Y[perm])["s_discrepancy"]
    assert_allclose(first, shuffled, atol=1e-12)
    assert np.array_equal(np.argsort(-first), np.argsort(-shuffled))


def test_discrepancy_physical_units_invariant():
    """Affine changes of input/output units must not change the importance."""
    d = 4
    rng = np.random.default_rng(4)
    unit_problem = {
        "num_vars": d,
        "names": [f"x{i}" for i in range(d)],
        "bounds": [[0.0, 1.0]] * d,
    }
    X_unit = latin.sample(unit_problem, 3_000, seed=11)
    X_orig = -np.pi + 2 * np.pi * X_unit
    Y_orig = Ishigami.evaluate(X_orig[:, :3]) + 0.5 * X_orig[:, 3]

    # Different physical units via a strictly increasing affine map per input.
    # Build the alternative data with qmc.scale (forward) so it is guaranteed
    # to lie inside the declared alternative bounds; reversing that map inside
    # analyze() must recover the same unit-cube coordinates and hence the same
    # parameter importance.
    alt_low = rng.uniform(-5.0, 0.0, size=d)
    alt_high = alt_low + rng.uniform(1.0, 8.0, size=d)
    X_alt = qmc.scale(X_unit, alt_low, alt_high)
    alt_problem = {
        "num_vars": d,
        "names": [f"x{i}" for i in range(d)],
        "bounds": np.column_stack((alt_low, alt_high)).tolist(),
    }

    original_problem = {
        "num_vars": d,
        "names": [f"x{i}" for i in range(d)],
        "bounds": [[-np.pi, np.pi]] * d,
    }
    # An affine (positive-slope) change of output units must also be irrelevant.
    original = discrepancy.analyze(original_problem, X_orig, Y_orig)["s_discrepancy"]
    rescaled = discrepancy.analyze(alt_problem, X_alt, 1000.0 * Y_orig + 7.0)[
        "s_discrepancy"
    ]
    assert_allclose(original, rescaled, atol=1e-12)
    assert np.array_equal(np.argsort(-original), np.argsort(-rescaled))


def test_discrepancy_ties_and_constants():
    """The O(n log n) kernels handle repeated/constant coordinates correctly."""
    rng = np.random.default_rng(5)
    cases = [
        (np.repeat([0.25, 0.75], 10), np.tile([0.2, 0.4, 0.6, 0.8, 0.9], 4)),
        (np.full(10, 0.4), rng.random(10)),
        (np.zeros(8), rng.random(8) + 0.1),
    ]
    for method in ("WD", "CD", "MD", "L2-star"):
        for x, y in cases:
            # data must lie inside the declared bounds
            xb = np.asarray([x.min(), x.max()], dtype=float)
            if xb[0] == xb[1]:
                xb = [xb[0] - 0.1, xb[1] + 0.1]
            problem = {
                "num_vars": 1,
                "names": ["x1"],
                "bounds": [xb],
            }
            Si = discrepancy.analyze(problem, x.reshape(-1, 1), y, method=method)
            expected = _reference(problem, x.reshape(-1, 1), y, method)
            assert_allclose(Si["s_discrepancy"], expected, atol=1e-9)
