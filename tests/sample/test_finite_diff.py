"""Tests for the DGSM finite-difference sampler.

Covers, in particular, finite differencing with non-uniform input
distributions: the relative perturbation must keep its meaning regardless of
distribution shape or scale, bounded distributions must stay inside their
support, and the base-point/perturbation layout must remain compatible with
``SALib.analyze.dgsm``.
"""
import numpy as np
import pytest

from SALib.sample import finite_diff, sobol_sequence
from SALib.util import scale_samples


DELTA = 0.01


def _legacy_sample(problem, N, delta=0.01, skip_values=1024):
    """Verbatim copy of the pre-fix sampler, used as a compatibility oracle."""
    D = problem["num_vars"]
    bounds = problem["bounds"]

    base_sequence = sobol_sequence.sample(N + skip_values, D)
    base_sequence = scale_samples(base_sequence, problem)

    dgsm_sequence = np.empty([N * (D + 1), D])
    index = 0
    for i in range(skip_values, N + skip_values):
        dgsm_sequence[index, :] = base_sequence[i, :]
        index += 1
        for j in range(D):
            temp = np.zeros(D)
            bnd_j = bounds[j]
            temp[j] = base_sequence[i, j] * delta
            dgsm_sequence[index, :] = base_sequence[i, :] + temp
            dgsm_sequence[index, j] = min(dgsm_sequence[index, j], bnd_j[1])
            dgsm_sequence[index, j] = max(dgsm_sequence[index, j], bnd_j[0])
            index += 1

    return dgsm_sequence


def _mixed_problem():
    return {
        "num_vars": 6,
        "names": ["unif", "norm", "truncnorm", "lognorm", "logunif", "weibull"],
        "bounds": [
            [0.0, 10.0],
            [0.0, 1.0],  # norm: mean 0, std 1 -> unbounded support
            [0.0, 5.0, 2.0, 1.0],  # truncnorm: lo, hi, mean, std
            [0.0, 0.5],  # lognorm -> support (0, inf)
            [1.0, 1000.0],  # logunif: bounded support
            [2.0, 3.0, 1.0],  # weibull: shape, scale, loc -> support [1, inf)
        ],
        "dists": ["unif", "norm", "truncnorm", "lognorm", "logunif", "weibull"],
    }


def test_uniform_default_preserves_legacy_samples():
    """Default (uniform-only) inputs must keep their previous meaning exactly."""
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[-np.pi, np.pi], [0.0, 1.0], [1e-3, 1e3]],
    }
    for N in (1, 7, 64):
        for delta in (0.001, 0.01, 0.1):
            expected = _legacy_sample(dict(problem), N, delta=delta)
            actual = finite_diff.sample(dict(problem), N, delta=delta)
            np.testing.assert_array_equal(actual, expected)


def test_explicit_uniform_preserves_legacy_samples():
    problem = {
        "num_vars": 2,
        "names": ["x1", "x2"],
        "bounds": [[-np.pi, np.pi], [0.0, 1.0]],
        "dists": ["unif", "unif"],
    }
    np.testing.assert_array_equal(
        finite_diff.sample(problem, 32, delta=0.01),
        _legacy_sample(dict(problem), 32, delta=0.01),
    )


def test_shape_and_block_layout():
    problem = _mixed_problem()
    D = problem["num_vars"]
    N = 64
    X = finite_diff.sample(problem, N, delta=DELTA, skip_values=1024)

    assert X.shape == (N * (D + 1), D)

    base = X[0::(D + 1)]
    for j in range(D):
        perturbed = X[(j + 1)::(D + 1)]
        # Each perturbation record changes only parameter j ...
        for k in range(D):
            if k != j:
                np.testing.assert_array_equal(perturbed[:, k], base[:, k])
        # ... and the base points line up one-to-one with their records.
        assert perturbed.shape[0] == N


def test_relative_step_is_distribution_independent():
    """Away from a finite support boundary, realized relative change == delta.

    The tolerance is far tighter than the required 1e-12 (floating-point
    rounding only).
    """
    problem = _mixed_problem()
    D = problem["num_vars"]
    N = 512
    X = finite_diff.sample(problem, N, delta=DELTA, skip_values=1024)
    base = X[0::(D + 1)]
    support_lo, support_hi = finite_diff._support_bounds(
        problem["bounds"], problem["dists"]
    )

    for j in range(D):
        xj = base[:, j]
        pj = X[(j + 1)::(D + 1), j]
        nonzero = xj != 0.0
        interior = nonzero & ~np.isclose(pj, support_hi[j]) & ~np.isclose(
            pj, support_lo[j]
        )
        assert interior.any(), f"parameter {j} has no interior points"
        realized = (pj[interior] - xj[interior]) / xj[interior]
        assert np.all(realized > 0.0)
        np.testing.assert_allclose(realized, DELTA, atol=1e-12, rtol=0.0)


def test_unbounded_distributions_are_not_clipped_to_parameters():
    """Regression: norm/lognorm were clipped to their mean/stdev parameters,
    collapsing small relative perturbations to a single value."""
    problem = {
        "num_vars": 2,
        "names": ["norm", "lognorm"],
        "bounds": [[0.0, 1.0], [0.0, 0.5]],
        "dists": ["norm", "lognorm"],
    }
    N = 1024
    X = finite_diff.sample(problem, N, delta=DELTA, skip_values=1024)
    base = X[0::3]

    norm_base, norm_pert = base[:, 0], X[1::3, 0]
    # Negative norm draws used to be snapped to the mean (0.0)...
    negative = norm_base < 0.0
    assert negative.any()
    assert not np.any(norm_pert[negative] == 0.0)
    # ...and large positive draws to mean + std (1.0).
    large = norm_base > 1.0
    assert large.any()
    assert not np.any(norm_pert[large] == 1.0)

    # Every interior perturbation differs and keeps the requested step.
    realized = (norm_pert - norm_base) / norm_base
    np.testing.assert_allclose(realized, DELTA, atol=1e-12, rtol=0.0)

    lognorm_base, lognorm_pert = base[:, 1], X[2::3, 1]
    assert np.all(lognorm_pert > lognorm_base)
    realized = (lognorm_pert - lognorm_base) / lognorm_base
    np.testing.assert_allclose(realized, DELTA, atol=1e-12, rtol=0.0)


def test_bounded_distributions_stay_within_support():
    problem = {
        "num_vars": 3,
        "names": ["truncnorm", "triang", "logunif"],
        "bounds": [
            [0.0, 1.0, 0.5, 0.2],
            [1.0, 2.0, 0.5],
            [10.0, 11.0],
        ],
        "dists": ["truncnorm", "triang", "logunif"],
    }
    D = problem["num_vars"]
    N = 4096
    X = finite_diff.sample(problem, N, delta=DELTA, skip_values=1024)
    base = X[0::(D + 1)]

    for j, (lo, hi) in enumerate([(0.0, 1.0), (1.0, 2.0), (10.0, 11.0)]):
        pj = X[(j + 1)::(D + 1), j]
        assert np.all(pj >= lo) and np.all(pj <= hi)

        # Points whose requested step crosses the upper support are clipped
        # exactly to the boundary instead of overshooting.
        crosses = base[:, j] * (1.0 + DELTA) > hi
        if crosses.any():
            np.testing.assert_array_equal(pj[crosses], hi)


def test_support_bounds_helper():
    bounds = [
        [0.0, 10.0],
        [0.0, 1.0],
        [0.0, 5.0, 2.0, 1.0],
        [0.0, 0.5],
        [1.0, 100.0],
        [2.0, 3.0, 1.0],
        [1.0, 3.0, 0.5],
        [3.0, 0.5],
    ]
    dists = ["unif", "norm", "truncnorm", "lognorm", "logunif",
             "weibull", "triang", "triang"]
    lo, hi = finite_diff._support_bounds(bounds, dists)

    np.testing.assert_array_equal(lo, [0.0, -np.inf, 0.0, -np.inf, 1.0, 1.0, 1.0, 0.0])
    np.testing.assert_array_equal(hi, [10.0, np.inf, 5.0, np.inf, 100.0, np.inf, 3.0, 3.0])

    # No dists entry: plain uniform bounds.
    lo2, hi2 = finite_diff._support_bounds([[-2.0, 4.0]], None)
    assert (lo2[0], hi2[0]) == (-2.0, 4.0)


def test_analyze_layout_compatibility():
    """The dgsm analyzer must consume the sampler output without zero steps."""
    from SALib.analyze import dgsm
    from SALib.test_functions import Ishigami

    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [
            [-np.pi, np.pi],
            [0.0, 1.0],
            [-np.pi, np.pi, 0.0, 1.0],
        ],
        "dists": ["unif", "norm", "truncnorm"],
    }
    N = 1024
    X = finite_diff.sample(problem, N, delta=0.001, seed=42)
    Y = Ishigami.evaluate(X)
    Si = dgsm.analyze(problem, X, Y, num_resamples=25, seed=1)

    assert len(Si["dgsm"]) == 3
    assert np.all(np.isfinite(Si["dgsm"]))
    assert np.all(Si["vi"] >= 0.0)

    D = 3
    for j in range(D):
        diffs = X[(j + 1)::(D + 1), j] - X[0::(D + 1), j]
        assert np.all(diffs != 0.0)


def test_seed_argument_accepted():
    problem = _mixed_problem()
    seeded = finite_diff.sample(problem, 16, seed=12345)
    rng = np.random.default_rng(12345)
    again = finite_diff.sample(problem, 16, seed=rng)
    assert seeded.shape == again.shape
