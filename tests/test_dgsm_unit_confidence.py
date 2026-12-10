"""Regression tests for DGSM confidence units.

The DGSM point index ``dgsm`` is dimensionless: the mean squared derivative
``vi`` (units ``output**2 / input**2``) is multiplied by the squared input
span and divided by the variance of the base output (units ``output**2``).

The confidence half-width ``dgsm_conf`` must be derived from bootstrap
replicates of that same *complete* dimensionless estimator (recomputing the
output variance denominator per resample).  Consequently both ``dgsm`` and
``dgsm_conf`` are invariant to affine changes of the model output units
(translation and non-zero scaling), whereas the dimensionful derivative
statistics ``vi`` and ``vi_std`` keep scaling with the output units.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import norm

from SALib.analyze import dgsm
from SALib.sample import finite_diff
from SALib.test_functions import Ishigami
from SALib.util import read_param_file


ISHIGAMI_PARAM_FILE = "src/SALib/test_functions/params/Ishigami.txt"


@pytest.fixture(scope="module")
def ishigami_dgsm_data():
    problem = read_param_file(ISHIGAMI_PARAM_FILE)
    X = finite_diff.sample(problem, 400, delta=0.001)
    Y = Ishigami.evaluate(X)
    return problem, X, Y


@pytest.mark.parametrize(
    "scale, shift",
    [
        (1.0, 0.0),  # unchanged
        (10.0, 0.0),  # pure non-zero scale
        (1.0, 273.15),  # pure translation (e.g. C -> K offset)
        (10.0, 100.0),  # combined scale and translation
        (1000.0, 0.0),  # large scale (unit conversion)
        (-2.0, 50.0),  # sign flip plus translation
    ],
)
def test_dgsm_point_and_conf_invariant_to_output_units(
    ishigami_dgsm_data, scale, shift
):
    problem, X, Y = ishigami_dgsm_data
    seed = 20240607
    num_resamples = 300

    original = dgsm.analyze(
        problem, X, Y, num_resamples=num_resamples, conf_level=0.95, seed=seed
    )
    converted = dgsm.analyze(
        problem,
        X,
        Y * scale + shift,
        num_resamples=num_resamples,
        conf_level=0.95,
        seed=seed,
    )

    assert_allclose(converted["dgsm"], original["dgsm"], atol=1e-9, rtol=0.0)
    assert_allclose(
        converted["dgsm_conf"], original["dgsm_conf"], atol=1e-9, rtol=0.0
    )


def test_dgsm_dimensionful_stats_follow_output_units(ishigami_dgsm_data):
    problem, X, Y = ishigami_dgsm_data
    seed = 11
    num_resamples = 50
    scale, shift = 7.0, 3.0

    original = dgsm.analyze(
        problem, X, Y, num_resamples=num_resamples, seed=seed
    )
    scaled = dgsm.analyze(
        problem,
        X,
        Y * scale + shift,
        num_resamples=num_resamples,
        seed=seed,
    )
    shifted = dgsm.analyze(
        problem, X, Y + 123.45, num_resamples=num_resamples, seed=seed
    )

    # vi / vi_std are squared-derivative statistics: they scale by scale**2
    # and are invariant to an additive translation of the output.
    assert_allclose(scaled["vi"], original["vi"] * scale**2, rtol=1e-10)
    assert_allclose(
        scaled["vi_std"], original["vi_std"] * scale**2, rtol=1e-10
    )
    assert_allclose(shifted["vi"], original["vi"], rtol=1e-9)
    assert_allclose(shifted["vi_std"], original["vi_std"], rtol=1e-9)


def test_dgsm_conf_is_bootstrap_of_the_complete_estimator():
    # Synthetic single-parameter model with an explicit DGSM sample layout:
    # rows alternate base point and one finite-difference perturbation.
    n = 200
    x = np.linspace(0.05, 0.95, n)
    h = 1e-3
    base_y = 3.0 * x + 2.0 * x**2
    perturbed_y = 3.0 * (x + h) + 2.0 * (x + h) ** 2

    X = np.empty((2 * n, 1))
    X[0::2, 0] = x
    X[1::2, 0] = x + h
    Y = np.empty(2 * n)
    Y[0::2] = base_y
    Y[1::2] = perturbed_y

    base = Y[0::2]
    perturbed = Y[1::2]
    x_delta = np.full(n, h)
    bounds = [0.0, 1.0]
    num_resamples = 400
    conf_level = 0.95

    np.random.seed(99)
    point, conf = dgsm.calc_dgsm(
        base, perturbed, x_delta, bounds, num_resamples, conf_level
    )

    # Independent reference bootstrap of the complete dimensionless index,
    # reproducing the same legacy-RNG resample indices.
    np.random.seed(99)
    resample_idx = np.random.randint(n, size=(num_resamples, n))
    bootstrap_index = np.empty(num_resamples)
    for i, idx in enumerate(resample_idx):
        vi_i = np.mean(((perturbed[idx] - base[idx]) / x_delta[idx]) ** 2)
        variance_i = np.var(base[idx])
        bootstrap_index[i] = vi_i / (variance_i * np.pi**2)

    z_score = norm.ppf(0.5 + conf_level / 2.0)
    expected_conf = z_score * bootstrap_index.std(ddof=1)
    expected_point = (
        np.mean(((perturbed - base) / x_delta) ** 2)
        / (np.var(base) * np.pi**2)
    )

    assert_allclose(point, expected_point, rtol=1e-14)
    assert_allclose(conf, expected_conf, rtol=1e-12)
    # The band is on the dimensionless scale of the index itself.
    assert 0.0 < conf < point


def test_dgsm_result_table_contract(ishigami_dgsm_data):
    problem, X, Y = ishigami_dgsm_data
    Si = dgsm.analyze(problem, X, Y, num_resamples=50, seed=3)
    df = Si.to_df()

    assert list(df.columns) == ["vi", "vi_std", "dgsm", "dgsm_conf"]
    assert list(df.index) == problem["names"]
    for key in ("vi", "vi_std", "dgsm", "dgsm_conf"):
        values = np.asarray(Si[key])
        assert values.shape == (problem["num_vars"],)
        assert np.all(np.isfinite(values))
