from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from . import common_args
from . import sobol_sequence
from ..util import scale_samples, read_param_file, handle_seed


def _support_bounds(
    bounds: List, dists: Optional[List[str]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the physical-space support of each parameter's distribution.

    Parameters are clipped to these bounds after finite differencing so that
    the perturbed values stay inside the distribution's support.

    Distributions without a finite range (``norm`` and ``lognorm``) return
    infinite bounds, so finite perturbations of such inputs are never clipped.

    Parameters
    ----------
    bounds : list
        Problem specification ``bounds`` entry.
    dists : list of str or None
        Problem specification ``dists`` entry (``None`` means every parameter
        is uniformly distributed).

    Returns
    -------
    lower : np.ndarray
    upper : np.ndarray
    """
    D = len(bounds)
    lower = np.empty(D)
    upper = np.empty(D)

    if dists is None:
        for j, bnd in enumerate(bounds):
            lower[j], upper[j] = bnd[0], bnd[1]
        return lower, upper

    for j, (bnd, dist) in enumerate(zip(bounds, dists)):
        if dist in ("unif", "logunif"):
            lower[j], upper[j] = bnd[0], bnd[1]
        elif dist == "triang":
            # Three-value form: [start, end, peak]; legacy two-value form
            # assumes a start of zero.
            if len(bnd) == 3:
                lower[j], upper[j] = bnd[0], bnd[1]
            else:
                lower[j], upper[j] = 0.0, bnd[0]
        elif dist == "truncnorm":
            # [lower bound, upper bound, mean, stdev]
            lower[j], upper[j] = bnd[0], bnd[1]
        elif dist == "weibull":
            # [shape, scale] or [shape, scale, location]
            loc = bnd[2] if len(bnd) == 3 else 0.0
            lower[j], upper[j] = loc, np.inf
        elif dist in ("norm", "lognorm"):
            # No finite support: relative perturbations must not be clipped.
            lower[j], upper[j] = -np.inf, np.inf
        else:  # pragma: no cover - distribution validity checked at scaling
            lower[j], upper[j] = bnd[0], bnd[1]

    return lower, upper


def sample(
    problem: Dict,
    N: int,
    delta: float = 0.01,
    seed: Optional[Union[int, np.random.Generator]] = None,
    skip_values: int = 1024,
) -> np.ndarray:
    """
    Generate matrix of samples for Derivative-based Global Sensitivity Measure (DGSM).

    Start from a QMC (Sobol') sequence and finite difference with delta % steps

    Each base point is followed by one perturbed record per parameter, giving
    ``N * (D + 1)`` rows in total.  In a perturbed record only the perturbed
    parameter changes; every other parameter keeps the base-point value.

    The finite difference step is a *relative* step in physical-input space:
    parameter ``j`` of a base point ``x`` is perturbed to ``x_j * (1 + delta)``.
    Because the step is defined relative to the input value itself, its meaning
    does not depend on the shape or scale of the parameter's distribution.
    Perturbed values are clipped only when they would leave the distribution's
    support (bounded distributions such as ``unif`` or ``truncnorm``);
    distributions without a finite range (``norm``, ``lognorm``) are never
    clipped, so away from a finite support boundary the realized relative change
    equals ``delta`` up to floating-point rounding.

    Parameters
    ----------
    problem : dict
        SALib problem specification
    N : int
        Number of samples
    delta : float
        Finite difference step size (relative, e.g. 0.01 = 1%)
    seed : {None, int, `numpy.random.Generator`}, optional
        If `seed` is None the `numpy.random.Generator` generator is used.
        If `seed` is an int, a new ``Generator`` instance is used,
        seeded with `seed`.
        If `seed` is already a ``Generator`` instance then that instance is
        used. Default is None.
    skip_values : int
        How many values of the Sobol sequence to skip

    Returns
    -------
    np.array : DGSM sequence

    References
    ----------
    1. Sobol', I.M., Kucherenko, S., 2009.
       Derivative based global sensitivity measures and their link with
       global sensitivity indices.
       Mathematics and Computers in Simulation 79, 3009-3017.
       https://doi.org/10.1016/j.matcom.2009.01.023

    2. Sobol', I.M., Kucherenko, S., 2010.
       Derivative based global sensitivity measures.
       Procedia - Social and Behavioral Sciences 2, 7745-7746.
       https://doi.org/10.1016/j.sbspro.2010.05.208
    """
    rng = handle_seed(seed)  # noqa

    D = problem["num_vars"]
    bounds = problem["bounds"]
    dists = problem.get("dists")
    support_lo, support_hi = _support_bounds(bounds, dists)

    # Create base sequence - could be any type of sampling
    base_sequence = sobol_sequence.sample(N + skip_values, D)

    # scale before finite differencing
    base_sequence = scale_samples(base_sequence, problem)

    dgsm_sequence = np.empty([N * (D + 1), D])

    index = 0
    for i in range(skip_values, N + skip_values):
        # Copy the initial point
        dgsm_sequence[index, :] = base_sequence[i, :]

        index += 1
        for j in range(D):
            temp = np.zeros(D)
            temp[j] = base_sequence[i, j] * delta
            dgsm_sequence[index, :] = base_sequence[i, :] + temp
            dgsm_sequence[index, j] = min(dgsm_sequence[index, j], support_hi[j])
            dgsm_sequence[index, j] = max(dgsm_sequence[index, j], support_lo[j])
            index += 1

    return dgsm_sequence


def cli_parse(parser):
    """Add method specific options to CLI parser.

    Parameters
    ----------
    parser : argparse object

    Returns
    -------
    Updated argparse object
    """
    parser.add_argument(
        "-d",
        "--delta",
        type=float,
        required=False,
        default=0.01,
        help="Finite difference step size (relative, e.g. 0.01 = 1%)",
    )
    return parser


def cli_action(args):
    """Run sampling method

    Parameters
    ----------
    args : argparse namespace
    """
    problem = read_param_file(args.paramfile)
    param_values = sample(problem, args.samples, args.delta, seed=args.seed)
    np.savetxt(
        args.output,
        param_values,
        delimiter=args.delimiter,
        fmt="%." + str(args.precision) + "e",
    )


if __name__ == "__main__":
    common_args.run_cli(cli_parse, cli_action)
