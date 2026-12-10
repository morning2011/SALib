from typing import Dict

import numpy as np
from scipy.stats import ks_2samp

from . import common_args
from ..util import read_param_file, ResultDict, extract_group_names, _check_groups


def _conditioning_slices(x: np.ndarray, S: int):
    """Partition observations into at most ``S`` conditioning intervals.

    Observations are ranked and split into slices of (as near as possible)
    equal size. Unlike quantile thresholds applied with half-open value
    masks, the partition is built on positions so that:

    * every observation belongs to exactly one slice (no mass is lost at
      the maximum value and no observation is counted twice);
    * observations sharing the same value are never split across slices,
      meaning the number of distinct slices simply reduces when the input
      takes fewer distinct values than ``S``;
    * the partition depends only on the order statistics of ``x`` and is
      therefore invariant to row ordering.

    Parameters
    ----------
    x : numpy.array
        1-D array of input values (must not contain NaNs)
    S : int
        Requested number of conditioning intervals

    Returns
    -------
    order : numpy.ndarray
        Indices that sort ``x`` (stable sort)
    edges : numpy.ndarray
        Slice boundaries on the sorted positions. The observations of
        slice ``s`` are ``order[edges[s]:edges[s + 1]]`` and every slice is
        guaranteed to be non-empty.
    """
    n = x.shape[0]
    order = np.argsort(x, kind="stable")
    x_sorted = x[order]

    # Initial boundaries: slices as close to equal size as possible, with
    # the remainder distributed over the first slices.
    base, remainder = divmod(n, S)
    edges = np.empty(S + 1, dtype=int)
    edges[0] = 0
    edges[S] = n
    pos = 0
    for s in range(S):
        pos += base + (1 if s < remainder else 0)
        edges[s + 1] = pos

    # Snap each internal boundary to the next position where the value
    # actually changes so tied values are never split across slices.
    for s in range(1, S):
        e = edges[s]
        while 0 < e < n and x_sorted[e - 1] == x_sorted[e]:
            e += 1
        edges[s] = e

    # Snapping can collapse adjacent boundaries (or move one past another);
    # keep only the strictly increasing ones. Empty "slices" simply drop
    # out rather than producing undefined statistics.
    edges = np.unique(edges)
    return order, edges


def _pawn_factor(x: np.ndarray, y: np.ndarray, S: int) -> np.ndarray:
    """Compute the six PAWN summary statistics for a single factor.

    NaNs in either the input or output are ignored, but the mass of all
    *valid* observations is conserved across the conditioning slices.

    Returns an array of NaNs if no valid observations are available.
    """
    valid = ~(np.isnan(x) | np.isnan(y))
    if not valid.any():
        return np.full(6, np.nan)

    x_v = x[valid]
    y_v = y[valid]

    order, edges = _conditioning_slices(x_v, S)
    y_sorted = y_v[order]

    ks_values = np.empty(edges.shape[0] - 1)
    for s in range(ks_values.shape[0]):
        y_cond = y_sorted[edges[s] : edges[s + 1]]
        # The reference is the empirical distribution of all valid
        # observations, so a single conditioning interval coincides with
        # it exactly and yields a distance of zero.
        ks_values[s] = ks_2samp(y_cond, y_v).statistic

    mean = np.mean(ks_values)
    stdev = np.std(ks_values)
    # The coefficient of variation is undefined when the mean is zero
    # (e.g. an input that offers no distinguishable conditions); report
    # zero rather than a spurious NaN or division error.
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


def analyze(
    problem: Dict,
    X: np.ndarray,
    Y: np.ndarray,
    S: int = 10,
    print_to_console: bool = False,
    seed: int = None,
):
    """Performs PAWN sensitivity analysis.

    The PAWN method [1] is a moment-independent approach to Global Sensitivity
    Analysis (GSA). It is described as producing robust results at relatively
    low sample sizes (see [2]) for the purpose of factor ranking and screening.

    The distribution of model outputs is examined rather than
    their variation as is typical in other common GSA approaches. The PAWN
    method further distinguishes itself from other moment-independent
    approaches by characterizing outputs by their cumulative distribution
    function (CDF) as opposed to their probability distribution function.
    As the CDF for a given random variable is typically normally distributed,
    PAWN can be more appropriately applied when outputs are highly-skewed or
    multi-modal, for which variance-based methods may produce unreliable
    results.

    PAWN characterizes the relationship between inputs and outputs by
    quantifying the variation in the output distributions after conditioning
    an input. A factor is deemed non-influential if distributions coincide at
    all ``S`` conditioning intervals. The Kolmogorov-Smirnov statistic is used
    as a measure of distance between the distributions.

    This implementation reports the PAWN index at the min, mean, median, and
    max across the slides/conditioning intervals as well as the coefficient of
    variation (``CV``) and standard deviation (``stdev``). The median value is the
    typically reported value. As the ``CV`` is (standard deviation / mean), it
    indicates the level of variability across the slides, with values closer to zero
    indicating lower variation.


    Notes
    -----
    Compatible with:
        all samplers

    This implementation ignores all NaNs.

    Conditioning intervals are formed by ranking the observations and
    splitting them into (as near as possible) equally sized slices. Every
    valid observation is assigned to exactly one slice, observations with
    equal input values are never split across slices, and the result is
    invariant to the ordering of the input rows. When an input takes fewer
    distinct values than ``S`` (including a constant input, or ``S=1``),
    the number of distinguishable intervals is reduced accordingly and no
    spurious influence is reported.

    When applied to grouped factors, the analysis is conducted on each factor
    individually, and the mean of their results are reported.


    Examples
    --------
        >>> X = latin.sample(problem, 1000)
        >>> Y = Ishigami.evaluate(X)
        >>> Si = pawn.analyze(problem, X, Y, S=10, print_to_console=False)


    Parameters
    ----------
    problem : dict
        The problem definition
    X : numpy.array
        A NumPy array containing the model inputs
    Y : numpy.array
        A NumPy array containing the model outputs
    S : int
        Number of slides; the conditioning intervals (default 10)
    print_to_console : bool
        Print results directly to console (default False)
    seed : int
        Seed value to ensure deterministic results


    References
    ----------
    1. Pianosi, F., Wagener, T., 2015.
           A simple and efficient method for global sensitivity analysis
           based on cumulative distribution functions.
           Environmental Modelling & Software 67, 1-11.
           https://doi.org/10.1016/j.envsoft.2015.01.004

    2. Pianosi, F., Wagener, T., 2018.
           Distribution-based sensitivity analysis from a generic input-output sample.
           Environmental Modelling & Software 108, 197-207.
           https://doi.org/10.1016/j.envsoft.2018.07.019

    3. Baroni, G., Francke, T., 2020.
           An effective strategy for combining variance- and
           distribution-based global sensitivity analysis.
           Environmental Modelling & Software 134, 104851.
           https://doi.org/10.1016/j.envsoft.2020.104851

    4. Baroni, G., Francke, T., 2020.
           GSA-cvd
           Combining variance- and distribution-based global sensitivity analysis
           https://github.com/baronig/GSA-cvd
    """
    if seed:
        np.random.seed(seed)

    if not isinstance(S, (int, np.integer)) or S < 1:
        raise ValueError("Number of conditioning intervals `S` must be an integer >= 1")

    D = problem["num_vars"]
    var_names, _ = extract_group_names(problem)

    Y = np.asarray(Y)

    results = np.full((D, 6), np.nan)
    for d_i in range(D):
        results[d_i, :] = _pawn_factor(np.asarray(X[:, d_i]), Y, S)

    groups = _check_groups(problem)
    if groups:
        unique_grps, n_groups = extract_group_names(problem)
        tmp = np.full((n_groups, results.shape[1]), np.nan)

        # Take the mean of effects from parameters that are grouped together
        unique_grps = np.array(unique_grps)
        grps = np.array(groups)
        for grp_id, grp in enumerate(unique_grps):
            tmp[grp_id, :] = np.mean(results[grps == grp, :], axis=0)

        results = tmp
        tmp = None

    Si = ResultDict(
        [
            ("minimum", results[:, 0]),
            ("mean", results[:, 1]),
            ("median", results[:, 2]),
            ("maximum", results[:, 3]),
            ("CV", results[:, 4]),
            ("stdev", results[:, 5]),
        ]
    )
    Si["names"] = var_names

    if print_to_console:
        print(Si.to_df())

    return Si


def cli_parse(parser):
    parser.add_argument(
        "-X", "--model-input-file", type=str, required=True, help="Model input file"
    )

    parser.add_argument(
        "-S", "--slices", type=int, required=False, help="Number of slices to take"
    )
    return parser


def cli_action(args):
    problem = read_param_file(args.paramfile)
    X = np.loadtxt(args.model_input_file, delimiter=args.delimiter)
    Y = np.loadtxt(
        args.model_output_file, delimiter=args.delimiter, usecols=(args.column,)
    )
    analyze(problem, X, Y, S=args.slices, print_to_console=True, seed=args.seed)


if __name__ == "__main__":
    common_args.run_cli(cli_parse, cli_action)
