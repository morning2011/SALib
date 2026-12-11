from typing import Dict

import numpy as np
from scipy.stats import qmc

from SALib.analyze import common_args
from SALib.util import read_param_file, ResultDict, _check_groups, extract_group_names

# Discrepancy methods whose 2D pair structure can be evaluated in O(n log n).
# Every projection passed to :func:`analyze` is two dimensional (one input and the
# output), so the pairwise kernels below are specialised for ``d == 2`` and share
# the output coordinate between all inputs.
_METHODS = ("WD", "CD", "MD", "L2-star")


def analyze(
    problem: Dict,
    X: np.ndarray,
    Y: np.ndarray,
    method: str = "WD",
    print_to_console: bool = False,
    seed: int = None,
):
    """Discrepancy indices.

    Parameters
    ----------
    problem : dict
        The problem definition
    X, Y : numpy.ndarray
        An array of model inputs and outputs.
    method : {"WD", "CD", "MD", "L2-star"}
        Type of discrepancy. Refer to `scipy.stats.qmc.discrepancy` for more
        details. Default is "WD".
    print_to_console : bool, optional
        Print results directly to console (default False)
    seed : int, optional
        Seed value to ensure deterministic results
        Unused, but defined to maintain compatibility with other functions.

    Notes
    -----
    Compatible with:
        all samplers

    Based on 2D sub projections of ``[Xi,Y]``, the discrepancy of each sample
    is calculated which gives a value for all ``Xi``. This information is used
    as a measure of sensitivity.

    Discrepancy analysis is very fast and is visually explainable. Considering
    two variables ``X1`` and ``X2``, ``X1`` is more influential than ``X2``
    when the scatterplot of ``X1`` against ``Y`` displays a more discernible
    shape than the scatterplot of ``X2`` against ``Y``.

    For the method to work properly, the input parameter space need to be
    uniformly covered as the quality of the measure depends on the value of
    the discrepancy. Taking a 2D sub projection, if the distribution of sample
    along ``Xi`` is not uniform, it will have an impact on the discrepancy,
    the value will increase, i.e. the importance of this parameter would be
    inflated.

    The numerical result is identical (within floating point precision) to
    calling ``scipy.stats.qmc.discrepancy`` on every 2D projection, but the
    pairwise sums are evaluated in :math:`O(n \\log n)` time instead of
    :math:`O(n^2)` using sorting and Fenwick prefix sums.

    References
    ----------
    1. A. Puy, P.T. Roy and A. Saltelli. 2023. Discrepancy measures for
    sensitivity analysis. https://arxiv.org/abs/2206.13470

    2. A. Saltelli, M. Ratto, T. Andres, F. Campolongo, J. Cariboni, D. Gatelli,
    M. Saisana, and S. Tarantola. 2008.
    Global Sensitivity Analysis: The Primer.
    Wiley, West Sussex, U.K.
    https://dx.doi.org/10.1002/9780470725184
    Accessible at:
    http://www.andreasaltelli.eu/file/repository/Primer_Corrected_2022.pdf

    Examples
    --------

        >>> import numpy as np
        >>> from SALib.sample import latin
        >>> from SALib.analyze import discrepancy
        >>> from SALib.test_functions import Ishigami

        >>> problem = {
        ...   'num_vars': 3,
        ...   'names': ['x1', 'x2', 'x3'],
        ...   'bounds': [[-np.pi, np.pi]]*3
        ... }
        >>> X = latin.sample(problem, 1000)
        >>> Y = Ishigami.evaluate(X)
        >>> Si = discrepancy.analyze(problem, X, Y, print_to_console=True)
    """
    if method not in _METHODS:
        raise ValueError(
            f"{method!r} is not a valid method. It must be one of {list(_METHODS)!r}"
        )

    D = problem["num_vars"]
    groups = _check_groups(problem)
    Y = Y.reshape(-1, 1)

    bounds = np.asarray(problem["bounds"]).T
    X = qmc.scale(sample=X, l_bounds=bounds[0], u_bounds=bounds[1], reverse=True)

    Y = qmc.scale(sample=Y, l_bounds=np.min(Y), u_bounds=np.max(Y), reverse=True)
    y = Y.ravel()

    discrepancy_fn = _DISCREPANCY_FNS[method]
    s_discrepancy = np.array([discrepancy_fn(np.asarray(X[:, i]), y) for i in range(D)])

    s_discrepancy = s_discrepancy / np.sum(s_discrepancy)

    if groups:
        group_names, n_groups = extract_group_names(problem)
        group_array = np.asarray(groups)
        grouped = np.empty(n_groups, dtype=float)
        for grp_id, grp in enumerate(group_names):
            mask = group_array == grp
            grouped[grp_id] = np.mean(s_discrepancy[mask])
        s_discrepancy = grouped
        names = list(group_names)
    else:
        names = list(problem["names"])

    Si = ResultDict()
    Si["s_discrepancy"] = s_discrepancy
    Si["names"] = names

    if print_to_console:
        print(Si.to_df())

    return Si


# ---------------------------------------------------------------------------
# O(n log n) discrepancy kernels for two-dimensional samples ``(x, y)``.
#
# The formulas mirror the Cython implementation behind
# ``scipy.stats.qmc.discrepancy`` exactly. Each discrepancy is a constant plus
# a single-point term (a product over the two coordinates) and a pairwise term
# (a product of one-dimensional pair kernels). The quadratic/absolute pair
# kernels are decomposed into low-rank polynomial dot products (evaluated with
# small matrix products) plus absolute-distance sums, which are computed with
# the sorting and Fenwick helpers below.
# ---------------------------------------------------------------------------

# Coefficient matrix of the wrap-around polynomial pair kernel
# ``1.5 - |u - v| + (u - v)**2`` expressed on the basis ``[1, u, u**2]``.
_WD_M = np.array([[1.5, 0.0, 1.0], [0.0, -2.0, 0.0], [1.0, 0.0, 0.0]])

# Coefficient matrix of the centered polynomial pair kernel
# ``1 + 0.5|u - 0.5| + 0.5|v - 0.5|`` on the basis ``[1, |u - 0.5|]``.
_CD_M = np.array([[1.0, 0.5], [0.5, 0.0]])

# Coefficient matrix of the mixture polynomial pair kernel on the basis
# ``[1, |u - 0.5|, u, u**2]``. The absolute part ``-0.75|u - v|`` is handled
# separately.
_MD_M = np.array(
    [
        [15.0 / 8.0, -0.25, 0.0, 0.5],
        [-0.25, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.5, 0.0, 0.0, 0.0],
    ]
)


def _per_j_abs_weighted(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return, for every ``j``, ``sum_i weights[i] * |values[i] - values[j]|``.

    Computed in O(n log n) by sorting ``values`` and using prefix sums.
    """
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.concatenate(([0.0], np.cumsum(w_sorted)))
    cum_wv = np.concatenate(([0.0], np.cumsum(w_sorted * v_sorted)))
    total_w = cum_w[-1]
    total_wv = cum_wv[-1]
    left = v_sorted * cum_w[:-1] - cum_wv[:-1]
    right = (total_wv - cum_wv[1:]) - v_sorted * (total_w - cum_w[1:])
    result = np.empty_like(left)
    result[order] = left + right
    return result


def _fenwick_events(insert_rank: np.ndarray, n: int):
    """List the Fenwick tree cells touched by each ranked insertion.

    Returns two aligned arrays of Fenwick cell indices (1-based) and the
    insertion step (0-based) that updates them, sorted by ``(cell, step)``.
    """
    current = insert_rank.copy()
    cells = []
    steps = []
    while True:
        active = current <= n
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        cells.append(current[idx].copy())
        steps.append(idx.copy())
        current[idx] = current[idx] + (current[idx] & -current[idx])
    cell_arr = np.concatenate(cells)
    step_arr = np.concatenate(steps)
    order = np.lexsort((step_arr, cell_arr))
    return cell_arr[order], step_arr[order]


def _dominance_query_structure(n, query_rank, cells, cell_steps):
    """Precompute the shared event lookup used by every dominance prefix."""
    cell_change = np.concatenate(([True], cells[1:] != cells[:-1]))
    event_key = cells * (n + 1) + cell_steps

    query_cells = query_rank.copy()
    indices = np.arange(n)
    q_cells = []
    q_index = []
    while True:
        active = query_cells > 0
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        q_cells.append(query_cells[idx])
        q_index.append(idx)
        query_cells[idx] = query_cells[idx] - (query_cells[idx] & -query_cells[idx])

    # With no active query cells (e.g. a single sample) every dominance prefix
    # is empty, so the hit arrays are simply empty.
    if not q_cells:
        empty = np.empty(0, dtype=np.int64)
        return cell_change, empty, empty

    q_cells = np.concatenate(q_cells)
    q_index = np.concatenate(q_index)

    position = (
        np.searchsorted(event_key, q_cells * (n + 1) + indices[q_index], side="right")
        - 1
    )
    valid = position >= 0
    safe_position = np.where(valid, position, 0)
    hit = valid & (cells[safe_position] == q_cells)
    return cell_change, q_index[hit], safe_position[hit]


def _dominance_prefix(values, cell_steps, cell_change, hit_index, hit_position, n):
    """Accumulate one value array along a precomputed dominance query."""
    event_values = values[cell_steps]
    cumulative = np.cumsum(event_values)
    group_base = np.maximum.accumulate(
        np.where(cell_change, cumulative - event_values, 0.0)
    )
    local_cumulative = cumulative - group_base
    output = np.zeros(n)
    np.add.at(output, hit_index, local_cumulative[hit_position])
    return output


def _abs_abs_sum(x: np.ndarray, y: np.ndarray) -> float:
    """Return ``sum_{i,j} |x_i - x_j| |y_i - y_j|`` in O(n log n)."""
    n = x.shape[0]
    x_order = np.argsort(x)
    xs = x[x_order]
    ys = y[x_order]

    cum_x = np.concatenate(([0.0], np.cumsum(xs)))[:n]
    cum_y = np.concatenate(([0.0], np.cumsum(ys)))[:n]
    cum_xy = np.concatenate(([0.0], np.cumsum(xs * ys)))[:n]
    position = np.arange(n)

    # Part with the non-absolute (signed) expansion of |y_i - y_j|.
    signed = (position * xs * ys + xs * cum_y - ys * cum_x - cum_xy).sum()

    # Remaining part involves 2 * min(y_i, y_j) and requires 2D dominance
    # statistics over the (x-order, y-rank) pairs.
    y_rank = np.empty(n, dtype=np.int64)
    y_rank[np.argsort(ys)] = np.arange(n)
    cells, cell_steps = _fenwick_events(y_rank + 1, n)
    cell_change, hit_index, hit_position = _dominance_query_structure(
        n, y_rank, cells, cell_steps
    )
    count_le = _dominance_prefix(
        np.ones(n), cell_steps, cell_change, hit_index, hit_position, n
    )
    ysum_le = _dominance_prefix(ys, cell_steps, cell_change, hit_index, hit_position, n)
    xsum_le = _dominance_prefix(xs, cell_steps, cell_change, hit_index, hit_position, n)
    xysum_le = _dominance_prefix(
        xs * ys, cell_steps, cell_change, hit_index, hit_position, n
    )

    count_greater = position - count_le
    sum_min = ysum_le + ys * count_greater
    sum_x_min = xysum_le + ys * (cum_x - xsum_le)
    minimum_part = (xs * sum_min - sum_x_min).sum()

    # Each unordered pair contributes twice in the full ordered sum.
    return 2.0 * (signed - 2.0 * minimum_part)


def _polynomial_pair_product(phi_x, phi_y, matrix):
    """Sum of the elementwise product of two polynomial pair matrices.

    The pair matrix for a coordinate with feature matrix ``phi`` is
    ``phi @ matrix @ phi.T``. The Frobenius inner product of the x and y pair
    matrices reduces to tiny feature Gram matrices, avoiding an O(n**2) array.
    """
    a_x = phi_x @ matrix
    a_y = phi_y @ matrix
    return float(np.sum((a_x.T @ a_y) * (phi_x.T @ phi_y)))


def _polynomial_abs_cross(phi, matrix, abs_values):
    """Sum ``P(i, j) * |v_i - v_j|`` for a polynomial pair matrix ``P``.

    ``P(i, j) = sum_{a, b} phi[i, a] matrix[a, b] phi[j, b]`` and the absolute
    distance is taken over a possibly different coordinate.
    """
    total = 0.0
    for a in range(matrix.shape[0]):
        for b in range(matrix.shape[1]):
            coefficient = matrix[a, b]
            if coefficient == 0.0:
                continue
            weighted = _per_j_abs_weighted(abs_values, coefficient * phi[:, a])
            total += float(np.sum(phi[:, b] * weighted))
    return total


def _wd_2d(x: np.ndarray, y: np.ndarray) -> float:
    n = x.shape[0]
    ones = np.ones(n)
    phi_x = np.column_stack((ones, x, x * x))
    phi_y = np.column_stack((ones, y, y * y))

    poly = _polynomial_pair_product(phi_x, phi_y, _WD_M)
    cross_x = _polynomial_abs_cross(phi_x, _WD_M, y)
    cross_y = _polynomial_abs_cross(phi_y, _WD_M, x)
    abs_product = _abs_abs_sum(x, y)
    pair_sum = poly - cross_x - cross_y + abs_product
    return -((4.0 / 3.0) ** 2) + pair_sum / n**2


def _cd_2d(x: np.ndarray, y: np.ndarray) -> float:
    n = x.shape[0]
    abs_x = np.abs(x - 0.5)
    abs_y = np.abs(y - 0.5)

    single_x = 1.0 + 0.5 * abs_x - 0.5 * abs_x**2
    single_y = 1.0 + 0.5 * abs_y - 0.5 * abs_y**2
    single_sum = float(np.sum(single_x * single_y))

    phi_x = np.column_stack((np.ones(n), abs_x))
    phi_y = np.column_stack((np.ones(n), abs_y))
    poly = _polynomial_pair_product(phi_x, phi_y, _CD_M)
    cross_x = _polynomial_abs_cross(phi_x, _CD_M, y)
    cross_y = _polynomial_abs_cross(phi_y, _CD_M, x)
    abs_product = _abs_abs_sum(x, y)
    pair_sum = poly - 0.5 * cross_x - 0.5 * cross_y + 0.25 * abs_product

    return (13.0 / 12.0) ** 2 - 2.0 * single_sum / n + pair_sum / n**2


def _md_2d(x: np.ndarray, y: np.ndarray) -> float:
    n = x.shape[0]
    abs_x = np.abs(x - 0.5)
    abs_y = np.abs(y - 0.5)

    single_x = 5.0 / 3.0 - 0.25 * abs_x - 0.25 * abs_x**2
    single_y = 5.0 / 3.0 - 0.25 * abs_y - 0.25 * abs_y**2
    single_sum = float(np.sum(single_x * single_y))

    phi_x = np.column_stack((np.ones(n), abs_x, x, x * x))
    phi_y = np.column_stack((np.ones(n), abs_y, y, y * y))
    poly = _polynomial_pair_product(phi_x, phi_y, _MD_M)
    cross_x = _polynomial_abs_cross(phi_x, _MD_M, y)
    cross_y = _polynomial_abs_cross(phi_y, _MD_M, x)
    abs_product = _abs_abs_sum(x, y)
    pair_sum = poly - 0.75 * cross_x - 0.75 * cross_y + 0.5625 * abs_product

    return (19.0 / 12.0) ** 2 - 2.0 * single_sum / n + pair_sum / n**2


def _max_max_sum(x: np.ndarray, y: np.ndarray) -> float:
    """Return ``sum_{i,j} max(x_i, x_j) max(y_i, y_j)`` in O(n log n)."""
    n = x.shape[0]
    x_order = np.argsort(x)
    xs = x[x_order]
    ys = y[x_order]

    diagonal = float(np.sum(xs * ys))

    y_rank = np.empty(n, dtype=np.int64)
    y_rank[np.argsort(ys)] = np.arange(n)
    cells, cell_steps = _fenwick_events(y_rank + 1, n)
    cell_change, hit_index, hit_position = _dominance_query_structure(
        n, y_rank, cells, cell_steps
    )
    count_le = _dominance_prefix(
        np.ones(n), cell_steps, cell_change, hit_index, hit_position, n
    )
    ysum_le = _dominance_prefix(ys, cell_steps, cell_change, hit_index, hit_position, n)

    cum_y = np.concatenate(([0.0], np.cumsum(ys)))[:n]
    ysum_greater = cum_y - ysum_le
    off_diagonal = float(np.sum(xs * (ys * count_le + ysum_greater)))

    return 2.0 * off_diagonal + diagonal


def _l2_star_2d(x: np.ndarray, y: np.ndarray) -> float:
    n = x.shape[0]
    single_sum = float(np.sum((1.0 - x**2) * (1.0 - y**2)))

    sorted_x = np.sort(x)
    sorted_y = np.sort(y)
    positions = np.arange(n)
    # sum_{i,j} max(v_i, v_j) for a single coordinate.
    sum_max_x = float(np.sum((2 * positions + 1) * sorted_x))
    sum_max_y = float(np.sum((2 * positions + 1) * sorted_y))
    sum_max_xy = _max_max_sum(x, y)

    # Pair kernel product (1 - max_x)(1 - max_y), expanded.
    pair_sum = n * n - sum_max_x - sum_max_y + sum_max_xy

    value = 3.0 ** (-2) - (2.0 ** (1 - 2) / n) * single_sum + pair_sum / n**2
    return np.sqrt(value)


_DISCREPANCY_FNS = {
    "WD": _wd_2d,
    "CD": _cd_2d,
    "MD": _md_2d,
    "L2-star": _l2_star_2d,
}


def cli_parse(parser):
    parser.add_argument(
        "-X", "--model-input-file", type=str, required=True, help="Model input file"
    )

    return parser


def cli_action(args):
    problem = read_param_file(args.paramfile)
    X = np.loadtxt(args.model_input_file, delimiter=args.delimiter)
    Y = np.loadtxt(
        args.model_output_file, delimiter=args.delimiter, usecols=(args.column,)
    )
    analyze(
        problem,
        X,
        Y,
        print_to_console=True,
        seed=args.seed,
    )


if __name__ == "__main__":
    common_args.run_cli(cli_parse, cli_action)
