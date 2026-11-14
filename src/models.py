"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

M0 greedy + M1/M2/M3 MILP formulations for Project F.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pulp

from . import config
from .data_prep import PreparedData, weight_series
from .solver_adapter import SolveResult, SolverAdapter


def _zone_ids(prepared: PreparedData) -> List[str]:
    return prepared.zones["zone_id"].astype(str).tolist()


def _site_ids(prepared: PreparedData) -> List[str]:
    return prepared.sites["site_id"].astype(str).tolist()


def zone_structural_min(prepared: PreparedData) -> pd.Series:
    """Nearest compatible hall for each zone, in kilometres.

    Index is ``zone_id``. A zone with no compatible hall is NaN. This distance
    is a property of the water barrier, not of which halls the model opens.
    """
    masked = prepared.dist_matrix.where(prepared.a_matrix.astype(bool))
    out = masked.min(axis=1)
    out.index = out.index.astype(str)
    return out.astype(float)


def _assignment_distances(
    prepared: PreparedData, x_sol: Dict[str, str]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Assigned km and structural minimum, aligned to the assignment order."""
    normalized = {str(zone): str(site) for zone, site in x_sol.items()}
    zones = list(normalized.keys())
    sites = [normalized[zone] for zone in zones]
    dist = prepared.dist_matrix
    row_idx = dist.index.astype(str).get_indexer(zones)
    col_idx = dist.columns.astype(str).get_indexer(sites)
    if np.any(row_idx < 0) or np.any(col_idx < 0):
        raise KeyError("Assignment ids are missing from the distance matrix.")
    assigned = dist.to_numpy(dtype=float)[row_idx, col_idx]
    floors = zone_structural_min(prepared).reindex(zones).to_numpy(dtype=float)
    return assigned, floors, zones


def effective_worst_case(prepared: PreparedData, x_sol: Dict[str, str]) -> float:
    """Smallest L such that every assigned distance is <= max(L, d_i_min + tol).

    Zones already at their structural minimum do not enter the maximum. If
    every zone is at that minimum, return the small positive floor so a
    one-point grid is still defined.
    """
    if not x_sol:
        return float(config.EFFECTIVE_L_FLOOR_KM)
    assigned, floors, _zones = _assignment_distances(prepared, {str(i): str(j) for i, j in x_sol.items()})
    comparable = np.isfinite(assigned) & np.isfinite(floors)
    if not bool(comparable.any()):
        return float(config.EFFECTIVE_L_FLOOR_KM)
    excess = comparable & (assigned > floors + float(config.STRUCTURAL_TOL_KM))
    if not bool(excess.any()):
        return float(config.EFFECTIVE_L_FLOOR_KM)
    return float(np.max(assigned[excess]))


def effective_cap_violations(
    prepared: PreparedData, x_sol: Dict[str, str], d_max: float
) -> Tuple[int, float]:
    """Count assignments with d_ij > max(D_max, d_i_min + tol), and the worst excess."""
    if not x_sol:
        return 0, 0.0
    assigned, floors, _zones = _assignment_distances(prepared, x_sol)
    pin = np.where(
        np.isfinite(floors),
        floors + float(config.STRUCTURAL_TOL_KM),
        -np.inf,
    )
    allowed = np.maximum(float(d_max), pin)
    excess = assigned - allowed
    bad = np.isfinite(assigned) & (excess > 1e-6)
    count = int(bad.sum())
    worst = float(excess[bad].max()) if count else 0.0
    return count, worst


def _compatible_pairs(
    prepared: PreparedData,
    *,
    use_geo: bool,
    d_max: Optional[float] = None,
) -> List[Tuple[str, str, float]]:
    """Return (zone, site, dist) pairs allowed by geography and the effective cap.

    With ``d_max`` set, a pair is kept when ``d_ij <= max(D_max, d_i_min + tol)``.
    A zone whose nearest compatible hall already exceeds the cap stays linked to
    that hall and does not make the model drop its only feasible site.
    """
    dist = prepared.dist_matrix
    values = dist.to_numpy(dtype=float)
    if use_geo:
        mask = prepared.a_matrix.to_numpy(dtype=bool).copy()
    else:
        mask = np.ones(values.shape, dtype=bool)
    if d_max is not None:
        floors = (
            zone_structural_min(prepared)
            .reindex(dist.index.astype(str))
            .to_numpy(dtype=float)
        )
        pin = floors[:, None] + float(config.STRUCTURAL_TOL_KM)
        cap = np.where(
            np.isfinite(pin),
            np.maximum(float(d_max), pin),
            float(d_max),
        )
        mask &= values <= cap + 1e-9
    zone_ids = dist.index.astype(str).to_numpy()
    site_ids = dist.columns.astype(str).to_numpy()
    rows, cols = np.nonzero(mask)
    return [
        (str(zone_ids[i]), str(site_ids[j]), float(values[i, j]))
        for i, j in zip(rows.tolist(), cols.tolist())
    ]


def solve_m0(
    prepared: PreparedData,
    *,
    p: int,
    need_col: str = config.NEED_HEADLINE,
) -> SolveResult:
    """Highest-need-first greedy with water-barrier preference and macro fallback.

    If a zone's macro-region has no open compatible site at assignment time,
    assign the nearest open site overall, increment ``water_barrier_violations``,
    and continue (no empty-sequence raise).
    """
    weights = weight_series(prepared, need_col)
    zones_sorted = weights.sort_values(ascending=False).index.astype(str).tolist()
    sites = _site_ids(prepared)
    dist = prepared.dist_matrix
    a = prepared.a_matrix
    site_region = prepared.sites.set_index("site_id")["macro_region"].to_dict()

    open_sites: List[str] = []
    open_set: Set[str] = set()

    def nearest_compatible(zone: str, candidates: Sequence[str]) -> Optional[str]:
        best_j: Optional[str] = None
        best_d = float("inf")
        for j in candidates:
            if not bool(a.at[zone, j]):
                continue
            d = float(dist.at[zone, j])
            if d < best_d:
                best_d = d
                best_j = j
        return best_j

    # Selection: open nearest compatible site per highest-need zone until budget p.
    for zone in zones_sorted:
        if len(open_set) >= p:
            break
        j_star = nearest_compatible(zone, sites)
        if j_star is None:
            # No compatible candidate for this zone — skip (plan edge-case).
            continue
        if j_star not in open_set:
            open_set.add(j_star)
            open_sites.append(j_star)

    # Fill remaining budget from highest-need zones' nearest unused sites.
    if len(open_set) < p:
        for zone in zones_sorted:
            if len(open_set) >= p:
                break
            unused = [j for j in sites if j not in open_set]
            j_star = nearest_compatible(zone, unused)
            if j_star is None and unused:
                j_star = min(unused, key=lambda j: float(dist.at[zone, j]))
            if j_star is not None and j_star not in open_set:
                open_set.add(j_star)
                open_sites.append(j_star)

    if not open_sites:
        return SolveResult(
            solver_package="heuristic-M0",
            status="INFEASIBLE",
            obj_value=None,
            best_bound=None,
            mip_gap_pct=None,
            runtime_sec=0.0,
            extras={
                "need_col": need_col,
                "water_barrier_violations": 0,
                "error": "M0 opened zero sites",
            },
        )

    # Assignment: prefer open compatible; else nearest open overall + log violation.
    x_sol: Dict[str, str] = {}
    water_viol = 0
    for zone in _zone_ids(prepared):
        j_star = nearest_compatible(zone, open_sites)
        if j_star is None:
            j_star = min(open_sites, key=lambda j: float(dist.at[zone, j]))
            water_viol += 1
        x_sol[zone] = j_star

    y_sol = {j: 1 for j in open_sites}
    obj = float(
        sum(float(weights[i]) * float(dist.at[i, x_sol[i]]) for i in x_sol)
    )
    return SolveResult(
        solver_package="heuristic-M0",
        status="OPTIMAL",
        obj_value=obj,
        best_bound=obj,
        mip_gap_pct=0.0,
        runtime_sec=0.0,
        y_sol=y_sol,
        x_sol=x_sol,
        extras={
            "need_col": need_col,
            "water_barrier_violations": water_viol,
            "open_regions": sorted({site_region[j] for j in open_sites}),
        },
    )


def _build_pmedian_pulp(
    prepared: PreparedData,
    *,
    p: int,
    weights: pd.Series,
    use_geo: bool,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    district_quota: bool = False,
    minimax: bool = False,
    epsilon: float = config.M2_EPSILON,
    name: str = "model",
) -> Tuple[
    pulp.LpProblem,
    Dict[str, pulp.LpVariable],
    Dict[Tuple[str, str], pulp.LpVariable],
    Dict[str, pulp.LpVariable],
]:
    zones = _zone_ids(prepared)
    sites = _site_ids(prepared)
    pairs = _compatible_pairs(prepared, use_geo=use_geo, d_max=d_max)
    if not pairs:
        raise ValueError(f"{name}: no feasible (zone, site) pairs under filters")

    prob = pulp.LpProblem(name, pulp.LpMinimize)
    y = {j: pulp.LpVariable(f"y_{j}", cat="Binary") for j in sites}
    x = {(i, j): pulp.LpVariable(f"x_{i}_{j}", cat="Binary") for i, j, _ in pairs}

    L_var: Dict[str, pulp.LpVariable] = {}
    if minimax:
        L_var["L"] = pulp.LpVariable("L", lowBound=0.0, cat="Continuous")

    # Need weights sum to 1, so this is the need-weighted average distance.
    # The minimax objective is L + epsilon * that average. epsilon is 1e-2.
    weighted_dist = pulp.lpSum(
        float(weights[i]) * d * x[(i, j)] for i, j, d in pairs
    )
    if minimax:
        prob += L_var["L"] + epsilon * weighted_dist
    else:
        prob += weighted_dist

    prob += pulp.lpSum(y[j] for j in sites) == int(p), "budget_p"

    pairs_by_zone: Dict[str, List[Tuple[str, str, float]]] = {i: [] for i in zones}
    for triple in pairs:
        pairs_by_zone[triple[0]].append(triple)

    for i in zones:
        zone_pairs = pairs_by_zone[i]
        if not zone_pairs:
            # `0 == 1` is a Python bool. PuLP raises TypeError on False
            # before the solver can return INFEASIBLE.
            prob += pulp.LpAffineExpression() == 1, f"no_pair_{i}"
        else:
            prob += pulp.lpSum(x[(zi, zj)] for zi, zj, _ in zone_pairs) == 1, f"assign_{i}"

    for i, j, _ in pairs:
        prob += x[(i, j)] <= y[j], f"link_{i}_{j}"

    if minimax:
        # Effective minimax. A pair with d_ij <= d_i_min + tol is a structural
        # pin and does not appear in the sum, so it cannot raise L. Every other
        # compatible pair may be chosen only if d_ij <= L.
        #
        # With one hall per zone, sum_j d_ij x_ij equals the chosen distance,
        # which is the integer form of d_ij x_ij <= L. One row per pair is
        # integer-equivalent but lets a fractional split drive the LP bound
        # on L to 0, so HiGHS spends the time limit and returns no useful
        # incumbent. The summed row keeps that from happening.
        floors = zone_structural_min(prepared)
        tol = float(config.STRUCTURAL_TOL_KM)
        far_pairs: Dict[str, List[Tuple[str, float]]] = {}
        farthest = 0.0
        for i, j, d in pairs:
            floor = floors.get(str(i), np.nan)
            pinned = floor == floor and float(d) <= float(floor) + tol
            if pinned:
                continue
            far_pairs.setdefault(str(i), []).append((str(j), float(d)))
            if float(d) > farthest:
                farthest = float(d)
        # L never needs to exceed the farthest non-pin pair. A zone assigned
        # to its structural hall contributes 0, so L = 0 stays feasible.
        L_var["L"].upBound = farthest
        for i, zone_far in far_pairs.items():
            prob += (
                pulp.lpSum(dist_ij * x[(i, j)] for j, dist_ij in zone_far)
                <= L_var["L"],
                f"minimax_{i}",
            )

    if tau is not None and np.isfinite(tau):
        cap = float(tau) / float(p)
        for j in sites:
            load_terms = [
                float(weights[i]) * x[(i, j)] for i, jj, _ in pairs if jj == j
            ]
            if load_terms:
                prob += pulp.lpSum(load_terms) <= cap * y[j], f"load_{j}"

    if district_quota:
        site_district = prepared.sites.set_index("site_id")["district_clean"].to_dict()
        districts = sorted(set(site_district.values()))
        for dist_name in districts:
            members = [j for j in sites if site_district[j] == dist_name]
            if members:
                prob += pulp.lpSum(y[j] for j in members) >= 1, f"quota_{dist_name}"

    return prob, y, x, L_var


def _annotate(result: SolveResult, **extra: object) -> SolveResult:
    merged = dict(result.extras)
    merged.update(extra)
    result.extras = merged
    return result


def _solve_named(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    model_name: str,
    p: int,
    need_col: str,
    use_geo: bool,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    district_quota: bool = False,
    minimax: bool = False,
) -> SolveResult:
    weights = weight_series(prepared, need_col)
    try:
        prob, y, x, extras = _build_pmedian_pulp(
            prepared,
            p=p,
            weights=weights,
            use_geo=use_geo,
            d_max=d_max,
            tau=tau,
            district_quota=district_quota,
            minimax=minimax,
            name=model_name.replace("-", "_"),
        )
    except ValueError as exc:
        # Empty pair set / filter collapse → INFEASIBLE SolveResult, no raise.
        return SolveResult(
            solver_package=adapter.package_label,
            status="INFEASIBLE",
            obj_value=None,
            best_bound=None,
            mip_gap_pct=None,
            runtime_sec=0.0,
            extras={"need_col": need_col, "model": model_name, "error": str(exc)},
        )
    result = adapter.solve_pulp(prob, y, x, extras_extract=extras)
    if result.is_solved and result.x_sol:
        result.extras["effective_L"] = float(effective_worst_case(prepared, result.x_sol))
    return _annotate(result, need_col=need_col, model=model_name)


def solve_m1_raw(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    p: int,
    need_col: str = config.NEED_HEADLINE,
) -> SolveResult:
    return _solve_named(
        adapter, prepared, model_name="M1-Raw", p=p, need_col=need_col, use_geo=False
    )


def solve_m1_geo(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    p: int,
    need_col: str = config.NEED_HEADLINE,
) -> SolveResult:
    return _solve_named(
        adapter, prepared, model_name="M1-Geo", p=p, need_col=need_col, use_geo=True
    )


def solve_m2(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    p: int,
    need_col: str = config.NEED_HEADLINE,
    tau: Optional[float] = None,
) -> SolveResult:
    """Uncapacitated effective minimax (M2), or load-capped (M2-Load when tau is set).

    The optimal L is the effective worst-case distance, not the raw maximum.
    """
    return _solve_named(
        adapter,
        prepared,
        model_name="M2" if tau is None else "M2-Load",
        p=p,
        need_col=need_col,
        use_geo=True,
        tau=tau,
        minimax=True,
    )


def solve_m2_load(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    p: int,
    need_col: str = config.NEED_HEADLINE,
    tau: float = config.TAU_HEADLINE,
) -> SolveResult:
    """Load-capped effective minimax. Optimal L is L_min for M3 calibration."""
    return solve_m2(adapter, prepared, p=p, need_col=need_col, tau=tau)


def solve_m3(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    p: int,
    d_max: float,
    need_col: str = config.NEED_HEADLINE,
    tau: float = config.TAU_HEADLINE,
    district_quota: bool = False,
) -> SolveResult:
    """M3 with the effective distance cap, or M3-Quota when district_quota=True.

    A pair is allowed when d_ij <= max(D_max, d_i_min + 1e-6 km).
    """
    name = "M3-Quota" if district_quota else "M3"
    tau_arg: Optional[float]
    if tau is not None and not np.isfinite(tau):
        tau_arg = None
    else:
        tau_arg = tau
    return _solve_named(
        adapter,
        prepared,
        model_name=name,
        p=p,
        need_col=need_col,
        use_geo=True,
        d_max=d_max,
        tau=tau_arg,
        district_quota=district_quota,
        minimax=False,
    )


def extract_l_min(result: SolveResult, prepared: Optional[PreparedData] = None) -> Optional[float]:
    """Effective L of a solved assignment.

    Zones already at their structural minimum do not raise L. The solver
    variable is used only when the assignment itself was not returned. A loose
    incumbent variable can sit above the distances of the assignment it encodes.
    """
    if not result.is_solved:
        return None
    if prepared is not None and result.x_sol:
        return effective_worst_case(prepared, result.x_sol)
    raw = result.extras.get("L")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def calibrate_d_max(
    l_min: float,
    l_max: float,
    round_to: float = config.D_MAX_ROUND_KM,
) -> float:
    """Midpoint of [L_min, L_max] on the ``round_to`` km grid.

    Nearest-grid rounding that lands strictly below ``L_min`` is lifted to the
    next grid point. A cap below ``L_min`` excludes the load-capped minimax
    assignment, so every M3 built from it is infeasible.
    """
    mid = 0.5 * (float(l_min) + float(l_max))
    if round_to <= 0:
        return mid
    nearest = round(round(mid / round_to) * round_to, 10)
    if nearest >= float(l_min) - 1e-6:
        return float(nearest)
    lifted = math.ceil((float(l_min) - 1e-9) / round_to) * round_to
    return float(round(lifted, 10))


def assigned_max_distance(
    prepared: PreparedData, x_sol: Dict[str, str]
) -> float:
    """Raw maximum assigned distance, including zones pinned at a structural minimum."""
    dist = prepared.dist_matrix
    return max(float(dist.at[i, j]) for i, j in x_sol.items())


def closed_form_p1_raw(
    prepared: PreparedData, need_col: str = config.NEED_HEADLINE
) -> Tuple[str, float]:
    """Independent brute-force optimum for M1-Raw at p=1."""
    weights = weight_series(prepared, need_col)
    dist = prepared.dist_matrix
    best_j = None
    best_obj = float("inf")
    for j in dist.columns:
        obj = float((weights * dist[j]).sum())
        if obj < best_obj:
            best_obj = obj
            best_j = str(j)
    assert best_j is not None
    return best_j, best_obj


def closed_form_p_all_geo(
    prepared: PreparedData, need_col: str = config.NEED_HEADLINE
) -> float:
    """sum_i w_i * min_{j: a_ij=1} d_ij for p = |J| under M1-Geo."""
    weights = weight_series(prepared, need_col)
    dist = prepared.dist_matrix
    a = prepared.a_matrix
    total = 0.0
    for i in weights.index.astype(str):
        mask = a.loc[i].astype(bool)
        total += float(weights[i]) * float(dist.loc[i, mask].min())
    return total
