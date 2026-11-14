"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Unified 3E metrics. Price of fairness uses M1-Geo, not M1-Raw.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from . import config
from .data_prep import PreparedData, weight_series
from .solver_adapter import SolveResult

# Distance summaries stay null on infeasible / empty assignments so sweep
# tables can write a stable header without inventing a zero.
_NULL_FIELDS: tuple[str, ...] = (
    "weighted_avg_dist_km",
    "unweighted_avg_dist_km",
    "price_of_fairness_pct",
    "harbour_distortion_pct",
    "cov_1_0km_pct",
    "cov_1_5km_pct",
    "cov_2_0km_pct",
    "max_site_load_pct",
    "load_cv",
    "max_dist_km",
    "p95_dist_km",
    "weighted_gini_dist",
    "top20_vulnerable_avg_km",
    "water_barrier_violations",
    "unserved_zones",
)


def _coverage_key(radius_km: float) -> str:
    label = f"{float(radius_km):.1f}".replace(".", "_")
    return f"cov_{label}km_pct"


def _pct_increase(value: float, baseline: float | None) -> float | None:
    """100 * (value - baseline) / baseline. None when the baseline is unusable."""
    if baseline is None or not np.isfinite(baseline) or baseline <= 0:
        return None
    if not np.isfinite(value):
        return None
    return 100.0 * (float(value) - float(baseline)) / float(baseline)


def _assigned_distances(
    prepared: PreparedData, x_sol: Mapping[str, str]
) -> pd.Series:
    """Assigned km for each zone. Missing pairs are NaN and do not raise."""
    if not x_sol:
        return pd.Series(dtype=float)
    zones = [str(zone) for zone in x_sol.keys()]
    sites = [str(x_sol[zone]) for zone in x_sol.keys()]
    dist = prepared.dist_matrix
    row_pos = dist.index.astype(str).get_indexer(zones)
    col_pos = dist.columns.astype(str).get_indexer(sites)
    out = np.full(len(zones), np.nan, dtype=float)
    known = (row_pos >= 0) & (col_pos >= 0)
    if known.any():
        out[known] = dist.to_numpy(dtype=float)[row_pos[known], col_pos[known]]
    return pd.Series(out, index=pd.Index(zones, name="zone_id"), dtype=float)


def _site_loads(
    weights: pd.Series, x_sol: Mapping[str, str], open_sites: Sequence[str]
) -> pd.Series:
    """Need mass at each open site. Sites assigned outside ``open_sites`` are kept."""
    open_ids = [str(site) for site in open_sites]
    if not x_sol:
        return pd.Series(0.0, index=list(dict.fromkeys(open_ids)), dtype=float)
    assign = pd.Series(
        {str(zone): str(site) for zone, site in x_sol.items()}, dtype=object
    )
    w = weights.copy()
    w.index = w.index.astype(str)
    zone_w = w.reindex(assign.index).astype(float).fillna(0.0)
    grouped = zone_w.groupby(assign.to_numpy(), sort=False).sum()
    order = list(dict.fromkeys([*open_ids, *(str(site) for site in grouped.index)]))
    return grouped.reindex(order).fillna(0.0).astype(float)


def _count_water_barrier_violations(
    prepared: PreparedData, x_sol: Mapping[str, str]
) -> int:
    """Assignments with a_ij = 0, plus pairs absent from the compatibility matrix."""
    if not x_sol:
        return 0
    zones = [str(zone) for zone in x_sol.keys()]
    sites = [str(x_sol[zone]) for zone in x_sol.keys()]
    a = prepared.a_matrix
    row_pos = a.index.astype(str).get_indexer(zones)
    col_pos = a.columns.astype(str).get_indexer(sites)
    known = (row_pos >= 0) & (col_pos >= 0)
    violations = int((~known).sum())
    if known.any():
        allowed = np.asarray(a.to_numpy()[row_pos[known], col_pos[known]], dtype=bool)
        violations += int((~allowed).sum())
    return violations


def _open_site_ids(result: SolveResult, x_sol: Mapping[str, str]) -> list[str]:
    sites: list[str] = []
    for site, flag in (result.y_sol or {}).items():
        try:
            is_open = float(flag) > 0.5
        except (TypeError, ValueError):
            is_open = bool(flag)
        if is_open:
            sites.append(str(site))
    if sites:
        return list(dict.fromkeys(sites))
    return list(dict.fromkeys(str(site) for site in x_sol.values()))


def weighted_gini(values: np.ndarray, weights: np.ndarray) -> float:
    """Need-weighted Gini of assigned distances. 0 means equal access.

    G = sum_i sum_k w_i w_k |d_i - d_k| / (2 * sum_i w_i d_i) after weights
    are scaled to sum to 1. Zero-weight zones do not enter the index.
    """
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if v.size == 0 or float(w.sum()) <= 0:
        return float("nan")
    w = w / float(w.sum())
    mu = float(np.dot(w, v))
    if mu <= 0:
        return 0.0
    diff = np.abs(v[:, None] - v[None, :])
    return float(np.sum(w[:, None] * w[None, :] * diff) / (2.0 * mu))


def weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Smallest distance whose cumulative need share reaches ``q`` percent."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if v.size == 0 or float(w.sum()) <= 0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cumulative = np.cumsum(w) / float(w.sum())
    target = float(q) / 100.0 if float(q) > 1.0 else float(q)
    idx = int(np.searchsorted(cumulative, target, side="left"))
    idx = min(max(idx, 0), int(v.size) - 1)
    return float(v[idx])


def _blank_metrics(result: SolveResult) -> dict[str, Any]:
    extras = result.extras or {}
    row: dict[str, Any] = {key: None for key in _NULL_FIELDS}
    if extras.get("water_barrier_violations") is not None:
        row["water_barrier_violations"] = extras["water_barrier_violations"]
    if extras.get("unserved_zones") is not None:
        row["unserved_zones"] = extras["unserved_zones"]
    row["status"] = "INFEASIBLE"
    row["obj_value"] = result.obj_value
    return row


def _top20_vulnerable_avg_km(weights: pd.Series, distances: pd.Series) -> float | None:
    """Unweighted mean distance of the highest-need 20% of zones."""
    if weights.empty:
        return None
    k = max(1, int(round(0.20 * len(weights))))
    top_idx = weights.sort_values(ascending=False).head(k).index
    top_dist = distances.reindex(top_idx).dropna()
    if top_dist.empty:
        return None
    return float(top_dist.mean())


def compute_metrics(
    prepared: PreparedData,
    result: SolveResult,
    *,
    need_col: str,
    reference_obj: float | None = None,
    raw_obj: float | None = None,
) -> dict[str, Any]:
    """3E metrics for one assignment.

    ``reference_obj`` is the M1-Geo objective on the same need weights.
    Price of fairness is the percent increase in need-weighted distance
    relative to that geography-aware baseline. ``raw_obj`` is the M1-Raw
    objective and is never used as the fairness baseline; when it is
    supplied, ``harbour_distortion_pct`` is the percent increase versus
    that unconstrained objective.

    Infeasible or empty assignments return null metric fields and status
    ``INFEASIBLE``. This function does not raise for those results.
    """
    x_sol = {str(zone): str(site) for zone, site in (result.x_sol or {}).items()}
    if result.status == "INFEASIBLE" or not x_sol:
        return _blank_metrics(result)

    weights = weight_series(prepared, need_col)
    weights.index = weights.index.astype(str)
    total_need = float(weights.sum())
    distances = _assigned_distances(prepared, x_sol)
    assigned_w = weights.reindex(distances.index).astype(float)
    dv_all = distances.to_numpy(dtype=float)
    wv_all = assigned_w.to_numpy(dtype=float)
    mask = np.isfinite(dv_all) & np.isfinite(wv_all) & (wv_all >= 0)
    if not mask.any():
        raise ValueError(
            "Solved assignment has no zones that match distance and need-weight indexes."
        )
    dv = dv_all[mask]
    wv = wv_all[mask]
    assigned_mass = float(wv.sum())

    wavg = float(np.dot(wv, dv) / assigned_mass) if assigned_mass > 0 else None
    uavg = float(np.mean(dv))
    max_d = float(np.max(dv))
    p95 = weighted_percentile(dv, wv, 95.0)
    gini = weighted_gini(dv, wv)

    coverage = {key: None for key in _NULL_FIELDS if key.startswith("cov_")}
    if total_need > 0:
        for radius in config.COVERAGE_RADII_KM:
            share = float(np.sum(wv[dv <= float(radius) + 1e-9]))
            coverage[_coverage_key(float(radius))] = 100.0 * share / total_need

    loads = _site_loads(weights, x_sol, _open_site_ids(result, x_sol))
    if len(loads) and total_need > 0:
        max_load_pct: float | None = 100.0 * float(loads.max()) / total_need
    else:
        max_load_pct = None
    if len(loads) and float(loads.mean()) > 0:
        load_cv: float | None = float(loads.to_numpy(dtype=float).std(ddof=0) / loads.mean())
    else:
        load_cv = None

    extras = result.extras or {}
    water = extras.get("water_barrier_violations")
    if water is None:
        water = _count_water_barrier_violations(prepared, x_sol)
    unserved = extras.get("unserved_zones")
    if unserved is None:
        unserved = 0

    return {
        "weighted_avg_dist_km": wavg,
        "unweighted_avg_dist_km": uavg,
        "price_of_fairness_pct": None
        if wavg is None
        else _pct_increase(wavg, reference_obj),
        "harbour_distortion_pct": None
        if wavg is None or raw_obj is None
        else _pct_increase(wavg, raw_obj),
        "cov_1_0km_pct": coverage.get("cov_1_0km_pct"),
        "cov_1_5km_pct": coverage.get("cov_1_5km_pct"),
        "cov_2_0km_pct": coverage.get("cov_2_0km_pct"),
        "max_site_load_pct": max_load_pct,
        "load_cv": load_cv,
        "max_dist_km": max_d,
        "p95_dist_km": None if not np.isfinite(p95) else float(p95),
        "weighted_gini_dist": None if not np.isfinite(gini) else float(gini),
        "top20_vulnerable_avg_km": _top20_vulnerable_avg_km(weights, distances),
        "water_barrier_violations": water,
        "unserved_zones": unserved,
        "status": result.status,
        "obj_value": result.obj_value,
    }


def cross_evaluate(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    weight_cols: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Score one assignment under every requested need column.

    Open sites are the distinct assigned sites. Weight-dependent metrics
    (weighted distance, coverage, load, Gini, tail, top-20) change with
    the column. The same geometry is reused, so call this instead of
    re-solving when only the definition of need changes.
    """
    assignment = {str(zone): str(site) for zone, site in x_sol.items()}
    open_sites = list(dict.fromkeys(assignment.values()))
    result = SolveResult(
        solver_package="cross_evaluate",
        status="OPTIMAL" if assignment else "INFEASIBLE",
        obj_value=None,
        best_bound=None,
        mip_gap_pct=None,
        runtime_sec=0.0,
        y_sol={site: 1 for site in open_sites},
        x_sol=assignment,
    )
    return {
        col: compute_metrics(prepared, result, need_col=col) for col in weight_cols
    }


def metrics_row(
    model: str,
    prepared: PreparedData,
    result: SolveResult,
    *,
    need_col: str,
    p: int,
    reference_obj: float | None = None,
    raw_obj: float | None = None,
    m1_geo_obj: float | None = None,
    d_max: float | None = None,
    tau: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flat comparison-table row. ``m1_geo_obj`` is an alias of ``reference_obj``."""
    ref = reference_obj if reference_obj is not None else m1_geo_obj
    row: dict[str, Any] = {
        "model": model,
        "p": p,
        "need": need_col,
        "D_max": d_max,
        "tau": tau,
        **compute_metrics(
            prepared,
            result,
            need_col=need_col,
            reference_obj=ref,
            raw_obj=raw_obj,
        ),
    }
    if extra:
        row.update(extra)
    return row


def district_mean_distance(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    need_col: str = config.NEED_HEADLINE,
) -> pd.Series:
    """Unweighted mean assigned distance by district_clean."""
    del need_col  # signature kept for callers that pass the headline weight
    distances = _assigned_distances(prepared, x_sol)
    zones = prepared.zones.copy()
    zones["zone_id"] = zones["zone_id"].astype(str)
    zones = zones.set_index("zone_id")
    frame = pd.DataFrame(
        {
            "district_clean": zones.reindex(distances.index)["district_clean"],
            "dist": distances.to_numpy(dtype=float),
        },
        index=distances.index,
    )
    frame = frame.dropna(subset=["dist"])
    return frame.groupby("district_clean")["dist"].mean().sort_index()
