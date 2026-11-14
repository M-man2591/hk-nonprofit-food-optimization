"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Milestone 1 and 2 experiment runners for the Project F screening pipeline.

Outputs are prescriptive screening results. Need weights are census proxies.
The load cap is a policy concentration bound, not a meal, kilogram, or
building-capacity limit. Disruption closures are policy unavailability rules,
not observed NGO failure rates.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from . import config, metrics, visualize
from .data_prep import PreparedData, filter_sites, load_and_prepare, weight_series
from .models import (
    calibrate_d_max,
    effective_worst_case,
    solve_m0,
    solve_m1_geo,
    solve_m1_raw,
    solve_m2,
    solve_m2_load,
    solve_m3,
    zone_structural_min,
)
from .solver_adapter import SolveResult, SolverAdapter, highs_thread_count, result_to_diag_row
from .validate import ValidationLog, run_closed_form_checks, validate_solution

# Assignment metrics cleared on any row that is not a solved assignment.
_ASSIGNMENT_KEYS: Tuple[str, ...] = (
    "weighted_avg_dist_km",
    "unweighted_avg_dist_km",
    "price_of_fairness_pct",
    "cov_1_0km_pct",
    "cov_1_5km_pct",
    "cov_2_0km_pct",
    "max_site_load_pct",
    "load_cv",
    "max_dist_km",
    "p95_dist_km",
    "weighted_gini_dist",
    "top20_vulnerable_avg_km",
)

_INPUT_NOTES: Mapping[str, str] = {
    "census_counts": "Zone census counts (population, elderly, lone-parent, income bands).",
    "hk1980_coords": "Zone and site coordinates in HK1980 grid metres.",
    "euclidean_distance_km": "Pairwise Euclidean distance in kilometres.",
    "need_weights": "Need_A through Need_Pop. Normalized census proxies, not food-insecurity counts.",
    "water_barrier_a_ij": (
        "Macro-region compatibility. Hong Kong Island and Islands assign only "
        "inside their own region. Kowloon and New Territories mainland may cross-assign."
    ),
    "p": "Number of halls opened.",
    "tau": "Policy load-concentration multiplier. The cap on need share per open site is tau/p.",
    "D_max": (
        "Policy cap on avoidable assigned distance, in kilometres. A zone whose "
        "nearest compatible hall is already farther than the cap is pinned to that hall."
    ),
    "district_quota": "Optional M3-Quota rule: at least one open site in each district. Used only when p >= 18.",
    "disruption_closures": "Policy unavailability scenarios. Not observed NGO or weather failure rates.",
}

_HEADLINE_MODELS: Tuple[str, ...] = (
    "M0",
    "M1-Raw",
    "M1-Geo",
    "M2",
    "M2-Load",
    "M3",
)


@dataclass
class PipelineResult:
    """In-memory state shared by milestone 1 and the milestone 2 sweeps."""

    paths: List[str] = field(default_factory=list)
    prepared: Optional[PreparedData] = None
    adapter: Optional[SolverAdapter] = None
    log: ValidationLog = field(default_factory=ValidationLog)
    diag_rows: List[Dict[str, Any]] = field(default_factory=list)
    results: Dict[str, SolveResult] = field(default_factory=dict)
    core_rows: List[Dict[str, Any]] = field(default_factory=list)
    l_min: Optional[float] = None
    l_max: Optional[float] = None
    l_min_uncap: Optional[float] = None
    provisional_d_max: Optional[float] = None
    headline_d_max: Optional[float] = None
    d_max_rule: str = "provisional_midpoint"
    m1_geo_obj: Optional[float] = None
    raw_obj: Optional[float] = None
    m3_cache: Dict[Tuple[Any, ...], SolveResult] = field(default_factory=dict)
    knee_dmax: Optional[float] = None
    frames: Dict[str, pd.DataFrame] = field(default_factory=dict)
    milestone: int = 1
    disruption_paragraph: str = ""
    # Headline M2 and M2-Load only. Other models keep adapter.time_limit_sec.
    headline_minimax_time_limit_sec: float = config.TIME_LIMIT_SEC


def _remember(state: PipelineResult, path: os.PathLike[str] | str) -> str:
    text = str(path)
    if text not in state.paths:
        state.paths.append(text)
    return text


def _write_table(state: PipelineResult, frame: pd.DataFrame, name: str) -> str:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / name
    frame.to_csv(path, index=False, na_rep="")
    state.frames[name] = frame
    return _remember(state, path)


def _flush_logs(state: PipelineResult) -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    diag_path = config.TABLES_DIR / "exp1_solver_diagnostics.csv"
    pd.DataFrame(state.diag_rows).to_csv(diag_path, index=False, na_rep="")
    _remember(state, diag_path)
    audit_path = config.TABLES_DIR / "validation_audit_log.csv"
    state.log.write_csv(audit_path)
    _remember(state, audit_path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (list, tuple, set)):
        return json.dumps(list(value))
    if isinstance(value, dict):
        return json.dumps(value)
    return value


def _diag(
    state: PipelineResult,
    model_name: str,
    result: SolveResult,
    *,
    p: int,
    need: str,
    experiment: str,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    notes: str = "",
) -> None:
    row = result_to_diag_row(
        model_name,
        result,
        p=p,
        need=need,
        d_max=d_max,
        tau=tau,
        notes=notes,
    )
    row = {"experiment": experiment, **row}
    state.diag_rows.append({key: _jsonable(val) for key, val in row.items()})


def _call_compute_metrics(
    prepared: PreparedData,
    result: SolveResult,
    *,
    need_col: str,
    reference_obj: Optional[float] = None,
    raw_obj: Optional[float] = None,
) -> Dict[str, Any]:
    """Call ``metrics.compute_metrics`` using whichever objective argument it exposes.

    The live module uses ``m1_geo_obj``. The agreed contract name is ``reference_obj``.
    ``raw_obj`` is forwarded only when the installed function accepts it.
    """
    fn = metrics.compute_metrics
    params = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {"need_col": need_col}
    if "reference_obj" in params:
        kwargs["reference_obj"] = reference_obj
    if "m1_geo_obj" in params:
        kwargs["m1_geo_obj"] = reference_obj
    if "raw_obj" in params:
        kwargs["raw_obj"] = raw_obj
    if "coverage_radii" in params:
        kwargs["coverage_radii"] = tuple(config.COVERAGE_RADII_KM)
    return dict(fn(prepared, result, **kwargs))


def _blank_unsolved(metrics_row: Dict[str, Any], result: SolveResult) -> Dict[str, Any]:
    if result.is_solved and result.x_sol:
        metrics_row["status"] = result.status
        return metrics_row
    for key in _ASSIGNMENT_KEYS:
        metrics_row[key] = None
    metrics_row["water_barrier_violations"] = None
    metrics_row["unserved_zones"] = None
    metrics_row["obj_value"] = None
    metrics_row["status"] = result.status
    return metrics_row


def _performance_row(
    prepared: PreparedData,
    result: SolveResult,
    *,
    model: str,
    p: int,
    need_col: str,
    reference_obj: Optional[float],
    raw_obj: Optional[float],
    d_max: Optional[float],
    tau: Optional[float],
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    measured = _blank_unsolved(
        _call_compute_metrics(
            prepared,
            result,
            need_col=need_col,
            reference_obj=reference_obj,
            raw_obj=raw_obj,
        ),
        result,
    )
    row: Dict[str, Any] = {
        "model": model,
        "p": p,
        "need": need_col,
        "tau": tau,
        "D_max": d_max,
        "solver_package": result.solver_package,
        "runtime_sec": result.runtime_sec,
        "best_bound": result.best_bound,
        "mip_gap_pct": result.mip_gap_pct,
    }
    row.update(measured)
    if extra:
        row.update(dict(extra))
    if result.is_solved and result.x_sol:
        row["effective_L"] = float(effective_worst_case(prepared, result.x_sol))
    else:
        row["effective_L"] = None
    return row


def _guard(package: str, fn: Callable[[], SolveResult], need_col: str) -> SolveResult:
    """Run one solve. An infeasible model or a raised solver error becomes a row, not a crash."""
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001 — sweep must continue
        result = SolveResult(
            solver_package=package,
            status="INFEASIBLE",
            obj_value=None,
            best_bound=None,
            mip_gap_pct=None,
            runtime_sec=0.0,
            extras={"error": f"{type(exc).__name__}: {exc}"},
        )
    result.extras["need_col"] = need_col
    return result


def _infeasible(package: str, need_col: str, note: str) -> SolveResult:
    return SolveResult(
        solver_package=package,
        status="INFEASIBLE",
        obj_value=None,
        best_bound=None,
        mip_gap_pct=None,
        runtime_sec=0.0,
        extras={"need_col": need_col, "error": note},
    )


def _validate(
    state: PipelineResult,
    result: SolveResult,
    *,
    model_name: str,
    p: int,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    require_geo: bool = False,
) -> bool:
    assert state.prepared is not None
    try:
        return validate_solution(
            state.prepared,
            result,
            model_name=model_name,
            p=p,
            log=state.log,
            d_max=d_max,
            tau=tau if tau is not None and math.isfinite(tau) else None,
            require_geo=require_geo,
        )
    except Exception as exc:  # noqa: BLE001 — validation must not abort a sweep
        state.log.add(
            "validate_solution",
            model_name,
            "FAIL",
            f"validator raised {type(exc).__name__}: {exc}",
        )
        return False


def _model_tag(
    name: str,
    p: int,
    need: str,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
) -> str:
    tag = f"{name}|p={p}|{need}"
    if d_max is not None:
        tag += f"|D={d_max:.4f}"
    if tau is not None:
        tau_txt = "inf" if isinstance(tau, float) and math.isinf(tau) else f"{tau:g}"
        tag += f"|tau={tau_txt}"
    return tag


def _extract_l(prepared: PreparedData, result: SolveResult) -> Optional[float]:
    """Effective worst-case of a solved assignment.

    A zone already within 1e-6 km of its nearest compatible hall does not raise L.
    """
    if not result.is_solved:
        return None
    if result.x_sol:
        return float(effective_worst_case(prepared, result.x_sol))
    raw = result.extras.get("effective_L", result.extras.get("L"))
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value != value or not math.isfinite(value):
        return None
    return value


def _calibrate(
    state: PipelineResult,
    l_min: Optional[float],
    l_max: Optional[float],
    *,
    context: str,
) -> Optional[float]:
    if l_min is None or l_max is None or not (
        math.isfinite(l_min) and math.isfinite(l_max)
    ):
        state.log.add(
            "calibrate_d_max",
            context,
            "INFO",
            "L_min or L_max unavailable; D_max not set and M3 is recorded as INFEASIBLE",
        )
        return None
    if l_min > l_max + 1e-8:
        state.log.add(
            "calibrate_d_max",
            context,
            "INFO",
            (
                f"Load-capped L_min {l_min:.6f} exceeds M1-Geo assigned max {l_max:.6f}. "
                "The midpoint is still used. A time-limited minimax incumbent can sit above "
                "the M1-Geo assignment."
            ),
        )
    d_max = float(calibrate_d_max(l_min, l_max))
    mid = 0.5 * (float(l_min) + float(l_max))
    nearest = round(round(mid / config.D_MAX_ROUND_KM) * config.D_MAX_ROUND_KM, 10)
    lift = ""
    if d_max > nearest + 1e-8:
        lift = (
            f" Nearest {config.D_MAX_ROUND_KM:g} km grid point {nearest:.1f} is below "
            "L_min, so D_max is the next grid point that still admits the load-capped minimax."
        )
    state.log.add(
        "calibrate_d_max",
        context,
        "INFO",
        (
            f"L_min={l_min:.6f} (M2-Load tau={config.TAU_HEADLINE:g} effective L), "
            f"L_max={l_max:.6f} (M1-Geo effective worst-case), "
            f"D_max={d_max:.6f} (midpoint rounded to {config.D_MAX_ROUND_KM:g} km)."
            f"{lift}"
        ),
    )
    return d_max


def _log_audit(state: PipelineResult) -> None:
    assert state.prepared is not None
    for line in state.prepared.audit_log:
        status = "INFO" if line.startswith("INFO") else "PASS"
        state.log.add("data_audit", "data_prep", status, line)
    for key, kind in config.INPUT_CLASSIFICATION.items():
        state.log.add(
            "input_classification",
            key,
            "INFO",
            f"{kind}: {_INPUT_NOTES.get(key, '')}",
        )


def _check_district_quota(
    state: PipelineResult, result: SolveResult, model_name: str
) -> None:
    assert state.prepared is not None
    if not result.is_solved:
        return
    districts = state.prepared.sites.set_index(
        state.prepared.sites["site_id"].astype(str)
    )["district_clean"]
    opened = {str(districts.loc[j]) for j in result.y_sol if j in districts.index}
    required = set(districts.astype(str).unique())
    missing = sorted(required - opened)
    if missing:
        state.log.add(
            "check_district_quota",
            model_name,
            "FAIL",
            f"districts without an open site: {missing}",
        )
        return
    state.log.add(
        "check_district_quota",
        model_name,
        "PASS",
        f"all {len(required)} districts have at least one open site",
    )


def _m3_key(
    *,
    p: int,
    need: str,
    d_max: float,
    tau: float,
    quota: bool,
) -> Tuple[Any, ...]:
    tau_key = "inf" if math.isinf(tau) else round(float(tau), 6)
    return (int(p), str(need), round(float(d_max), 8), tau_key, bool(quota))


def _solve_m3(
    state: PipelineResult,
    *,
    p: int,
    d_max: float,
    need_col: str,
    tau: float,
    district_quota: bool,
    prepared: Optional[PreparedData] = None,
    use_cache: bool = True,
) -> SolveResult:
    assert state.adapter is not None
    data = state.prepared if prepared is None else prepared
    assert data is not None
    key = _m3_key(p=p, need=need_col, d_max=d_max, tau=tau, quota=district_quota)
    if use_cache and prepared is None and key in state.m3_cache:
        cached = state.m3_cache[key]
        cached.extras["need_col"] = need_col
        return cached
    result = _guard(
        state.adapter.package_label,
        lambda: solve_m3(
            state.adapter,
            data,
            p=p,
            d_max=d_max,
            need_col=need_col,
            tau=tau,
            district_quota=district_quota,
        ),
        need_col,
    )
    if use_cache and prepared is None:
        state.m3_cache[key] = result
    return result


def _assigned_distance_series(
    prepared: PreparedData, x_sol: Mapping[str, str]
) -> pd.Series:
    if not x_sol:
        return pd.Series(dtype=float)
    zones = pd.Index([str(i) for i in x_sol.keys()])
    sites = pd.Index([str(x_sol[i]) for i in x_sol.keys()])
    row_idx = prepared.dist_matrix.index.get_indexer(zones)
    col_idx = prepared.dist_matrix.columns.get_indexer(sites)
    if np.any(row_idx < 0) or np.any(col_idx < 0):
        raise KeyError("Assignment ids are missing from the distance matrix.")
    values = prepared.dist_matrix.to_numpy()[row_idx, col_idx]
    return pd.Series(values, index=zones, dtype=float)


def _site_load_table(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    need_col: str,
) -> pd.DataFrame:
    weights = weight_series(prepared, need_col)
    assignment = pd.Series({str(i): str(j) for i, j in x_sol.items()}, dtype="object")
    aligned = weights.reindex(assignment.index).astype(float)
    loads = aligned.groupby(assignment, sort=False).sum()
    table = loads.rename("load").rename_axis("site_id").reset_index()
    table["site_id"] = table["site_id"].astype(str)
    return table.sort_values(["load", "site_id"], ascending=[False, True], kind="mergesort")


def _top_load_sites(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    need_col: str,
    n_close: int,
) -> List[str]:
    table = _site_load_table(prepared, x_sol, need_col)
    return table["site_id"].head(int(n_close)).astype(str).tolist()


def choose_closures(
    open_sites: Sequence[str],
    site_region: Mapping[str, str],
    rng: np.random.Generator,
    n_close: int,
) -> Tuple[List[str], List[str]]:
    """Close ``n_close`` sites, keeping one site in each isolated macro-region when possible.

    Returns ``(closed_ids, protected_ids)``. Protection is a policy resilience rule
    for scenario 5b, not an estimate of which halls stay open in a real outage.
    """
    open_ids = [str(j) for j in open_sites]
    protected: List[str] = []
    for region in config.ISOLATED_REGIONS:
        members = sorted(j for j in open_ids if site_region.get(j) == region)
        if not members:
            continue
        protected.append(str(rng.choice(np.asarray(members, dtype=str))))
    protected_set = set(protected)
    closable = np.asarray(sorted(j for j in open_ids if j not in protected_set), dtype=str)
    n_take = min(int(n_close), int(closable.size))
    if n_take <= 0:
        return [], protected
    chosen = rng.choice(closable, size=n_take, replace=False)
    closed = sorted(str(j) for j in np.atleast_1d(chosen))
    return closed, protected


def reassign_after_closures(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    open_sites: Sequence[str],
    closed_sites: Sequence[str],
) -> Tuple[Dict[str, str], List[str]]:
    """Keep assignments to surviving sites. Reassign the rest to the nearest compatible survivor.

    A zone with no surviving compatible site is unserved. Assignments do not cross
    the water barrier.
    """
    closed = {str(j) for j in closed_sites}
    surviving = sorted(str(j) for j in open_sites if str(j) not in closed)
    kept: Dict[str, str] = {
        str(i): str(j) for i, j in x_sol.items() if str(j) not in closed
    }
    need = [
        str(z)
        for z in prepared.zones["zone_id"].astype(str).tolist()
        if z not in kept
    ]
    if not need:
        return kept, []
    if not surviving:
        return kept, need

    dist = prepared.dist_matrix.loc[need, surviving]
    compatible = prepared.a_matrix.loc[need, surviving].astype(bool)
    masked = dist.where(compatible)
    has_option = masked.notna().any(axis=1)
    unserved = [str(i) for i in masked.index[~has_option]]
    if bool(has_option.any()):
        nearest = masked.loc[has_option].idxmin(axis=1)
        for zone, site in nearest.items():
            kept[str(zone)] = str(site)

    # Safety net: a new assignment that is incompatible is unserved, not cross-water.
    new_zones = [z for z in need if z in kept]
    if new_zones:
        assigned = pd.Series({z: kept[z] for z in new_zones})
        row_idx = prepared.a_matrix.index.get_indexer(assigned.index)
        col_idx = prepared.a_matrix.columns.get_indexer(assigned.to_numpy())
        ok = prepared.a_matrix.to_numpy()[row_idx, col_idx].astype(bool)
        for zone, is_ok in zip(assigned.index.astype(str), ok):
            if not bool(is_ok):
                kept.pop(zone, None)
                unserved.append(zone)
    return kept, sorted(set(unserved))


def _mark_knee(rows: List[Dict[str, Any]]) -> Optional[float]:
    """Feasible tau=1.6 point closest to the utopia of best average distance and smallest D_max."""
    candidates: List[Tuple[int, float, float]] = []
    for i, row in enumerate(rows):
        curve_id = row.get("curve_id") or row.get("curve")
        if curve_id not in {"A_load_cap"}:
            continue
        if row.get("status") not in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}:
            continue
        weight_avg = row.get("weighted_avg_dist_km")
        d_max = row.get("D_max")
        if weight_avg is None or d_max is None:
            continue
        w_val = float(weight_avg)
        d_val = float(d_max)
        if not (math.isfinite(w_val) and math.isfinite(d_val)):
            continue
        candidates.append((i, w_val, d_val))
    if not candidates:
        return None
    weights = np.array([item[1] for item in candidates], dtype=float)
    distances = np.array([item[2] for item in candidates], dtype=float)
    w_span = float(weights.max() - weights.min())
    d_span = float(distances.max() - distances.min())
    w_norm = (
        np.zeros(len(candidates), dtype=float)
        if w_span <= 1e-12
        else (weights - weights.min()) / w_span
    )
    d_norm = (
        np.zeros(len(candidates), dtype=float)
        if d_span <= 1e-12
        else (distances - distances.min()) / d_span
    )
    utopia = np.sqrt(w_norm**2 + d_norm**2)
    best_k = min(
        range(len(candidates)),
        key=lambda k: (float(utopia[k]), float(distances[k]), float(weights[k]), candidates[k][0]),
    )
    for k, (idx, _w, _d) in enumerate(candidates):
        rows[idx]["utopia_distance"] = float(utopia[k])
    chosen = candidates[best_k][0]
    rows[chosen]["is_knee"] = True
    return float(rows[chosen]["D_max"])


def _pareto_legend(curve_id: str, tau_label: str) -> str:
    """Series name consumed by ``fig2_pareto_tradeoff_curve``."""
    if curve_id in {"A_load_cap", "uncap_Lmin_at_tau_1.6"}:
        return "tau=1.6"
    if curve_id == "B_no_load_cap":
        return "No load cap"
    if tau_label in {"tau=inf", "tau=infinity"}:
        return "No load cap"
    return tau_label


def _write_fig1(
    state: PipelineResult,
    out_path: os.PathLike[str] | str,
) -> str:
    assert state.prepared is not None
    panels = [
        {"title": name, "result": state.results[name]}
        for name in ("M0", "M1-Geo", "M3")
        if name in state.results
    ]
    if not panels:
        state.log.add("fig1", "visualize", "INFO", "fig1 skipped; no headline solutions")
        return ""
    note = visualize.fig1_spatial_network_map(state.prepared, panels, out_path)
    state.log.add("fig1_crs", "visualize", "INFO", str(note)[:1200])
    return str(out_path)


def _write_fig2(pareto_df: pd.DataFrame, out_path: os.PathLike[str] | str) -> str:
    visualize.fig2_pareto_tradeoff_curve(pareto_df, out_path)
    return str(out_path)


def _write_fig3(
    prepared: PreparedData,
    results_by_name: Mapping[str, SolveResult],
    out_path: os.PathLike[str] | str,
) -> str:
    visualize.fig3_access_distribution_comparison(prepared, results_by_name, out_path)
    return str(out_path)


def _district_delta_frame(
    prepared: PreparedData,
    m1_geo: SolveResult,
    m3: SolveResult,
    need_alt: Mapping[str, SolveResult],
) -> pd.DataFrame:
    def _means(x_sol: Mapping[str, str]) -> pd.Series:
        distances = _assigned_distance_series(prepared, x_sol)
        districts = (
            prepared.zones.assign(zone_id=prepared.zones["zone_id"].astype(str))
            .set_index("zone_id")["district_clean"]
            .reindex(distances.index)
        )
        frame = pd.DataFrame({"district_clean": districts, "dist": distances})
        return frame.groupby("district_clean")["dist"].mean().sort_index()

    base = _means(m1_geo.x_sol)
    alt = _means(m3.x_sol).reindex(base.index)
    frame = pd.DataFrame(
        {
            "district_clean": base.index.astype(str),
            "mean_dist_m1_geo": base.to_numpy(),
            "mean_dist_m3": alt.to_numpy(),
            "delta_avg_dist_km": (alt - base).to_numpy(),
        }
    )
    for label, result in need_alt.items():
        if result.is_solved and result.x_sol:
            delta = (_means(result.x_sol).reindex(base.index) - base).to_numpy()
            frame[f"delta_{label}_minus_m1_geo"] = delta
    return frame


def _write_fig4(
    prepared: PreparedData,
    m1_geo: SolveResult,
    m3: SolveResult,
    need_alt: Mapping[str, SolveResult],
    out_path: os.PathLike[str] | str,
) -> str:
    delta = _district_delta_frame(prepared, m1_geo, m3, need_alt)
    visualize.fig4_district_winners_losers(delta, out_path)
    return str(out_path)


def _cross_evaluate_rows(
    state: PipelineResult,
    result: SolveResult,
    *,
    solved_need: str,
    p: int,
    d_max: Optional[float],
    tau: Optional[float],
) -> List[Dict[str, Any]]:
    """Evaluate one fixed assignment under every need weight.

    Calls ``metrics.cross_evaluate`` when that contract is installed. Otherwise
    each weight is scored with ``compute_metrics`` on the same assignment.
    """
    assert state.prepared is not None
    weight_cols = list(config.NEED_COLUMNS)
    contract_raw: Optional[Mapping[str, Any]] = None
    fn = getattr(metrics, "cross_evaluate", None)
    if fn is None:
        state.log.add(
            "cross_evaluate",
            solved_need,
            "INFO",
            "metrics.cross_evaluate is not defined; scored each weight with compute_metrics",
        )
    else:
        try:
            contract_raw = fn(state.prepared, result.x_sol, weight_cols)
        except TypeError:
            contract_raw = fn(
                state.prepared, result.x_sol, weight_cols=weight_cols
            )
        except Exception as exc:  # noqa: BLE001
            state.log.add(
                "cross_evaluate",
                solved_need,
                "FAIL",
                f"cross_evaluate raised {type(exc).__name__}: {exc}",
            )
            contract_raw = None

    contract_by_need: Dict[str, Mapping[str, Any]] = {}
    if isinstance(contract_raw, Mapping):
        for col in weight_cols:
            payload = contract_raw.get(col)
            if isinstance(payload, Mapping):
                contract_by_need[col] = payload

    rows: List[Dict[str, Any]] = []
    for eval_need in weight_cols:
        synthetic = SolveResult(
            solver_package=result.solver_package,
            status=result.status,
            obj_value=None,
            best_bound=result.best_bound,
            mip_gap_pct=result.mip_gap_pct,
            runtime_sec=result.runtime_sec,
            y_sol=dict(result.y_sol),
            x_sol=dict(result.x_sol),
            extras={"need_col": eval_need, "unserved_zones": 0},
        )
        row = _performance_row(
            state.prepared,
            synthetic,
            model="M3",
            p=p,
            need_col=eval_need,
            reference_obj=None,
            raw_obj=None,
            d_max=d_max,
            tau=tau,
            extra={
                "solved_need": solved_need,
                "eval_need": eval_need,
                "notes": "Fixed M3 assignment cross-evaluated under this need weight.",
            },
        )
        # PoF against the Need_A M1-Geo objective is not meaningful under another weight.
        row["price_of_fairness_pct"] = None
        overlay = contract_by_need.get(eval_need)
        if overlay:
            for key, value in overlay.items():
                if key in {"solved_need", "eval_need", "model", "p"}:
                    continue
                row[key] = value
        rows.append(row)
    return rows


def _record_solve(
    state: PipelineResult,
    result: SolveResult,
    *,
    model: str,
    p: int,
    need_col: str,
    experiment: str,
    reference_obj: Optional[float],
    raw_obj: Optional[float],
    d_max: Optional[float],
    tau: Optional[float],
    require_geo: bool,
    notes: str,
    extra: Optional[Mapping[str, Any]] = None,
    check_quota: bool = False,
    validate_p: Optional[int] = None,
) -> Dict[str, Any]:
    tag = _model_tag(model, p, need_col, d_max=d_max, tau=tau)
    _validate(
        state,
        result,
        model_name=tag,
        p=p if validate_p is None else validate_p,
        d_max=d_max if model in {"M3", "M3-Quota"} else None,
        tau=tau if model in {"M2-Load", "M3", "M3-Quota"} else None,
        require_geo=require_geo,
    )
    if check_quota:
        _check_district_quota(state, result, tag)
    _diag(
        state,
        model,
        result,
        p=p,
        need=need_col,
        experiment=experiment,
        d_max=d_max,
        tau=tau,
        notes=notes,
    )
    print(
        f"[{experiment}] {tag} status={result.status} "
        f"obj={result.obj_value} runtime={result.runtime_sec:.2f}s",
        flush=True,
    )
    return _performance_row(
        state.prepared,  # type: ignore[arg-type]
        result,
        model=model,
        p=p,
        need_col=need_col,
        reference_obj=reference_obj,
        raw_obj=raw_obj,
        d_max=d_max,
        tau=tau,
        extra={"notes": notes, **dict(extra or {})},
    )


def _write_core(state: PipelineResult, name: str = "exp1_core_comparison.csv") -> str:
    return _write_table(state, pd.DataFrame(state.core_rows), name)


def _write_fig1_headline(state: PipelineResult) -> str:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / "fig1_spatial_network_map.png"
    produced = _write_fig1(state, path)
    if not produced:
        return ""
    return _remember(state, produced)


def run_milestone_1() -> PipelineResult:
    """Audit, headline solves at the provisional midpoint ``D_max``, fig1, and handover."""
    for folder in (
        config.OUTPUT_DIR,
        config.TABLES_DIR,
        config.FIGURES_DIR,
        config.CLEANED_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    state = PipelineResult(milestone=1)
    state.prepared = load_and_prepare(write_outputs=True)
    state.adapter = SolverAdapter()
    _log_audit(state)
    prepared = state.prepared
    adapter = state.adapter
    p = config.P_HEADLINE
    need = config.NEED_HEADLINE
    package = adapter.package_label

    def _one(
        model: str,
        fn: Callable[[], SolveResult],
        *,
        tau: Optional[float],
        d_max: Optional[float],
        require_geo: bool,
        notes: str,
        reference_obj: Optional[float],
        fallback_package: str,
    ) -> SolveResult:
        result = _guard(fallback_package, fn, need)
        state.results[model] = result
        row = _record_solve(
            state,
            result,
            model=model,
            p=p,
            need_col=need,
            experiment="milestone1",
            reference_obj=reference_obj,
            raw_obj=state.raw_obj,
            d_max=d_max,
            tau=tau,
            require_geo=require_geo,
            notes=notes,
            extra={"d_max_source": None, "minimax_L": _extract_l(prepared, result)},
        )
        state.core_rows.append(row)
        return result

    m0 = _one(
        "M0",
        lambda: solve_m0(prepared, p=p, need_col=need),
        tau=None,
        d_max=None,
        require_geo=False,
        notes=(
            "Highest-need-first greedy. A zone with no open compatible site uses the "
            "nearest open site and increments water_barrier_violations."
        ),
        reference_obj=None,
        fallback_package="heuristic-M0",
    )
    state.log.add(
        "water_barrier_fallback",
        "M0",
        "INFO",
        (
            "M0 may leave an isolated macro-region unopened and then cross the water "
            f"barrier. water_barrier_violations="
            f"{m0.extras.get('water_barrier_violations')}"
        ),
    )

    m1_raw = _one(
        "M1-Raw",
        lambda: solve_m1_raw(adapter, prepared, p=p, need_col=need),
        tau=None,
        d_max=None,
        require_geo=False,
        notes="Uncapacitated p-median on all Euclidean pairs. Harbour distortion, not the fairness reference.",
        reference_obj=None,
        fallback_package=package,
    )
    state.raw_obj = m1_raw.obj_value if m1_raw.is_solved else None

    m1_geo = _one(
        "M1-Geo",
        lambda: solve_m1_geo(adapter, prepared, p=p, need_col=need),
        tau=None,
        d_max=None,
        require_geo=True,
        notes="Geography-aware p-median. Price-of-fairness reference.",
        reference_obj=None,
        fallback_package=package,
    )
    state.m1_geo_obj = m1_geo.obj_value if m1_geo.is_solved else None
    state.l_max = _extract_l(prepared, m1_geo)
    # PoF for M1-Geo is zero once the reference exists. Rewrite that core row's reference.
    if state.core_rows:
        for row in state.core_rows:
            if row["model"] in {"M0", "M1-Raw", "M1-Geo"} and m1_geo.is_solved:
                refreshed = _performance_row(
                    prepared,
                    state.results[row["model"]],
                    model=row["model"],
                    p=p,
                    need_col=need,
                    reference_obj=state.m1_geo_obj,
                    raw_obj=state.raw_obj,
                    d_max=None,
                    tau=None,
                    extra={"notes": row.get("notes"), "d_max_source": None, "minimax_L": row.get("minimax_L")},
                )
                row.update(refreshed)

    saved_limit = float(adapter.time_limit_sec)
    adapter.time_limit_sec = 180.0
    state.headline_minimax_time_limit_sec = 180.0
    try:
        m2 = _one(
            "M2",
            lambda: solve_m2(adapter, prepared, p=p, need_col=need),
            tau=None,
            d_max=None,
            require_geo=True,
            notes=(
                "Uncapacitated minimax. L is the effective worst-case: a zone may exceed L "
                "only when it is already within 1e-6 km of its nearest compatible hall. "
                "Objective is L + 0.01 * need-weighted distance. Not used as L_min. "
                "This headline p=25 solve uses a 180-second time limit."
            ),
            reference_obj=state.m1_geo_obj,
            fallback_package=package,
        )
        state.l_min_uncap = _extract_l(prepared, m2)

        m2_load = _one(
            "M2-Load",
            lambda: solve_m2_load(
                adapter, prepared, p=p, need_col=need, tau=config.TAU_HEADLINE
            ),
            tau=config.TAU_HEADLINE,
            d_max=None,
            require_geo=True,
            notes=(
                f"Load-capped minimax at tau={config.TAU_HEADLINE:g}. "
                "Its effective L is L_min for M3 calibration. A zone pinned at its "
                "structural minimum does not raise L. The cap is a policy concentration "
                "bound on derived need share. This headline p=25 solve uses a 180-second "
                "time limit. A time-limit incumbent is a feasible upper bound, not a proven minimum."
            ),
            reference_obj=state.m1_geo_obj,
            fallback_package=package,
        )
        state.l_min = _extract_l(prepared, m2_load)
    finally:
        adapter.time_limit_sec = saved_limit
    state.provisional_d_max = _calibrate(
        state,
        state.l_min,
        state.l_max,
        context=f"M3|p={p}|{need}",
    )
    state.headline_d_max = state.provisional_d_max
    state.d_max_rule = "provisional_midpoint"

    if state.provisional_d_max is None:
        m3 = _infeasible(
            package,
            need,
            "D_max was not calibrated because L_min or L_max is missing.",
        )
    else:
        m3 = _solve_m3(
            state,
            p=p,
            d_max=state.provisional_d_max,
            need_col=need,
            tau=config.TAU_HEADLINE,
            district_quota=False,
        )
    state.results["M3"] = m3
    state.core_rows.append(
        _record_solve(
            state,
            m3,
            model="M3",
            p=p,
            need_col=need,
            experiment="milestone1",
            reference_obj=state.m1_geo_obj,
            raw_obj=state.raw_obj,
            d_max=state.provisional_d_max,
            tau=config.TAU_HEADLINE,
            require_geo=True,
            notes=(
                "Provisional M3. D_max is the midpoint of load-capped effective L_min "
                "and the M1-Geo effective L_max, rounded to 0.1 km and not below L_min. "
                "A zone whose nearest compatible hall exceeds D_max is pinned to that hall. "
                "Load cap tau/p is a policy concentration bound, not a meal or building capacity."
            ),
            extra={
                "d_max_source": "provisional_midpoint",
                "L_min": state.l_min,
                "L_max": state.l_max,
                "minimax_L": None,
            },
        )
    )
    for row in state.core_rows:
        row["L_min"] = state.l_min
        row["L_max"] = state.l_max

    run_closed_form_checks(adapter, prepared, need_col=need, log=state.log)
    _write_core(state)
    _write_fig1_headline(state)
    _write_handover(state)
    _flush_logs(state)
    return state


def _budget_sweep(state: PipelineResult) -> pd.DataFrame:
    assert state.prepared is not None and state.adapter is not None
    prepared = state.prepared
    adapter = state.adapter
    need = config.NEED_HEADLINE
    package = adapter.package_label
    rows: List[Dict[str, Any]] = []

    for p in config.P_SWEEP:
        reused_note = "Reused the milestone 1 solve."
        m0 = state.results.get("M0") if p == config.P_HEADLINE else None
        if m0 is None:
            m0 = _guard(package, lambda p=p: solve_m0(prepared, p=p, need_col=need), need)
        else:
            m0.extras["need_col"] = need
        m0_reused = p == config.P_HEADLINE and "M0" in state.results
        if not m0_reused:
            state.log.add(
                "water_barrier_fallback",
                _model_tag("M0", p, need),
                "INFO",
                f"water_barrier_violations={m0.extras.get('water_barrier_violations')}",
            )
        reference_holder: Dict[str, Optional[float]] = {"obj": None}

        def _append(
            model: str,
            result: SolveResult,
            *,
            tau: Optional[float],
            d_max: Optional[float],
            require_geo: bool,
            notes: str,
            reused: bool,
            check_quota: bool = False,
        ) -> None:
            minimax_l = _extract_l(prepared, result) if model in {"M2", "M2-Load"} else None
            if reused:
                print(
                    f"[exp2] {_model_tag(model, p, need, d_max, tau)} reused "
                    f"status={result.status}",
                    flush=True,
                )
                row = _performance_row(
                    prepared,
                    result,
                    model=model,
                    p=p,
                    need_col=need,
                    reference_obj=reference_holder["obj"],
                    raw_obj=None,
                    d_max=d_max,
                    tau=tau,
                    extra={"notes": f"{notes} {reused_note}", "minimax_L": minimax_l},
                )
            else:
                row = _record_solve(
                    state,
                    result,
                    model=model,
                    p=p,
                    need_col=need,
                    experiment="exp2_budget",
                    reference_obj=reference_holder["obj"],
                    raw_obj=None,
                    d_max=d_max,
                    tau=tau,
                    require_geo=require_geo,
                    notes=notes,
                    extra={"minimax_L": minimax_l},
                    check_quota=check_quota,
                )
            rows.append(row)

        _append(
            "M0",
            m0,
            tau=None,
            d_max=None,
            require_geo=False,
            notes=(
                "Budget sweep. water_barrier_violations counts macro-region fallback "
                "assignments. Coverage radii are metrics, not constraints."
            ),
            reused=m0_reused,
        )

        m1_reused = p == config.P_HEADLINE and "M1-Geo" in state.results
        m1_geo = state.results["M1-Geo"] if m1_reused else _guard(
            package,
            lambda p=p: solve_m1_geo(adapter, prepared, p=p, need_col=need),
            need,
        )
        _append(
            "M1-Geo",
            m1_geo,
            tau=None,
            d_max=None,
            require_geo=True,
            notes="Efficiency reference at this budget.",
            reused=m1_reused,
        )
        reference_holder["obj"] = m1_geo.obj_value if m1_geo.is_solved else None
        # Rebuild the M0 and M1-Geo rows now that the reference objective is known.
        for row in rows[-2:]:
            source = m0 if row["model"] == "M0" else m1_geo
            row.update(
                _performance_row(
                    prepared,
                    source,
                    model=row["model"],
                    p=p,
                    need_col=need,
                    reference_obj=reference_holder["obj"],
                    raw_obj=None,
                    d_max=None,
                    tau=None,
                    extra={
                        "notes": row.get("notes"),
                        "minimax_L": row.get("minimax_L"),
                    },
                )
            )

        m2_reused = p == config.P_HEADLINE and "M2" in state.results
        m2 = state.results["M2"] if m2_reused else _guard(
            package,
            lambda p=p: solve_m2(adapter, prepared, p=p, need_col=need),
            need,
        )
        _append(
            "M2",
            m2,
            tau=None,
            d_max=None,
            require_geo=True,
            notes="Uncapacitated minimax at this budget.",
            reused=m2_reused,
        )

        load_reused = p == config.P_HEADLINE and "M2-Load" in state.results
        m2_load = state.results["M2-Load"] if load_reused else _guard(
            package,
            lambda p=p: solve_m2_load(
                adapter, prepared, p=p, need_col=need, tau=config.TAU_HEADLINE
            ),
            need,
        )
        _append(
            "M2-Load",
            m2_load,
            tau=config.TAU_HEADLINE,
            d_max=None,
            require_geo=True,
            notes="Load-capped minimax. L_min for this budget's D_max.",
            reused=load_reused,
        )

        l_min = _extract_l(prepared, m2_load)
        l_max = _extract_l(prepared, m1_geo)
        d_max = _calibrate(state, l_min, l_max, context=f"exp2|p={p}")
        for row in rows:
            if row["p"] == p and row.get("L_min") is None:
                row["L_min"] = l_min
                row["L_max"] = l_max
                row["calibrated_D_max"] = d_max

        if d_max is None:
            m3 = _infeasible(package, need, "D_max unavailable at this budget.")
            m3_reused = False
        else:
            m3_key = _m3_key(
                p=p,
                need=need,
                d_max=d_max,
                tau=config.TAU_HEADLINE,
                quota=False,
            )
            m3_reused = m3_key in state.m3_cache
            m3 = _solve_m3(
                state,
                p=p,
                d_max=d_max,
                need_col=need,
                tau=config.TAU_HEADLINE,
                district_quota=False,
            )
        _append(
            "M3",
            m3,
            tau=config.TAU_HEADLINE,
            d_max=d_max,
            require_geo=True,
            notes="M3 at this budget's midpoint D_max and tau=1.6.",
            reused=m3_reused,
        )
        rows[-1]["L_min"] = l_min
        rows[-1]["L_max"] = l_max
        rows[-1]["calibrated_D_max"] = d_max

        if p >= 18:
            if d_max is None:
                quota = _infeasible(package, need, "D_max unavailable; M3-Quota not solved.")
            else:
                quota = _solve_m3(
                    state,
                    p=p,
                    d_max=d_max,
                    need_col=need,
                    tau=config.TAU_HEADLINE,
                    district_quota=True,
                )
            _append(
                "M3-Quota",
                quota,
                tau=config.TAU_HEADLINE,
                d_max=d_max,
                require_geo=True,
                notes="M3 plus one open site in each district. Recorded even when infeasible.",
                reused=False,
                check_quota=True,
            )
            rows[-1]["L_min"] = l_min
            rows[-1]["L_max"] = l_max
            rows[-1]["calibrated_D_max"] = d_max

    frame = pd.DataFrame(rows)
    _write_table(state, frame, "exp2_budget_sensitivity.csv")
    return frame


def _pareto(state: PipelineResult) -> pd.DataFrame:
    assert state.prepared is not None and state.adapter is not None
    prepared = state.prepared
    need = config.NEED_HEADLINE
    p = config.P_HEADLINE
    rows: List[Dict[str, Any]] = []

    def _curve_row(
        result: SolveResult,
        *,
        curve: str,
        tau_label: str,
        tau: float,
        d_max: float,
        notes: str,
        reused: bool,
    ) -> Dict[str, Any]:
        extra = {
            "curve_id": curve,
            "curve": _pareto_legend(curve, tau_label),
            "tau_label": tau_label,
            "is_knee": False,
            "utopia_distance": None,
            "L_min_load": state.l_min,
            "L_min_uncap": state.l_min_uncap,
            "L_max": state.l_max,
            "notes": notes,
        }
        if reused:
            return _performance_row(
                prepared,
                result,
                model="M3",
                p=p,
                need_col=need,
                reference_obj=state.m1_geo_obj,
                raw_obj=state.raw_obj,
                d_max=d_max,
                tau=tau,
                extra=extra,
            )
        return _record_solve(
            state,
            result,
            model="M3",
            p=p,
            need_col=need,
            experiment="exp3_pareto",
            reference_obj=state.m1_geo_obj,
            raw_obj=state.raw_obj,
            d_max=d_max,
            tau=tau,
            require_geo=True,
            notes=notes,
            extra=extra,
        )

    def _grid(lo: Optional[float], hi: Optional[float]) -> Optional[np.ndarray]:
        if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        lower = float(lo)
        upper = float(hi)
        # Do not walk below a known feasible incumbent. Those caps can be infeasible.
        if lower > upper + 1e-8:
            return np.array([lower], dtype=float)
        points = np.linspace(lower, upper, int(config.PARETO_N_POINTS))
        kept = points[points >= lower - 1e-8]
        if kept.size == 0:
            return None
        return kept

    def _solve_point(d_max: float, tau: float, notes: str, curve: str, tau_label: str) -> None:
        key = _m3_key(p=p, need=need, d_max=float(d_max), tau=tau, quota=False)
        reused = key in state.m3_cache
        result = _solve_m3(
            state,
            p=p,
            d_max=float(d_max),
            need_col=need,
            tau=tau,
            district_quota=False,
        )
        rows.append(
            _curve_row(
                result,
                curve=curve,
                tau_label=tau_label,
                tau=tau,
                d_max=float(d_max),
                notes=notes,
                reused=reused,
            )
        )

    grid_load = _grid(state.l_min, state.l_max)
    grid_uncap = _grid(state.l_min_uncap, state.l_max)
    if grid_load is None:
        rows.append(
            {
                "curve_id": "A_load_cap",
                "curve": "tau=1.6",
                "tau_label": "tau=1.6",
                "tau": config.TAU_HEADLINE,
                "model": "M3",
                "p": p,
                "need": need,
                "D_max": None,
                "status": "INFEASIBLE",
                "is_knee": False,
                "notes": "Curve A skipped because load-capped effective L_min or L_max is missing.",
                "weighted_avg_dist_km": None,
                "price_of_fairness_pct": None,
            }
        )
    else:
        for d_max in grid_load:
            _solve_point(
                float(d_max),
                config.TAU_HEADLINE,
                "Curve A. tau=1.6 on the effective D_max grid from the M2-Load incumbent to M1-Geo effective L_max. Caps below that incumbent are not solved.",
                "A_load_cap",
                "tau=1.6",
            )

    state.knee_dmax = _mark_knee(rows)
    if state.knee_dmax is None:
        state.log.add(
            "pareto_knee",
            "M3",
            "INFO",
            "No feasible tau=1.6 Pareto point. Headline D_max stays at the provisional midpoint.",
        )
        knee_for_tau = state.provisional_d_max
    else:
        state.log.add(
            "pareto_knee",
            "M3",
            "INFO",
            (
                "Knee is the feasible tau=1.6 point closest to the utopia of best "
                "need-weighted average distance and smallest effective D_max. "
                f"D_max={state.knee_dmax:.6f}"
            ),
        )
        knee_for_tau = state.knee_dmax

    if knee_for_tau is not None:
        for tau in config.TAU_SWEEP:
            label = "tau=inf" if math.isinf(tau) else f"tau={tau:g}"
            _solve_point(
                float(knee_for_tau),
                float(tau),
                f"Tau sweep at the knee D_max. {label}.",
                "tau_sweep",
                label,
            )

    if grid_uncap is None:
        rows.append(
            {
                "curve_id": "B_no_load_cap",
                "curve": "No load cap",
                "tau_label": "no load cap",
                "tau": float("inf"),
                "model": "M3",
                "p": p,
                "need": need,
                "D_max": None,
                "status": "INFEASIBLE",
                "is_knee": False,
                "notes": "Curve B skipped because uncapacitated M2 effective L or L_max is missing.",
                "weighted_avg_dist_km": None,
                "price_of_fairness_pct": None,
            }
        )
    else:
        for d_max in grid_uncap:
            _solve_point(
                float(d_max),
                float("inf"),
                "Curve B. No load cap. Effective D_max grid from uncapacitated M2 effective L to the M1-Geo effective L_max.",
                "B_no_load_cap",
                "no load cap",
            )

    for model, x_value in (
        ("M1-Geo", state.l_max),
        ("M2", state.l_min_uncap),
    ):
        reference = state.results.get(model)
        if reference is None or x_value is None or not reference.is_solved:
            continue
        rows.append(
            _performance_row(
                prepared,
                reference,
                model=model,
                p=p,
                need_col=need,
                reference_obj=state.m1_geo_obj,
                raw_obj=state.raw_obj,
                d_max=x_value,
                tau=None,
                extra={
                    "curve_id": "reference",
                    "curve": None,
                    "tau_label": model,
                    "is_knee": False,
                    "L_min_load": state.l_min,
                    "L_min_uncap": state.l_min_uncap,
                    "L_max": state.l_max,
                    "notes": (
                        "Reference marker. D_max here is the effective worst-case "
                        "(M1-Geo L_max or uncapacitated M2 L), not the raw maximum "
                        "assigned distance and not a solved cap."
                    ),
                },
            )
        )

    frame = pd.DataFrame(rows)
    _write_table(state, frame, "exp3_pareto_frontier.csv")
    return frame


def _refresh_headline(state: PipelineResult, provisional_path: str) -> None:
    """Point the headline M3, fig1, and core table at the knee when one exists."""
    assert state.prepared is not None
    p = config.P_HEADLINE
    need = config.NEED_HEADLINE
    if state.knee_dmax is None:
        state.headline_d_max = state.provisional_d_max
        state.d_max_rule = "provisional_midpoint"
        state.log.add(
            "headline_d_max",
            "M3",
            "INFO",
            "Headline keeps the provisional midpoint because the tau=1.6 knee is unavailable.",
        )
    else:
        state.headline_d_max = float(state.knee_dmax)
        state.d_max_rule = "pareto_knee"
        same = (
            state.provisional_d_max is not None
            and math.isclose(
                state.headline_d_max,
                state.provisional_d_max,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
        )
        knee_key = _m3_key(
            p=p,
            need=need,
            d_max=state.headline_d_max,
            tau=config.TAU_HEADLINE,
            quota=False,
        )
        already_knee = knee_key in state.m3_cache
        result = _solve_m3(
            state,
            p=p,
            d_max=state.headline_d_max,
            need_col=need,
            tau=config.TAU_HEADLINE,
            district_quota=False,
        )
        state.results["M3"] = result
        if not already_knee:
            _record_solve(
                state,
                result,
                model="M3",
                p=p,
                need_col=need,
                experiment="milestone2_headline_refresh",
                reference_obj=state.m1_geo_obj,
                raw_obj=state.raw_obj,
                d_max=state.headline_d_max,
                tau=config.TAU_HEADLINE,
                require_geo=True,
                notes="Headline M3 refreshed at the tau=1.6 Pareto knee.",
                extra={"d_max_source": "pareto_knee"},
            )
        state.log.add(
            "headline_d_max",
            "M3",
            "INFO",
            (
                f"Headline D_max is the Pareto knee at {state.headline_d_max:.6f} km. "
                f"Provisional midpoint was {state.provisional_d_max}. "
                + ("The two values match." if same else "The knee replaces the midpoint.")
            ),
        )

    refreshed: List[Dict[str, Any]] = []
    for row in state.core_rows:
        if row.get("model") == "M3":
            continue
        refreshed.append(row)
    m3 = state.results.get("M3")
    if m3 is not None:
        refreshed.append(
            _performance_row(
                state.prepared,
                m3,
                model="M3",
                p=p,
                need_col=need,
                reference_obj=state.m1_geo_obj,
                raw_obj=state.raw_obj,
                d_max=state.headline_d_max,
                tau=config.TAU_HEADLINE,
                extra={
                    "d_max_source": state.d_max_rule,
                    "L_min": state.l_min,
                    "L_max": state.l_max,
                    "notes": (
                        "Headline M3. "
                        + (
                            "D_max is the knee on the tau=1.6 curve."
                            if state.d_max_rule == "pareto_knee"
                            else "D_max remains the provisional midpoint."
                        )
                    ),
                },
            )
        )
    if state.headline_d_max is not None and p >= 18:
        quota_key = _m3_key(
            p=p,
            need=need,
            d_max=state.headline_d_max,
            tau=config.TAU_HEADLINE,
            quota=True,
        )
        already_quota = quota_key in state.m3_cache
        quota = _solve_m3(
            state,
            p=p,
            d_max=state.headline_d_max,
            need_col=need,
            tau=config.TAU_HEADLINE,
            district_quota=True,
        )
        state.results["M3-Quota"] = quota
        quota_extra = {
            "d_max_source": state.d_max_rule,
            "L_min": state.l_min,
            "L_max": state.l_max,
            "notes": "Headline district-quota variant at the same D_max as headline M3.",
        }
        if already_quota:
            refreshed.append(
                _performance_row(
                    state.prepared,
                    quota,
                    model="M3-Quota",
                    p=p,
                    need_col=need,
                    reference_obj=state.m1_geo_obj,
                    raw_obj=state.raw_obj,
                    d_max=state.headline_d_max,
                    tau=config.TAU_HEADLINE,
                    extra=quota_extra,
                )
            )
        else:
            refreshed.append(
                _record_solve(
                    state,
                    quota,
                    model="M3-Quota",
                    p=p,
                    need_col=need,
                    experiment="milestone2_headline_refresh",
                    reference_obj=state.m1_geo_obj,
                    raw_obj=state.raw_obj,
                    d_max=state.headline_d_max,
                    tau=config.TAU_HEADLINE,
                    require_geo=True,
                    notes=str(quota_extra["notes"]),
                    extra=quota_extra,
                    check_quota=True,
                )
            )
    state.core_rows = refreshed
    _write_core(state)
    _remember(state, provisional_path)
    _write_fig1_headline(state)


def _need_sensitivity(state: PipelineResult) -> pd.DataFrame:
    assert state.prepared is not None
    rows: List[Dict[str, Any]] = []
    p = config.P_HEADLINE
    d_max = state.headline_d_max
    tau = config.TAU_HEADLINE
    for need_col in config.NEED_COLUMNS:
        if d_max is None:
            result = _infeasible(
                state.adapter.package_label if state.adapter else "unknown",
                need_col,
                "Headline D_max is unavailable.",
            )
        elif need_col == config.NEED_HEADLINE and "M3" in state.results:
            result = state.results["M3"]
            result.extras["need_col"] = need_col
        else:
            result = _solve_m3(
                state,
                p=p,
                d_max=d_max,
                need_col=need_col,
                tau=tau,
                district_quota=False,
            )
        tag = _model_tag("M3", p, need_col, d_max=d_max, tau=tau)
        if not result.is_solved:
            _validate(
                state,
                result,
                model_name=tag,
                p=p,
                d_max=d_max,
                tau=tau,
                require_geo=True,
            )
            state.log.add(
                "need_sensitivity",
                tag,
                "INFO",
                f"status={result.status}; weight skipped and not cross-evaluated",
            )
            _diag(
                state,
                "M3",
                result,
                p=p,
                need=need_col,
                experiment="exp4a_need",
                d_max=d_max,
                tau=tau,
                notes="Infeasible need weight skipped.",
            )
            rows.append(
                _performance_row(
                    state.prepared,
                    result,
                    model="M3",
                    p=p,
                    need_col=need_col,
                    reference_obj=None,
                    raw_obj=None,
                    d_max=d_max,
                    tau=tau,
                    extra={
                        "solved_need": need_col,
                        "eval_need": None,
                        "notes": "Infeasible under this need weight. Cross-evaluation skipped.",
                    },
                )
            )
            print(f"[exp4a] {tag} status={result.status} skipped", flush=True)
            continue
        if need_col != config.NEED_HEADLINE:
            _record_solve(
                state,
                result,
                model="M3",
                p=p,
                need_col=need_col,
                experiment="exp4a_need",
                reference_obj=None,
                raw_obj=None,
                d_max=d_max,
                tau=tau,
                require_geo=True,
                notes="M3 re-solved at the headline D_max under this need weight.",
            )
        state.results[f"M3-{need_col}"] = result
        rows.extend(
            _cross_evaluate_rows(
                state,
                result,
                solved_need=need_col,
                p=p,
                d_max=d_max,
                tau=tau,
            )
        )
    frame = pd.DataFrame(rows)
    _write_table(state, frame, "exp4a_need_sensitivity.csv")
    return frame


def _site_filter(state: PipelineResult) -> pd.DataFrame:
    assert state.prepared is not None and state.adapter is not None
    prepared = state.prepared
    dropped = list(prepared.restricted_site_ids)
    filtered, kept_ids = filter_sites(prepared, drop_restricted=True)
    state.log.add(
        "site_filter",
        "candidate_sites",
        "INFO",
        (
            "Dropped sites with is_restricted_room_only from the only.*room regex. "
            f"site_ids={dropped}. No site id is hardcoded. Remaining sites={len(kept_ids)}."
        ),
    )
    p = config.P_HEADLINE
    need = config.NEED_HEADLINE
    d_max = state.headline_d_max
    rows: List[Dict[str, Any]] = []
    baseline_names = ("M1-Geo", "M3")
    for name in baseline_names:
        result = state.results.get(name)
        if result is None:
            continue
        rows.append(
            _performance_row(
                prepared,
                result,
                model=name,
                p=p,
                need_col=need,
                reference_obj=state.m1_geo_obj,
                raw_obj=state.raw_obj,
                d_max=state.headline_d_max if name == "M3" else None,
                tau=config.TAU_HEADLINE if name == "M3" else None,
                extra={
                    "candidate_set": "full",
                    "n_sites": int(len(prepared.sites)),
                    "dropped_site_ids": "",
                    "notes": "Baseline on the full candidate set.",
                },
            )
        )

    m1 = _guard(
        state.adapter.package_label,
        lambda: solve_m1_geo(state.adapter, filtered, p=p, need_col=need),
        need,
    )
    # Validation uses the filtered candidate set. Zones are unchanged.
    saved_prepared = state.prepared
    state.prepared = filtered
    try:
        rows.append(
            _record_solve(
                state,
                m1,
                model="M1-Geo",
                p=p,
                need_col=need,
                experiment="exp4b_site_filter",
                reference_obj=state.m1_geo_obj,
                raw_obj=None,
                d_max=None,
                tau=None,
                require_geo=True,
                notes=(
                    "M1-Geo after dropping restricted-room sites flagged by only.*room. "
                    f"Dropped {dropped}."
                ),
                extra={
                    "candidate_set": "drop_restricted",
                    "n_sites": int(len(filtered.sites)),
                    "dropped_site_ids": ";".join(str(s) for s in dropped),
                },
            )
        )
        if d_max is None:
            m3 = _infeasible(state.adapter.package_label, need, "Headline D_max unavailable.")
        else:
            m3 = _solve_m3(
                state,
                p=p,
                d_max=d_max,
                need_col=need,
                tau=config.TAU_HEADLINE,
                district_quota=False,
                prepared=filtered,
                use_cache=False,
            )
        rows.append(
            _record_solve(
                state,
                m3,
                model="M3",
                p=p,
                need_col=need,
                experiment="exp4b_site_filter",
                reference_obj=state.m1_geo_obj,
                raw_obj=None,
                d_max=d_max,
                tau=config.TAU_HEADLINE,
                require_geo=True,
                notes=(
                    "M3 on the reduced candidate set. D_max and tau are held at the headline "
                    "values and are not recalibrated. price_of_fairness_pct uses the full-set "
                    "M1-Geo objective. The load cap remains a policy concentration bound."
                ),
                extra={
                    "candidate_set": "drop_restricted",
                    "n_sites": int(len(filtered.sites)),
                    "dropped_site_ids": ";".join(str(s) for s in dropped),
                },
            )
        )
    finally:
        state.prepared = saved_prepared
    state.results["M1-Geo-filtered"] = m1
    state.results["M3-filtered"] = m3
    frame = pd.DataFrame(rows)
    _write_table(state, frame, "exp4b_site_filter.csv")
    return frame


def _served_average(
    prepared: PreparedData, x_sol: Mapping[str, str], need_col: str
) -> Tuple[Optional[float], float, int]:
    if not x_sol:
        return None, 0.0, 0
    distances = _assigned_distance_series(prepared, x_sol)
    weights = weight_series(prepared, need_col).reindex(distances.index).astype(float)
    mass = float(weights.sum())
    if mass <= 0:
        return None, mass, int(len(distances))
    average = float(np.sum(weights.to_numpy() * distances.to_numpy()) / mass)
    return average, mass, int(len(distances))


def _post_closure_peak_load_pct(
    prepared: PreparedData,
    x_sol: Mapping[str, str],
    need_col: str,
) -> Optional[float]:
    """Largest share of territory-wide need absorbed by one surviving hall, in percent."""
    if not x_sol:
        return None
    weights = weight_series(prepared, need_col)
    weights.index = weights.index.astype(str)
    total = float(weights.sum())
    if total <= 0:
        return None
    assigned = pd.Series({str(zone): str(site) for zone, site in x_sol.items()}, dtype="object")
    zone_weight = weights.reindex(assigned.index).astype(float).fillna(0.0)
    loads = zone_weight.groupby(assigned.to_numpy(), sort=False).sum()
    if loads.empty:
        return None
    return 100.0 * float(loads.max()) / total


def _disruption_metrics_row(
    state: PipelineResult,
    *,
    scenario: str,
    stat: str,
    model: str,
    base: SolveResult,
    x_sol: Mapping[str, str],
    surviving: Sequence[str],
    closed: Sequence[str],
    protected: Sequence[str],
    unserved: Sequence[str],
    trial: Optional[int],
    notes: str,
) -> Dict[str, Any]:
    assert state.prepared is not None
    need = config.NEED_HEADLINE
    synthetic = SolveResult(
        solver_package="policy-reassignment",
        status="OPTIMAL",
        obj_value=None,
        best_bound=None,
        mip_gap_pct=None,
        runtime_sec=0.0,
        y_sol={str(j): 1 for j in surviving},
        x_sol={str(i): str(j) for i, j in x_sol.items()},
        extras={
            "need_col": need,
            "unserved_zones": int(len(unserved)),
            "water_barrier_violations": 0,
        },
    )
    measured = _blank_unsolved(
        _call_compute_metrics(
            state.prepared,
            synthetic,
            need_col=need,
            reference_obj=None,
            raw_obj=None,
        ),
        synthetic,
    )
    served_avg, served_mass, served_n = _served_average(state.prepared, x_sol, need)
    peak_pct = _post_closure_peak_load_pct(state.prepared, x_sol, need)
    weights = weight_series(state.prepared, need)
    unserved_share = (
        float(weights.reindex(list(unserved)).fillna(0.0).sum()) if unserved else 0.0
    )
    base_avg = None
    if base.is_solved and base.x_sol:
        base_avg, _, _ = _served_average(state.prepared, base.x_sol, need)
    return {
        "scenario": scenario,
        "stat": stat,
        "model": model,
        "trial": trial,
        "seed": config.DISRUPTION_SEED,
        "n_closed": int(len(closed)),
        "closed_site_ids": ";".join(closed),
        "protected_site_ids": ";".join(protected),
        "n_surviving": int(len(surviving)),
        "unserved_need_share": unserved_share,
        "served_zones": served_n,
        "served_need_share": served_mass,
        "served_weighted_avg_dist_km": served_avg,
        "baseline_weighted_avg_dist_km": base_avg,
        "delta_served_weighted_avg_km": (
            None if served_avg is None or base_avg is None else served_avg - base_avg
        ),
        **measured,
        "status": "OPTIMAL",
        "unserved_zones": int(len(unserved)),
        "post_closure_peak_load_pct": peak_pct,
        "notes": notes,
    }


def _disruption(state: PipelineResult) -> pd.DataFrame:
    assert state.prepared is not None
    prepared = state.prepared
    need = config.NEED_HEADLINE
    site_region = (
        prepared.sites.assign(site_id=prepared.sites["site_id"].astype(str))
        .set_index("site_id")["macro_region"]
        .astype(str)
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    note_5a = (
        "Scenario 5a closes the three highest-load open sites and reassigns affected "
        "zones to the nearest surviving compatible site. Zones with no compatible "
        "survivor are unserved. This is a policy unavailability rule, not an observed "
        "failure rate, and it does not assign across the water barrier. The load cap "
        "is not re-imposed. post_closure_peak_load_pct is the largest share of "
        "territory-wide need absorbed by one surviving hall after reassignment."
    )
    note_5b = (
        f"Scenario 5b closes {config.DISRUPTION_CLOSE_COUNT} of the open sites over "
        f"{config.DISRUPTION_N_TRIALS} trials with seed {config.DISRUPTION_SEED}, "
        "keeping one site in each isolated macro-region when possible. Unserved zones "
        "are those with no compatible survivor. post_closure_peak_load_pct is recorded "
        "for every trial and for the mean and worst summaries. Policy scenario, not an NGO failure rate."
    )
    plans = {
        name: state.results[name]
        for name in ("M1-Geo", "M3")
        if name in state.results and state.results[name].is_solved and state.results[name].x_sol
    }
    for name, result in plans.items():
        base_avg, base_mass, base_n = _served_average(prepared, result.x_sol, need)
        base_metrics = _call_compute_metrics(
            prepared,
            result,
            need_col=need,
            reference_obj=state.m1_geo_obj,
            raw_obj=state.raw_obj,
        )
        rows.append(
            {
                "scenario": "0_baseline",
                "stat": "baseline",
                "model": name,
                "trial": None,
                "seed": config.DISRUPTION_SEED,
                "n_closed": 0,
                "closed_site_ids": "",
                "protected_site_ids": "",
                "n_surviving": len(result.y_sol),
                "unserved_zones": 0,
                "unserved_need_share": 0.0,
                "served_zones": base_n,
                "served_need_share": base_mass,
                "served_weighted_avg_dist_km": base_avg,
                "baseline_weighted_avg_dist_km": base_avg,
                "delta_served_weighted_avg_km": 0.0,
                "post_closure_peak_load_pct": None,
                "status": result.status,
                "notes": "Fixed open set before the policy closures. Peak load after a closure is on the 5a and 5b rows.",
                **base_metrics,
            }
        )
        closed = _top_load_sites(
            prepared, result.x_sol, need, config.DISRUPTION_TOP_LOAD_CLOSE
        )
        surviving = [j for j in result.y_sol if j not in set(closed)]
        x_new, unserved = reassign_after_closures(
            prepared, result.x_sol, list(result.y_sol), closed
        )
        rows.append(
            _disruption_metrics_row(
                state,
                scenario="5a_targeted_hub",
                stat="scenario",
                model=name,
                base=result,
                x_sol=x_new,
                surviving=surviving,
                closed=closed,
                protected=[],
                unserved=unserved,
                trial=None,
                notes=note_5a,
            )
        )
        state.log.add(
            "disruption_5a",
            name,
            "INFO",
            (
                f"closed={closed}; unserved_zones={len(unserved)}; "
                f"post_closure_peak_load_pct="
                f"{rows[-1].get('post_closure_peak_load_pct')}"
            ),
        )

        rng = np.random.default_rng(config.DISRUPTION_SEED)
        for trial in range(config.DISRUPTION_N_TRIALS):
            closed_b, protected = choose_closures(
                list(result.y_sol),
                site_region,
                rng,
                config.DISRUPTION_CLOSE_COUNT,
            )
            surviving_b = [j for j in result.y_sol if j not in set(closed_b)]
            x_b, unserved_b = reassign_after_closures(
                prepared, result.x_sol, list(result.y_sol), closed_b
            )
            rows.append(
                _disruption_metrics_row(
                    state,
                    scenario="5b_trial",
                    stat="trial",
                    model=name,
                    base=result,
                    x_sol=x_b,
                    surviving=surviving_b,
                    closed=closed_b,
                    protected=protected,
                    unserved=unserved_b,
                    trial=trial,
                    notes=note_5b,
                )
            )
        state.log.add(
            "disruption_5b",
            name,
            "INFO",
            (
                f"{config.DISRUPTION_N_TRIALS} trials, seed {config.DISRUPTION_SEED}, "
                f"close {config.DISRUPTION_CLOSE_COUNT}, protect one site in each isolated "
                "macro-region when that region has an open site."
            ),
        )

    frame = pd.DataFrame(rows)
    if not frame.empty and "scenario" in frame.columns:
        trials = frame[frame["scenario"] == "5b_trial"]
        summary_rows: List[Dict[str, Any]] = []
        metric_cols = [
            "served_weighted_avg_dist_km",
            "max_dist_km",
            "cov_1_0km_pct",
            "cov_1_5km_pct",
            "cov_2_0km_pct",
            "max_site_load_pct",
            "unserved_zones",
            "unserved_need_share",
            "delta_served_weighted_avg_km",
            "post_closure_peak_load_pct",
        ]
        worst_is_min = {"cov_1_0km_pct", "cov_1_5km_pct", "cov_2_0km_pct"}
        for model, sub in trials.groupby("model"):
            base_avg = sub["baseline_weighted_avg_dist_km"].dropna()
            baseline_value = float(base_avg.iloc[0]) if not base_avg.empty else None
            for stat, reducer in (("mean", "mean"), ("worst", "worst")):
                payload: Dict[str, Any] = {
                    "scenario": "5b_summary",
                    "stat": stat,
                    "model": model,
                    "trial": None,
                    "seed": config.DISRUPTION_SEED,
                    "n_closed": config.DISRUPTION_CLOSE_COUNT,
                    "closed_site_ids": "",
                    "protected_site_ids": "",
                    "n_surviving": None,
                    "status": "OPTIMAL",
                    "notes": (
                        "Mean or worst value across the 5b trials. Worst is the maximum, "
                        "except coverage, where worst is the minimum. Policy scenario."
                    ),
                    "baseline_weighted_avg_dist_km": baseline_value,
                }
                for col in metric_cols:
                    if col not in sub.columns:
                        payload[col] = None
                        continue
                    series = pd.to_numeric(sub[col], errors="coerce")
                    if reducer == "mean":
                        payload[col] = float(series.mean()) if series.notna().any() else None
                    elif col in worst_is_min:
                        payload[col] = float(series.min()) if series.notna().any() else None
                    else:
                        payload[col] = float(series.max()) if series.notna().any() else None
                summary_rows.append(payload)
        if summary_rows:
            frame = pd.concat([frame, pd.DataFrame(summary_rows)], ignore_index=True)
    _write_table(state, frame, "exp5_disruption_resilience.csv")
    state.disruption_paragraph = _disruption_surge_paragraph(frame)
    return frame


def _disruption_value(
    frame: pd.DataFrame,
    scenario: str,
    model: str,
    column: str,
    stat: Optional[str] = None,
) -> Optional[float]:
    if frame.empty or column not in frame.columns:
        return None
    sub = frame[(frame["scenario"] == scenario) & (frame["model"] == model)]
    if stat is not None and "stat" in sub.columns:
        sub = sub[sub["stat"] == stat]
    if sub.empty:
        return None
    values = pd.to_numeric(sub[column], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.iloc[0])


def _fmt_peak(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "unavailable"
    return f"{value:.1f}%"


def _disruption_surge_paragraph(frame: pd.DataFrame) -> str:
    """One comparison of M1-Geo and M3 crowding after the policy closures."""
    m1 = _disruption_value(frame, "5a_targeted_hub", "M1-Geo", "post_closure_peak_load_pct", "scenario")
    m3 = _disruption_value(frame, "5a_targeted_hub", "M3", "post_closure_peak_load_pct", "scenario")
    if m1 is None and m3 is None:
        return ""
    if m1 is not None and m3 is not None:
        gap = m3 - m1
        if gap <= -0.15:
            relation = (
                f"M3's load cap leaves the busiest surviving hall {abs(gap):.1f} percentage points "
                "less crowded than under M1-Geo."
            )
        elif gap >= 0.15:
            relation = (
                f"M3 does not relieve that surge: its busiest surviving hall holds {gap:.1f} "
                "percentage points more of Need_A than M1-Geo's."
            )
        else:
            relation = (
                "The two open sets leave essentially the same post-closure peak, so the load cap "
                "does not materially change surge crowding after this closure."
            )
    else:
        relation = "One of the two headline plans has no solved open set to close."
    m1_mean = _disruption_value(frame, "5b_summary", "M1-Geo", "post_closure_peak_load_pct", "mean")
    m3_mean = _disruption_value(frame, "5b_summary", "M3", "post_closure_peak_load_pct", "mean")
    m1_worst = _disruption_value(frame, "5b_summary", "M1-Geo", "post_closure_peak_load_pct", "worst")
    m3_worst = _disruption_value(frame, "5b_summary", "M3", "post_closure_peak_load_pct", "worst")
    return (
        "After scenario 5a closes the three highest-load halls and reassigns zones inside the water barrier, "
        f"the busiest surviving hall absorbs {_fmt_peak(m1)} of territory-wide Need_A under M1-Geo and "
        f"{_fmt_peak(m3)} under M3. {relation} "
        f"Across the 5b trials, the mean post-closure peak is {_fmt_peak(m1_mean)} for M1-Geo and "
        f"{_fmt_peak(m3_mean)} for M3; the worst trial reaches {_fmt_peak(m1_worst)} and {_fmt_peak(m3_worst)}."
    )


def _write_m2_figures(state: PipelineResult, pareto_df: pd.DataFrame) -> None:
    assert state.prepared is not None
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig2 = config.FIGURES_DIR / "fig2_pareto_tradeoff_curve.png"
    _remember(state, _write_fig2(pareto_df, fig2))

    access = {
        name: state.results[name]
        for name in ("M0", "M1-Raw", "M1-Geo", "M2", "M3")
        if name in state.results and state.results[name].is_solved
    }
    fig3 = config.FIGURES_DIR / "fig3_access_distribution_comparison.png"
    _remember(state, _write_fig3(state.prepared, access, fig3))

    m1_geo = state.results.get("M1-Geo")
    m3 = state.results.get("M3")
    if (
        m1_geo is not None
        and m3 is not None
        and m1_geo.is_solved
        and m3.is_solved
        and m1_geo.x_sol
        and m3.x_sol
    ):
        need_alt = {
            label: state.results[key]
            for label, key in (("Need_B", "M3-Need_B"), ("Need_C", "M3-Need_C"))
            if key in state.results and state.results[key].is_solved
        }
        fig4 = config.FIGURES_DIR / "fig4_district_winners_losers.png"
        _remember(
            state,
            _write_fig4(state.prepared, m1_geo, m3, need_alt, fig4),
        )
    else:
        state.log.add(
            "fig4",
            "M3",
            "INFO",
            "fig4 skipped because headline M1-Geo or M3 has no solved assignment.",
        )


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return ""
        if math.isinf(number):
            return "inf"
        return f"{number:.{digits}f}"
    return str(value).replace("|", "/").replace("\n", " ")


def _md_table(headers: Sequence[str], records: Sequence[Sequence[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(_fmt(cell) if not isinstance(cell, str) else cell.replace("|", "/") for cell in row) + " |"
        for row in records
    ]
    return "\n".join([head, rule, *body])


def _write_handover(state: PipelineResult) -> str:
    assert state.prepared is not None and state.adapter is not None
    prepared = state.prepared
    weights = weight_series(prepared, config.NEED_HEADLINE)
    max_share = float(weights.max())
    cap = config.TAU_HEADLINE / float(config.P_HEADLINE)
    class_rows = [
        (key, config.INPUT_CLASSIFICATION[key], _INPUT_NOTES.get(key, ""))
        for key in config.INPUT_CLASSIFICATION
    ]
    solve_rows = []
    for model in list(_HEADLINE_MODELS) + ["M3-Quota"]:
        result = state.results.get(model)
        if result is None:
            continue
        solve_rows.append(
            (
                model,
                result.status,
                _fmt(result.obj_value),
                _fmt(result.best_bound),
                _fmt(result.mip_gap_pct),
                _fmt(result.runtime_sec, 3),
                result.solver_package,
                str(len(result.y_sol)),
            )
        )
    nonoptimal = [
        row
        for row in state.diag_rows
        if row.get("status") not in {"OPTIMAL", None}
    ]
    problem_preview = [
        (
            row.get("experiment", ""),
            row.get("model", ""),
            row.get("p", ""),
            row.get("need", ""),
            _fmt(row.get("D_max")),
            _fmt(row.get("tau")),
            row.get("status", ""),
            str(row.get("notes", ""))[:180],
        )
        for row in nonoptimal
    ]
    open_lines = []
    for model in ("M0", "M1-Raw", "M1-Geo", "M2", "M2-Load", "M3", "M3-Quota"):
        result = state.results.get(model)
        if result is None or not result.y_sol:
            continue
        open_lines.append(f"- {model}: {', '.join(sorted(result.y_sol))}")

    status_counts = (
        pd.DataFrame(state.diag_rows)["status"].value_counts(dropna=False).to_dict()
        if state.diag_rows
        else {}
    )
    val_df = state.log.to_dataframe()
    val_counts = (
        val_df["status"].value_counts().to_dict() if not val_df.empty else {}
    )
    audit_lines = "\n".join(f"- {line}" for line in prepared.audit_log)
    structural = zone_structural_min(prepared)
    pinned_id = str(structural.idxmax())
    pinned_km = float(structural.loc[pinned_id])
    zone_names = (
        prepared.zones.assign(zone_id=prepared.zones["zone_id"].astype(str))
        .set_index("zone_id")["zone_name"]
    )
    site_names = (
        prepared.sites.assign(site_id=prepared.sites["site_id"].astype(str))
        .set_index("site_id")["site_name"]
    )
    dist_idx = prepared.dist_matrix.copy()
    dist_idx.index = dist_idx.index.astype(str)
    compat_idx = prepared.a_matrix.copy()
    compat_idx.index = compat_idx.index.astype(str)
    nearest_site = str(
        dist_idx.loc[pinned_id].where(compat_idx.loc[pinned_id].astype(bool)).idxmin()
    )
    pin_sentence = (
        f"The farthest structural minimum is {pinned_km:.2f} km at zone {pinned_id} "
        f"({zone_names.get(pinned_id, pinned_id)}), nearest compatible hall {nearest_site} "
        f"({site_names.get(nearest_site, nearest_site)}). "
        "The effective cap pins that zone to a hall within 1e-6 km of this minimum. "
        "It does not set L or D_max."
    )

    def _core_value(model: str, key: str) -> Optional[float]:
        for row in state.core_rows:
            if row.get("model") != model or row.get(key) is None:
                continue
            try:
                value = float(row[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                return value
        return None

    l_m1 = _core_value("M1-Geo", "effective_L")
    l_m2 = _core_value("M2", "effective_L")
    a_m1 = _core_value("M1-Geo", "weighted_avg_dist_km")
    a_m2 = _core_value("M2", "weighted_avg_dist_km")
    if None not in (l_m1, l_m2, a_m1, a_m2):
        assert l_m1 is not None and l_m2 is not None and a_m1 is not None and a_m2 is not None
        if abs(l_m1 - l_m2) <= 1e-3 and abs(a_m1 - a_m2) <= 1e-3:
            tie_sentence = (
                f"Uncapacitated M2 and M1-Geo share an effective worst-case of {_fmt(l_m1, 3)} km, "
                f"and their need-weighted averages match at {_fmt(a_m1, 3)} km."
            )
        elif abs(l_m1 - l_m2) <= 1e-3:
            tie_sentence = (
                f"Uncapacitated M2 and M1-Geo share an effective worst-case of {_fmt(l_m1, 3)} km, "
                f"but the need-weighted averages differ: M1-Geo {_fmt(a_m1, 4)} km, M2 {_fmt(a_m2, 4)} km. "
                "HiGHS was run at a 1e-6 relative gap with a secondary weight of 0.01, so this difference "
                "is larger than the optimality tolerance. The averages are reported as solved."
            )
        else:
            tie_sentence = (
                f"Uncapacitated M2 effective L is {_fmt(l_m2, 3)} km and M1-Geo effective L is "
                f"{_fmt(l_m1, 3)} km, so the averages are not required to match. "
                f"M2 average {_fmt(a_m2, 3)} km; M1-Geo average {_fmt(a_m1, 3)} km."
            )
    else:
        tie_sentence = "M1-Geo and uncapacitated M2 were not both available for the effective-L comparison."

    load_result = state.results.get("M2-Load")
    if load_result is None:
        load_bound_sentence = (
            "- M2-Load was not solved, so the tau=1.6 grid has no incumbent to start from."
        )
    elif load_result.status == "OPTIMAL":
        load_bound_sentence = (
            f"- M2-Load is OPTIMAL. Effective L {_fmt(state.l_min)} km is a proven load-capped minimum. "
            "The tau=1.6 Pareto grid starts at this value and does not go below it."
        )
    else:
        load_bound_sentence = (
            f"- M2-Load status is `{load_result.status}`. Effective L {_fmt(state.l_min)} km is the "
            "effective worst-case of that incumbent. It is a feasible upper bound, not a proven minimum. "
            f"MIP gap = {_fmt(load_result.mip_gap_pct)}%. "
            "The tau=1.6 Pareto grid starts at this incumbent and does not include a cap below it."
        )
    default_limit = float(state.adapter.time_limit_sec)
    headline_limit = float(state.headline_minimax_time_limit_sec)
    if abs(headline_limit - default_limit) > 1e-6:
        time_limit_sentence = (
            f"- Time limit: {default_limit:g} seconds. Headline M2 and M2-Load at p={config.P_HEADLINE} "
            f"used {headline_limit:g} seconds. Every other model stayed at {default_limit:g} seconds."
        )
    else:
        time_limit_sentence = f"- Time limit: {default_limit:g} seconds."

    rule_sentence = (
        "The headline uses the knee on the tau=1.6 Pareto curve."
        if state.d_max_rule == "pareto_knee"
        else "The headline uses the provisional midpoint. Milestone 2 replaces this with the knee when a feasible tau=1.6 point exists."
    )
    if state.milestone == 1:
        rule_sentence = (
            "This file is the milestone 1 handover. The headline D_max is the provisional "
            "midpoint. Milestone 2 replaces it with the knee on the tau=1.6 curve when that "
            "point exists, and keeps this run as exp1_core_comparison_provisional.csv."
        )

    lines = [
        "# Project F handover notes",
        "",
        "This note records a prescriptive screening run. The 115 HAD community halls are",
        "candidate sites, not verified pantries. Need weights are census proxies, not",
        "food-insecurity counts and not kilograms of food. The load cap is a policy",
        "concentration bound on the share of derived need assigned to one open site.",
        "It is not a meal limit, a kilogram limit, or a building capacity. Disruption",
        "closures are policy unavailability rules, not observed NGO failure rates.",
        "",
        "## Input classification",
        "",
        _md_table(("Input", "Class", "Meaning"), class_rows),
        "",
        "## Data audit",
        "",
        audit_lines,
        "",
        f"Restricted-room site ids from the `only.*room` regex: {prepared.restricted_site_ids}.",
        "The count is whatever the regex matches. The run does not assume one site and does not hardcode a site id.",
        "",
        "## Headline parameters",
        "",
        f"- Facility budget `p` = {config.P_HEADLINE} (assumed).",
        f"- Need weight = `{config.NEED_HEADLINE}` (derived): "
        "0.50 low-income share + 0.30 elderly share + 0.20 lone-parent share, then the composite is used as the zone weight.",
        f"- Load-cap multiplier `tau` = {config.TAU_HEADLINE:g} (assumed).",
        f"- Policy concentration bound `tau/p` = {cap:.6f} "
        f"({100 * cap:.3f}% of {config.NEED_HEADLINE}).",
        f"- Heaviest zone share of {config.NEED_HEADLINE} = {max_share:.6f} "
        f"({100 * max_share:.3f}%), computed from the prepared weights.",
        f"- `L_min` = {_fmt(state.l_min)} km. Effective worst-case from M2-Load at tau={config.TAU_HEADLINE:g}. "
        "A zone already at its structural minimum does not raise L.",
        load_bound_sentence,
        f"- `L_max` = {_fmt(state.l_max)} km. Effective worst-case of the M1-Geo assignment: the largest "
        "assigned distance among zones that are not already at their structural minimum. "
        "This is not the raw assigned distance of a structural pin.",
        f"- Uncapacitated M2 effective L = {_fmt(state.l_min_uncap)} km. "
        "The no-load-cap Pareto curve starts at this value. "
        "The tau=1.6 curve starts at load-capped L_min and does not go below that incumbent.",
        pin_sentence,
        f"- Provisional midpoint `D_max` = {_fmt(state.provisional_d_max)} km "
        f"(midpoint of effective L_min and L_max, rounded to {config.D_MAX_ROUND_KM:g} km, not below L_min).",
        f"- Knee `D_max` = {_fmt(state.knee_dmax)} km.",
        f"- Headline `D_max` = {_fmt(state.headline_d_max)} km.",
        f"- Headline rule = `{state.d_max_rule}`.",
        "",
        rule_sentence,
        "",
        "M1-Geo is the price-of-fairness reference. M1-Raw is reported as harbour distortion.",
        "Its cross-water assignments are counted in `water_barrier_violations` and are not a failed M1-Raw constraint.",
        "Coverage at 1.0, 1.5, and 2.0 km is a reported metric. It is not an extra constraint.",
        "A feasible M3 respects the effective distance cap, the load cap, and the water barrier. "
        "The comparison table's average kilometres are the need-weighted assigned distance, separate from L.",
        "Binary zone-to-site assignment is the model form.",
        "",
        "## Solver",
        "",
        f"- Auto-detect order: coptpy, then gurobipy, then PuLP-HiGHS.",
        f"- Selected package: {state.adapter.package_label} (backend key `{state.adapter.backend}`).",
        time_limit_sentence,
        f"- HiGHS `mip_rel_gap` = {config.MIP_REL_GAP:g}. Threads = {highs_thread_count()}.",
        f"- Minimax secondary weight = {config.M2_EPSILON:g} times the need-weighted average distance.",
        f"- {tie_sentence}",
        "- Status values: `OPTIMAL`, `FEASIBLE_AT_TIME_LIMIT`, `INFEASIBLE`.",
        "- An infeasible model writes `status=INFEASIBLE`, leaves assignment metrics blank, and the sweep continues.",
        "- M0 is a heuristic (`heuristic-M0`), not the MILP backend.",
        "- If M2 or M2-Load stops at the time limit, the reported effective L is the effective worst-case of that incumbent assignment, not a proven minimum. Calibration still uses it.",
        "",
        "### Headline solves",
        "",
        _md_table(
            ("Model", "Status", "Objective", "Best bound", "MIP gap %", "Runtime s", "Solver", "Open sites"),
            solve_rows,
        ),
        "",
        "### Open site ids",
        "",
        "\n".join(open_lines) if open_lines else "- No solved open set.",
        "",
        "### Solver-status counts in the diagnostics log",
        "",
        _md_table(
            ("Status", "Rows"),
            [(str(key), str(val)) for key, val in sorted(status_counts.items(), key=lambda item: str(item[0]))],
        ),
        "",
        "Non-optimal diagnostic rows, other than M0, are listed when the run recorded them.",
        "The full solver log is `outputs/tables/exp1_solver_diagnostics.csv`.",
        "",
    ]
    if problem_preview:
        lines.extend(
            [
                _md_table(
                    ("Experiment", "Model", "p", "Need", "D_max", "tau", "Status", "Notes"),
                    problem_preview,
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Validation",
            "",
            "Closed-form checks: p=1 on M1-Raw against the independent one-site enumeration, and p=115 on M1-Geo against the sum of each zone's need times its nearest compatible site. Results are the `closed_form_p1` and `closed_form_p_all` rows in the validation log.",
            "",
            _md_table(
                ("Validation status", "Rows"),
                [(str(key), str(val)) for key, val in sorted(val_counts.items())],
            ),
            "",
            "Log path: `outputs/tables/validation_audit_log.csv`.",
            "",
            "## Outputs",
            "",
        ]
    )
    for path in state.paths:
        lines.append(f"- `{path}`")
    lines.extend(
        [
            "",
            "## Language guardrails",
            "",
            "- Observed: census counts and HK1980 coordinates.",
            "- Derived: distances, need weights, district names, and the water-barrier matrix.",
            "- Assumed policy choices: `p`, `tau`, `D_max`, the district quota, and the closure scenarios.",
            "- Do not read a result as a meal quantity, a kilogram quantity, a building capacity, or an observed rate of food insecurity.",
            "- Do not read scenario 5a or 5b as an estimated NGO failure rate or an estimated black-rainstorm frequency.",
            "",
        ]
    )
    if state.milestone >= 2:
        lines.extend(
            [
                "## Milestone 2",
                "",
                f"- Budget sweep `p` in {config.P_SWEEP} for M0, M1-Geo, uncapacitated M2, load-capped M2, and M3.",
                "- At each budget, `L_min` is the M2-Load effective L at tau=1.6 and `L_max` is that budget's M1-Geo effective worst-case. `D_max` is the rounded midpoint.",
                "- M3-Quota is solved only for `p >= 18`. An infeasible quota is a blank-metric row.",
                f"- Pareto curve A, tau=1.6: {config.PARETO_N_POINTS} effective D_max values from the M2-Load incumbent (L_min) to the M1-Geo effective L_max. The grid does not start below that incumbent.",
                f"- Pareto curve B, no load cap: {config.PARETO_N_POINTS} effective D_max values from uncapacitated M2 effective L to the same L_max.",
                "- The knee is the feasible tau=1.6 point with the smallest normalized distance to the utopia of best need-weighted average distance and smallest effective D_max. Ties prefer the smaller D_max.",
                f"- Tau sweep at the knee D_max, including tau=1.6: {config.TAU_SWEEP}.",
                "- An infeasible grid point is logged as a CSV row and the sweep continues.",
                f"- Need re-solves at the headline D_max: {config.NEED_COLUMNS}. An infeasible weight is logged and skipped. Feasible assignments are cross-evaluated on every need weight.",
                "- Site filter: `filter_sites(..., drop_restricted=True)` using the restricted-room flag, then M1-Geo and M3 are re-solved. D_max is held fixed.",
                f"- Disruption 5a closes the top {config.DISRUPTION_TOP_LOAD_CLOSE} load sites of the fixed open set.",
                f"- Disruption 5b: {config.DISRUPTION_N_TRIALS} trials, seed {config.DISRUPTION_SEED}, close {config.DISRUPTION_CLOSE_COUNT} sites, keeping one site in each isolated macro-region when possible.",
                "- If a zone has no compatible surviving site, it is unserved. The reassignment does not cross the water barrier.",
                "- `post_closure_peak_load_pct` is the largest share of territory-wide need on one surviving hall after reassignment. It is written on every 5a row, every 5b trial, and the 5b mean and worst summaries.",
                "",
                state.disruption_paragraph,
                "",
                f"Headline D_max used after milestone 2: {_fmt(state.headline_d_max)} km via `{state.d_max_rule}`.",
                f"Provisional midpoint retained in `exp1_core_comparison_provisional.csv`: {_fmt(state.provisional_d_max)} km.",
                "",
            ]
        )
    path = config.OUTPUT_DIR / "handover_notes.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return _remember(state, path)


def run_milestone_2() -> PipelineResult:
    """Run milestone 1, then the full experiment matrix, and refresh the headline at the knee."""
    state = run_milestone_1()
    state.milestone = 2
    provisional_src = config.TABLES_DIR / "exp1_core_comparison.csv"
    provisional_dst = config.TABLES_DIR / "exp1_core_comparison_provisional.csv"
    shutil.copyfile(provisional_src, provisional_dst)
    _remember(state, provisional_dst)

    _budget_sweep(state)
    _flush_logs(state)
    pareto_df = _pareto(state)
    _flush_logs(state)
    _refresh_headline(state, str(provisional_dst))
    _need_sensitivity(state)
    _site_filter(state)
    _disruption(state)
    _write_m2_figures(state, pareto_df)
    _write_handover(state)
    _flush_logs(state)
    return state
