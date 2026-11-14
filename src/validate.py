"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Independent feasibility validation and closed-form sanity checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from . import config
from .data_prep import PreparedData, weight_series
from .models import (
    assigned_max_distance,
    closed_form_p1_raw,
    closed_form_p_all_geo,
    effective_cap_violations,
    solve_m1_geo,
    solve_m1_raw,
)
from .solver_adapter import SolveResult, SolverAdapter


@dataclass
class ValidationRecord:
    check_name: str
    model: str
    status: str  # PASS | FAIL | SKIP | INFO
    detail: str


@dataclass
class ValidationLog:
    records: List[ValidationRecord] = field(default_factory=list)

    def add(self, check_name: str, model: str, status: str, detail: str) -> None:
        self.records.append(
            ValidationRecord(check_name, model, status, detail)
        )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "check_name": r.check_name,
                    "model": r.model,
                    "status": r.status,
                    "detail": r.detail,
                }
                for r in self.records
            ]
        )

    def write_csv(self, path=None) -> None:
        path = path or (config.TABLES_DIR / "validation_audit_log.csv")
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)


def validate_solution(
    prepared: PreparedData,
    result: SolveResult,
    *,
    model_name: str,
    p: int,
    log: ValidationLog,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    need_col: Optional[str] = None,
    require_geo: bool = False,
) -> bool:
    """
    Assert feasibility only for OPTIMAL / FEASIBLE_AT_TIME_LIMIT.
    INFEASIBLE rows are logged and return False without raising.
    """
    if result.status == "INFEASIBLE":
        log.add(
            "solve_status",
            model_name,
            "INFO",
            "status=INFEASIBLE; assignment metrics left blank; assertions skipped",
        )
        return False

    if result.status not in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}:
        log.add(
            "solve_status",
            model_name,
            "FAIL",
            f"unexpected status={result.status}",
        )
        return False

    log.add("solve_status", model_name, "PASS", f"status={result.status}")

    zones = set(prepared.zones["zone_id"].astype(str))
    x_sol = result.x_sol
    y_sol = result.y_sol

    if set(x_sol.keys()) != zones or len(x_sol) != len(zones):
        log.add(
            "check_single_assignment",
            model_name,
            "FAIL",
            f"assigned {len(x_sol)} / {len(zones)} zones",
        )
        return False
    log.add("check_single_assignment", model_name, "PASS", "all zones assigned once")

    closed_hits = [i for i, j in x_sol.items() if j not in y_sol]
    if closed_hits:
        log.add(
            "check_no_closed_assignment",
            model_name,
            "FAIL",
            f"{len(closed_hits)} assignments to closed sites",
        )
        return False
    log.add("check_no_closed_assignment", model_name, "PASS", "no leakage to closed sites")

    n_open = len(y_sol)
    if n_open != int(p):
        log.add(
            "check_facility_budget",
            model_name,
            "FAIL",
            f"opened {n_open}, expected p={p}",
        )
        return False
    log.add("check_facility_budget", model_name, "PASS", f"exactly p={p} open")

    if d_max is not None:
        n_bad, worst_excess = effective_cap_violations(prepared, x_sol, float(d_max))
        raw_max = assigned_max_distance(prepared, x_sol)
        if n_bad:
            log.add(
                "check_distance_cap",
                model_name,
                "FAIL",
                (
                    f"{n_bad} assignments exceed max(D_max, structural minimum); "
                    f"worst excess={worst_excess:.6f} km; raw max={raw_max:.6f}; "
                    f"D_max={d_max}"
                ),
            )
            return False
        log.add(
            "check_distance_cap",
            model_name,
            "PASS",
            (
                f"effective cap holds for D_max={d_max}; "
                f"raw max assigned distance={raw_max:.6f} km "
                "(structural pins may exceed D_max)"
            ),
        )

    if tau is not None and tau == tau and abs(float(tau)) != float("inf"):
        col = (
            need_col
            or result.extras.get("need_col")
            or config.NEED_HEADLINE
        )
        w = weight_series(prepared, str(col))
        loads: Dict[str, float] = {j: 0.0 for j in y_sol}
        for i, j in x_sol.items():
            loads[j] = loads.get(j, 0.0) + float(w[i])
        max_load = max(loads.values()) if loads else 0.0
        cap = float(tau) / float(p)
        if max_load > cap + 1e-6:
            log.add(
                "check_load_cap",
                model_name,
                "FAIL",
                f"max_load={max_load:.6f} > tau/p={cap:.6f}",
            )
            return False
        log.add(
            "check_load_cap",
            model_name,
            "PASS",
            f"max_load={max_load:.6f} <= tau/p={cap:.6f}",
        )

    if require_geo:
        a = prepared.a_matrix
        viol = [i for i, j in x_sol.items() if not bool(a.at[i, j])]
        if viol:
            log.add(
                "check_water_barrier",
                model_name,
                "FAIL",
                f"{len(viol)} water-barrier violations",
            )
            return False
        log.add("check_water_barrier", model_name, "PASS", "zero water-barrier violations")

    return True


def run_closed_form_checks(
    adapter: SolverAdapter,
    prepared: PreparedData,
    *,
    need_col: str,
    log: ValidationLog,
) -> None:
    """p=1 on M1-Raw; p=|J| on M1-Geo vs independent NumPy closed forms."""
    j_star, obj_star = closed_form_p1_raw(prepared, need_col)
    res1 = solve_m1_raw(adapter, prepared, p=1, need_col=need_col)
    if not res1.is_solved:
        log.add("closed_form_p1", "M1-Raw", "FAIL", f"solver status={res1.status}")
    else:
        open_sites = list(res1.y_sol.keys())
        ok_site = open_sites == [j_star]
        ok_obj = res1.obj_value is not None and abs(res1.obj_value - obj_star) <= 1e-8
        if ok_site and ok_obj:
            log.add(
                "closed_form_p1",
                "M1-Raw",
                "PASS",
                f"site={j_star}, obj={obj_star:.10f}",
            )
        else:
            log.add(
                "closed_form_p1",
                "M1-Raw",
                "FAIL",
                f"expected site={j_star} obj={obj_star:.10f}; "
                f"got sites={open_sites} obj={res1.obj_value}",
            )

    obj_all = closed_form_p_all_geo(prepared, need_col)
    n_sites = len(prepared.sites)
    res_all = solve_m1_geo(adapter, prepared, p=n_sites, need_col=need_col)
    if not res_all.is_solved:
        log.add("closed_form_p_all", "M1-Geo", "FAIL", f"solver status={res_all.status}")
    else:
        ok = res_all.obj_value is not None and abs(res_all.obj_value - obj_all) <= 1e-8
        if ok:
            log.add(
                "closed_form_p_all",
                "M1-Geo",
                "PASS",
                f"obj={obj_all:.10f} matches sum w_i min_{{a_ij=1}} d_ij",
            )
        else:
            log.add(
                "closed_form_p_all",
                "M1-Geo",
                "FAIL",
                f"expected {obj_all:.10f}, got {res_all.obj_value}",
            )
