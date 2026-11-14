"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Unified MILP wrapper: coptpy -> gurobipy -> PuLP-HiGHS.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import pulp

from . import config


@dataclass
class SolveResult:
    """Standardized solver output for diagnostics and validation."""

    solver_package: str
    status: str  # OPTIMAL | FEASIBLE_AT_TIME_LIMIT | INFEASIBLE | ERROR
    obj_value: Optional[float]
    best_bound: Optional[float]
    mip_gap_pct: Optional[float]
    runtime_sec: float
    y_sol: Dict[str, int] = field(default_factory=dict)
    x_sol: Dict[str, str] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_solved(self) -> bool:
        return self.status in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}


def _mip_gap_pct(obj: Optional[float], bound: Optional[float]) -> Optional[float]:
    if obj is None or bound is None:
        return None
    denom = max(1e-10, abs(obj))
    return 100.0 * abs(obj - bound) / denom


def _finite_number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def _finite_objective(problem: pulp.LpProblem) -> Optional[float]:
    try:
        return _finite_number(pulp.value(problem.objective))
    except Exception:
        return None


def _has_incumbent(problem: pulp.LpProblem) -> bool:
    """True when a solver wrote a non-zero variable value.

    An unsolved PuLP model still evaluates the objective as 0 because every
    ``varValue`` is 0 or None. That is not a feasible incumbent.
    """
    for var in problem.variables():
        if var.varValue is not None and abs(float(var.varValue)) > 1e-8:
            return True
    return False


def _highs_outcome(
    problem: pulp.LpProblem,
) -> Optional[Tuple[str, Optional[float], Optional[float]]]:
    """Read HiGHS model status. PuLP maps a time limit to Optimal."""
    model = getattr(problem, "solverModel", None)
    if model is None or not hasattr(model, "getModelStatus") or not hasattr(model, "getInfo"):
        return None
    label = str(model.getModelStatus())
    info = model.getInfo()
    obj = _finite_number(getattr(info, "objective_function_value", None))
    bound = _finite_number(getattr(info, "mip_dual_bound", None))
    if label.endswith("kOptimal"):
        return "OPTIMAL", obj, bound if bound is not None else obj
    if label.endswith(("kInfeasible", "kUnbounded", "kUnboundedOrInfeasible")):
        return "INFEASIBLE", None, None
    if obj is None:
        return "INFEASIBLE", None, None
    return "FEASIBLE_AT_TIME_LIMIT", obj, bound


def _probe_backends() -> List[Tuple[str, str]]:
    """Ordered (backend_key, package_label) list: copt -> gurobi -> highs."""
    found: List[Tuple[str, str]] = []
    try:
        import coptpy  # type: ignore

        ver = getattr(coptpy, "__version__", "unknown")
        found.append(("copt", f"coptpy {ver}"))
    except Exception:
        pass
    try:
        import gurobipy as gp  # type: ignore

        ver = ".".join(str(x) for x in gp.gurobi.version())
        found.append(("gurobi", f"gurobipy {ver}"))
    except Exception:
        pass
    try:
        import highspy

        ver = getattr(highspy, "__version__", None)
        if not ver:
            try:
                ver = str(highspy.Highs().version())
            except Exception:
                ver = "installed"
        found.append(("highs", f"PuLP-HiGHS {ver}"))
    except Exception:
        found.append(("highs", "PuLP-HiGHS"))
    return found


def highs_thread_count() -> int:
    """CPU cores passed to HiGHS. The default of 0 is not left implicit."""
    return max(1, int(os.cpu_count() or 1))


def detect_backend() -> Tuple[str, str]:
    """Return the preferred available backend (copt -> gurobi -> highs)."""
    backends = _probe_backends()
    return backends[0]


class SolverAdapter:
    """Solve PuLP MILPs via the best available backend, with ordered fallback."""

    def __init__(
        self,
        time_limit_sec: float = config.TIME_LIMIT_SEC,
        msg: bool = False,
    ) -> None:
        self.time_limit_sec = float(time_limit_sec)
        self.msg = msg
        self._backends = _probe_backends()
        self.backend, self.package_label = self._backends[0]

    def solve_pulp(
        self,
        problem: pulp.LpProblem,
        y_vars: Dict[str, pulp.LpVariable],
        x_vars: Dict[Tuple[str, str], pulp.LpVariable],
        extras_extract: Optional[Dict[str, pulp.LpVariable]] = None,
    ) -> SolveResult:
        """Solve a PuLP problem and extract y / x solutions.

        Never raises on INFEASIBLE. Backend failures fall through
        copt -> gurobi -> highs before returning ERROR.
        """
        t0 = time.perf_counter()
        status_name = "ERROR"
        obj_value: Optional[float] = None
        best_bound: Optional[float] = None
        last_error: Optional[str] = None
        fallback_notes: List[str] = []
        used_label = self.package_label

        dispatch: Dict[str, Callable[[pulp.LpProblem], Tuple[str, Optional[float], Optional[float]]]] = {
            "copt": self._solve_with_copt,
            "gurobi": self._solve_with_gurobi,
            "highs": self._solve_with_highs,
        }

        solved = False
        for backend_key, package_label in self._backends:
            try:
                status_name, obj_value, best_bound = dispatch[backend_key](problem)
                self.backend = backend_key
                self.package_label = package_label
                used_label = package_label
                solved = True
                break
            except Exception as exc:  # noqa: BLE001 — try next backend
                last_error = f"{backend_key}: {exc}"
                fallback_notes.append(last_error)
                continue

        runtime = time.perf_counter() - t0
        if not solved:
            return SolveResult(
                solver_package=used_label,
                status="ERROR",
                obj_value=None,
                best_bound=None,
                mip_gap_pct=None,
                runtime_sec=runtime,
                extras={"error": last_error or "no solver backend succeeded"},
            )

        y_sol: Dict[str, int] = {}
        x_sol: Dict[str, str] = {}
        extras: Dict[str, Any] = {}

        if status_name in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}:
            for j, var in y_vars.items():
                if var.varValue is not None and var.varValue > 0.5:
                    y_sol[j] = 1
            assigned: Dict[str, Tuple[str, float]] = {}
            for (i, j), var in x_vars.items():
                val = var.varValue
                if val is None or val <= 0.5:
                    continue
                prev = assigned.get(i)
                if prev is None or val > prev[1]:
                    assigned[i] = (j, val)
            x_sol = {i: j for i, (j, _) in assigned.items()}

            if extras_extract:
                for key, var in extras_extract.items():
                    extras[key] = None if var.varValue is None else float(var.varValue)

            if obj_value is None:
                obj_value = _finite_objective(problem)

        if fallback_notes:
            extras["backend_fallback"] = " | ".join(fallback_notes)

        return SolveResult(
            solver_package=used_label,
            status=status_name,
            obj_value=obj_value,
            best_bound=best_bound,
            mip_gap_pct=_mip_gap_pct(obj_value, best_bound),
            runtime_sec=runtime,
            y_sol=y_sol,
            x_sol=x_sol,
            extras=extras,
        )

    def _solve_with_gurobi(
        self, problem: pulp.LpProblem
    ) -> Tuple[str, Optional[float], Optional[float]]:
        import gurobipy as gp  # type: ignore

        try:
            solver = pulp.GUROBI(
                msg=self.msg,
                timeLimit=self.time_limit_sec,
                MIPGap=1e-6,
            )
            status_code = problem.solve(solver)
        except TypeError:
            solver = pulp.GUROBI(msg=self.msg)
            status_code = problem.solve(solver)

        status_name = self._map_pulp_status(status_code, problem)
        obj_value: Optional[float] = None
        best_bound: Optional[float] = None

        gmodel = getattr(solver, "solverModel", None)
        if gmodel is None:
            gmodel = getattr(problem, "solverModel", None)

        if gmodel is not None:
            try:
                grb_status = gmodel.Status
                if grb_status == gp.GRB.OPTIMAL:
                    status_name = "OPTIMAL"
                elif grb_status == gp.GRB.TIME_LIMIT and gmodel.SolCount > 0:
                    status_name = "FEASIBLE_AT_TIME_LIMIT"
                elif grb_status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
                    status_name = "INFEASIBLE"
                elif grb_status == gp.GRB.TIME_LIMIT and gmodel.SolCount == 0:
                    status_name = "INFEASIBLE"
                if status_name in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}:
                    obj_value = float(gmodel.ObjVal)
                    best_bound = float(gmodel.ObjBound)
            except Exception:
                pass

        if status_name in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"} and obj_value is None:
            try:
                obj_value = float(pulp.value(problem.objective))
            except Exception:
                obj_value = None
            if best_bound is None and status_name == "OPTIMAL":
                best_bound = obj_value

        return status_name, obj_value, best_bound

    def _solve_with_copt(
        self, problem: pulp.LpProblem
    ) -> Tuple[str, Optional[float], Optional[float]]:
        if not hasattr(pulp, "COPT"):
            raise RuntimeError("coptpy importable but pulp.COPT unavailable")
        solver = pulp.COPT(msg=self.msg, timeLimit=self.time_limit_sec)
        status_code = problem.solve(solver)
        status_name = self._map_pulp_status(status_code, problem)
        obj_value = (
            float(pulp.value(problem.objective))
            if status_name in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"}
            else None
        )
        return status_name, obj_value, obj_value if status_name == "OPTIMAL" else None

    def _solve_with_highs(
        self, problem: pulp.LpProblem
    ) -> Tuple[str, Optional[float], Optional[float]]:
        """Solve with HiGHS, then CBC.

        HiGHS 1.15 presolve can spend the whole time limit on the p=1 model and
        return no incumbent. The MIP itself solves in seconds with presolve off.
        The HiGHS default relative gap is 1e-4. That is wider than a 1e-6
        optimality claim and can accept a worse need-weighted distance when two
        incumbents share an effective L. ``mip_rel_gap`` is set to
        ``config.MIP_REL_GAP`` and threads use the available cores.
        """
        solver = None
        last_exc: Optional[Exception] = None
        gap = float(config.MIP_REL_GAP)
        threads = highs_thread_count()
        for factory in (
            lambda: pulp.HiGHS(
                msg=self.msg,
                timeLimit=self.time_limit_sec,
                gapRel=gap,
                threads=threads,
                presolve="off",
            ),
            lambda: pulp.HiGHS_CMD(
                msg=self.msg,
                timeLimit=self.time_limit_sec,
                gapRel=gap,
                threads=threads,
            ),
            lambda: pulp.PULP_CBC_CMD(
                msg=self.msg,
                timeLimit=self.time_limit_sec,
                gapRel=gap,
                threads=threads,
            ),
        ):
            try:
                solver = factory()
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
        if solver is None:
            raise RuntimeError(f"No PuLP HiGHS/CBC solver available: {last_exc}")
        status_code = problem.solve(solver)
        highs_outcome = _highs_outcome(problem)
        if highs_outcome is not None:
            return highs_outcome
        status_name = self._map_pulp_status(status_code, problem)
        obj_value = _finite_objective(problem) if status_name in {"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"} else None
        best_bound = obj_value if status_name == "OPTIMAL" else None
        return status_name, obj_value, best_bound

    @staticmethod
    def _map_pulp_status(status_code: int, problem: pulp.LpProblem) -> str:
        if status_code == pulp.LpStatusOptimal:
            return "OPTIMAL"
        name = pulp.LpStatus.get(status_code, str(status_code))
        if name == "Infeasible":
            return "INFEASIBLE"
        if name == "Unbounded":
            return "INFEASIBLE"
        # An unsolved model can still evaluate to 0 because every varValue is 0.
        # That is not an incumbent. Time limit with no opened assignment is INFEASIBLE.
        if _has_incumbent(problem):
            return "FEASIBLE_AT_TIME_LIMIT"
        return "INFEASIBLE"


def result_to_diag_row(
    model_name: str,
    result: SolveResult,
    *,
    p: int,
    need: str,
    d_max: Optional[float] = None,
    tau: Optional[float] = None,
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "model": model_name,
        "p": p,
        "need": need,
        "D_max": d_max,
        "tau": tau,
        "solver_package": result.solver_package,
        "status": result.status,
        "obj_value": result.obj_value,
        "best_bound": result.best_bound,
        "mip_gap_pct": result.mip_gap_pct,
        "runtime_sec": result.runtime_sec,
        "n_open": len(result.y_sol),
        "n_assigned": len(result.x_sol),
        "notes": notes,
        **{f"extra_{k}": v for k, v in result.extras.items()},
    }
