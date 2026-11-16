"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

M3-Quota supplementary maps, tables, and a standalone formula sheet.

Solves p=25, Need_A, tau=1.6, and the published knee D_max in memory.
Writes only under Project/group_handover/m3_quota_option/. Publication
figures, solver CSVs, and cleaned tables are not rewritten.

Run from the project_f directory:
    python -m src.export_m3_quota_pack
    python main.py --m3-quota-pack
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import pandas as pd

from . import config
from .data_prep import PreparedData, load_and_prepare
from .export_gis_and_tableau import (
    HEADLINE_D_MAX_KM,
    assignment_frame,
    draw_coastline_map,
    draw_site_swap_map,
    load_coastline,
    open_hall_frame,
)
from .metrics import compute_metrics, district_mean_distance
from .models import solve_m0, solve_m1_geo, solve_m3
from .solver_adapter import SolveResult, SolverAdapter
from .visualize import (
    fig1_spatial_network_map,
    fig3_access_distribution_comparison,
    fig4_district_winners_losers,
)

PACK_DIR: Path = config.PROJECT_ROOT.parent / "group_handover" / "m3_quota_option"
PDFLATEX: Path = Path("/Users/melvin/Library/TinyTeX/bin/universal-darwin/pdflatex")
_MODEL_ORDER: tuple[str, ...] = ("M0", "M1-Geo", "M3", "M3-Quota")
_EXPECTED_M3_ONLY: frozenset[str] = frozenset({"S051", "S058", "S112", "S113"})
_EXPECTED_QUOTA_ONLY: frozenset[str] = frozenset({"S056", "S097", "S111", "S115"})
_LATEX_SIDECARS: frozenset[str] = frozenset({".aux", ".log", ".out", ".toc", ".fls"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_paths() -> list[Path]:
    """Headline figures, solver tables, and the handover PDFs this pack must leave untouched."""
    project = config.PROJECT_ROOT.parent
    handover = project / "group_handover"
    paths: list[Path] = []
    for folder in (config.FIGURES_DIR, config.FIGURES_DIR / "maps_expanded"):
        if folder.is_dir():
            paths.extend(sorted(folder.glob("*.png")))
    for folder in (config.TABLES_DIR, config.CLEANED_DIR):
        if folder.is_dir():
            paths.extend(sorted(folder.glob("*.csv")))
    audit = config.CLEANED_DIR / "data_prep_audit.txt"
    if audit.is_file():
        paths.append(audit)
    paths.extend(
        [
            project / "Project_F_delivery_review.pdf",
            project / "Original_Ver-1_Project_F_delivery_review.pdf",
            project / "Original_Ver-2_Project_F_delivery_review.pdf",
            handover / "Project_F_Official_Handoff_Overview.pdf",
            handover / "formulas_for_report.tex",
            handover / "formulas_for_report.pdf",
        ]
    )
    figure_root = handover / "figures"
    if figure_root.is_dir():
        paths.extend(sorted(path for path in figure_root.rglob("*.png") if PACK_DIR.resolve() not in path.resolve().parents))
    table_root = handover / "tables"
    if table_root.is_dir():
        paths.extend(sorted(table_root.glob("*.csv")))
    return paths


def _fingerprint(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve()): _sha256(path) if path.is_file() else "MISSING" for path in paths}


def _pack_path(relative: str) -> Path:
    path = (PACK_DIR / relative).resolve()
    root = PACK_DIR.resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"Refusing to write outside the M3-Quota pack: {path}")
    return path


def _open_ids(result: SolveResult) -> pd.Index:
    ids = [str(site_id) for site_id, flag in result.y_sol.items() if int(flag) == 1]
    return pd.Index(ids, name="site_id")


def _require_assignment(name: str, result: SolveResult) -> None:
    open_ids = _open_ids(result)
    if not result.is_solved or len(result.x_sol) != config.N_ZONES or len(open_ids) != config.P_HEADLINE:
        raise RuntimeError(
            f"{name} status={result.status} assigned={len(result.x_sol)} open={len(open_ids)} "
            f"solver={result.solver_package}"
        )
    assigned = {str(site_id) for site_id in result.x_sol.values()}
    missing = sorted(assigned - set(open_ids))
    if missing:
        raise RuntimeError(f"{name} assigns zones to closed halls: {missing[:8]}")


def _solve(prepared: PreparedData) -> dict[str, SolveResult]:
    if config.P_HEADLINE != 25 or config.NEED_HEADLINE != "Need_A" or float(config.TAU_HEADLINE) != 1.6:
        raise RuntimeError("config.py headline no longer matches the M3-Quota pack (p=25, Need_A, tau=1.6).")
    if float(HEADLINE_D_MAX_KM) != 7.797693605528123:
        raise RuntimeError(f"Published knee changed: {HEADLINE_D_MAX_KM}")
    adapter = SolverAdapter()
    calls = {
        "M0": lambda: solve_m0(prepared, p=config.P_HEADLINE, need_col=config.NEED_HEADLINE),
        "M1-Geo": lambda: solve_m1_geo(
            adapter, prepared, p=config.P_HEADLINE, need_col=config.NEED_HEADLINE
        ),
        "M3": lambda: solve_m3(
            adapter,
            prepared,
            p=config.P_HEADLINE,
            d_max=float(HEADLINE_D_MAX_KM),
            need_col=config.NEED_HEADLINE,
            tau=float(config.TAU_HEADLINE),
            district_quota=False,
        ),
        "M3-Quota": lambda: solve_m3(
            adapter,
            prepared,
            p=config.P_HEADLINE,
            d_max=float(HEADLINE_D_MAX_KM),
            need_col=config.NEED_HEADLINE,
            tau=float(config.TAU_HEADLINE),
            district_quota=True,
        ),
    }
    solved: dict[str, SolveResult] = {}
    for name in _MODEL_ORDER:
        print(f"Solving {name}...", flush=True)
        result = calls[name]()
        fallback = result.extras.get("backend_fallback")
        print(
            f"  {name}: {result.status} via {result.solver_package} "
            f"in {result.runtime_sec:.1f}s, objective={result.obj_value}",
            flush=True,
        )
        if fallback:
            print(f"  fallback: {fallback}", flush=True)
        _require_assignment(name, result)
        solved[name] = result
    return solved


def _metrics(prepared: PreparedData, results: Mapping[str, SolveResult]) -> dict[str, dict[str, object]]:
    reference = results["M1-Geo"].obj_value
    if reference is None:
        raise RuntimeError("M1-Geo has no objective")
    scored: dict[str, dict[str, object]] = {}
    for name in _MODEL_ORDER:
        scored[name] = compute_metrics(
            prepared,
            results[name],
            need_col=config.NEED_HEADLINE,
            reference_obj=float(reference),
        )
    return scored


def _covered_districts(prepared: PreparedData, result: SolveResult) -> int:
    sites = prepared.sites.loc[:, ["site_id", "district_clean"]].copy()
    sites["site_id"] = sites["site_id"].astype(str)
    opened = sites.loc[sites["site_id"].isin(_open_ids(result)), "district_clean"]
    return int(opened.nunique())


def _district_index(prepared: PreparedData) -> pd.Index:
    districts = pd.Index(sorted(prepared.zones["district_clean"].astype(str).unique()), name="district")
    if len(districts) != config.N_DISTRICTS:
        raise RuntimeError(f"Expected {config.N_DISTRICTS} districts, found {len(districts)}")
    return districts


def _open_counts(prepared: PreparedData, result: SolveResult, districts: pd.Index) -> pd.Series:
    sites = prepared.sites.loc[:, ["site_id", "district_clean"]].copy()
    sites["site_id"] = sites["site_id"].astype(str)
    sites["district_clean"] = sites["district_clean"].astype(str)
    opened = sites.loc[sites["site_id"].isin(_open_ids(result))]
    counts = opened.groupby("district_clean").size()
    return counts.reindex(districts, fill_value=0).astype(int)


def _mean_km(prepared: PreparedData, result: SolveResult, districts: pd.Index) -> pd.Series:
    means = district_mean_distance(prepared, result.x_sol, config.NEED_HEADLINE)
    means.index = means.index.astype(str)
    aligned = means.reindex(districts)
    if aligned.isna().any():
        missing = aligned.index[aligned.isna()].tolist()
        raise RuntimeError(f"District mean distance is missing for {missing}")
    return aligned.astype(float)


def _site_sets(results: Mapping[str, SolveResult]) -> tuple[list[str], list[str], list[str], bool]:
    m3 = set(_open_ids(results["M3"]))
    quota = set(_open_ids(results["M3-Quota"]))
    only_m3 = sorted(m3 - quota)
    only_quota = sorted(quota - m3)
    shared = sorted(m3 & quota)
    matched = frozenset(only_m3) == _EXPECTED_M3_ONLY and frozenset(only_quota) == _EXPECTED_QUOTA_ONLY
    return only_m3, only_quota, shared, matched


def _write_tables(
    prepared: PreparedData,
    results: Mapping[str, SolveResult],
    quota_stars: pd.DataFrame,
    shared: list[str],
) -> list[Path]:
    districts = _district_index(prepared)
    m1 = _mean_km(prepared, results["M1-Geo"], districts)
    m3 = _mean_km(prepared, results["M3"], districts)
    quota = _mean_km(prepared, results["M3-Quota"], districts)
    comparison = pd.DataFrame(
        {
            "district": districts.astype(str),
            "open_sites_M1_Geo": _open_counts(prepared, results["M1-Geo"], districts).to_numpy(),
            "mean_assigned_km_M1_Geo": m1.to_numpy(dtype=float).round(6),
            "open_sites_M3": _open_counts(prepared, results["M3"], districts).to_numpy(),
            "mean_assigned_km_M3": m3.to_numpy(dtype=float).round(6),
            "open_sites_M3_Quota": _open_counts(prepared, results["M3-Quota"], districts).to_numpy(),
            "mean_assigned_km_M3_Quota": quota.to_numpy(dtype=float).round(6),
        }
    )
    if len(comparison) != config.N_DISTRICTS:
        raise RuntimeError("District comparison is not one row per district")
    for column in ("open_sites_M1_Geo", "open_sites_M3", "open_sites_M3_Quota"):
        if int(comparison[column].sum()) != config.P_HEADLINE:
            raise RuntimeError(f"{column} does not sum to {config.P_HEADLINE}")
    if int(comparison["open_sites_M3_Quota"].min()) < 1:
        raise RuntimeError("M3-Quota left a district without an open hall")

    sites = quota_stars.loc[:, ["site_id", "site_name", "district", "site_load_pct", "assigned_zones_count"]].copy()
    sites = sites.rename(columns={"site_load_pct": "load_pct"})
    sites["site_id"] = sites["site_id"].astype(str)
    sites["load_pct"] = sites["load_pct"].astype(float).round(4)
    sites["assigned_zones_count"] = sites["assigned_zones_count"].astype(int)
    sites["shared_with_M3_headline"] = sites["site_id"].isin(shared)
    sites = sites.sort_values("site_id", kind="mergesort").reset_index(drop=True)
    if len(sites) != config.P_HEADLINE or sites["site_id"].nunique() != config.P_HEADLINE:
        raise RuntimeError(f"Open-site table has {len(sites)} rows")

    site_path = _pack_path("tables/m3_quota_25_open_sites.csv")
    district_path = _pack_path("tables/m3_vs_m3_quota_district_comparison.csv")
    site_path.parent.mkdir(parents=True, exist_ok=True)
    sites.to_csv(site_path, index=False, encoding="utf-8", lineterminator="\n")
    comparison.to_csv(district_path, index=False, encoding="utf-8", lineterminator="\n")

    delta = pd.DataFrame(
        {
            "district_clean": districts.astype(str),
            "delta_avg_dist_km": (quota - m1).to_numpy(dtype=float),
        }
    )
    fig4_district_winners_losers(
        delta,
        _pack_path("figures/fig4_district_winners_losers_M3_quota.png"),
        comparison_name="M3-Quota",
    )
    return [site_path, district_path]


def _formula_tex(
    *,
    m3_km: float,
    quota_km: float,
    m1_km: float,
    m3_pof: float,
    quota_pof: float,
    covered: int,
    n_districts: int,
    identical: int,
) -> str:
    shown_m3 = round(m3_km, 3)
    shown_quota = round(quota_km, 3)
    shown_delta = shown_quota - shown_m3
    metres = int(round((quota_km - m3_km) * 1000.0))
    values = {
        "M3_KM": f"{shown_m3:.3f}",
        "QUOTA_KM": f"{shown_quota:.3f}",
        "M1_KM": f"{m1_km:.3f}",
        "M3_POF": f"{m3_pof:+.1f}",
        "QUOTA_POF": f"{quota_pof:+.1f}",
        "COVERAGE": f"{covered}/{n_districts}",
        "IDENTICAL": str(identical),
        "DELTA_KM": f"{shown_delta:+.3f}",
        "DELTA_M": f"{metres:+d}",
    }
    template = r"""\documentclass[12pt]{article}
\usepackage[margin=0.72in]{geometry}
\usepackage{amsmath,amssymb,booktabs}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.35em}
\setlength{\abovedisplayskip}{0.45em}
\setlength{\belowdisplayskip}{0.45em}
\setlength{\abovedisplayshortskip}{0.25em}
\setlength{\belowdisplayshortskip}{0.25em}
\makeatletter
\renewcommand\section{\@startsection{section}{1}{\z@}{0.65em}{0.2em}{\normalfont\large\bfseries}}
\makeatother

\begin{document}
\begin{center}
{\LARGE M3-Quota formulation}\\[0.25em]
{\large IEDA 3010 Project F}\\[0.55em]
Melvin Man\\
16 November 2026
\end{center}
\vspace{-0.4em}

M3-Quota opens 25 community halls and assigns every demand zone to one open hall.
Geography, a load bound, and a district floor are all binding.
Need weights are census proxies. The load cap is a policy bound on concentration.

\section*{Sets}

\begin{align*}
I &= \{\text{demand zones}\}, &
J &= \{\text{candidate halls}\}, \\
K &= \{\text{18 districts}\}, &
J_k &= \{j\in J:\ \text{hall \(j\) is located in district \(k\)}\}.
\end{align*}

This instance has \(|I|=452\), \(|J|=115\), and \(|K|=18\).

\section*{Need\_A}

Low-income households, elderly population, and lone-parent households are each divided by their territory total, then mixed.
\begin{equation*}
w_i
=
0.50\,\frac{\mathrm{LIH}_i}{\sum_{m\in I}\mathrm{LIH}_m}
+
0.30\,\frac{\mathrm{ELD}_i}{\sum_{m\in I}\mathrm{ELD}_m}
+
0.20\,\frac{\mathrm{LPH}_i}{\sum_{m\in I}\mathrm{LPH}_m}.
\end{equation*}
The weights sum to 1, so \(\sum_i w_i d_i\) is the need-weighted average distance in kilometres.

\section*{Water barrier}

Hong Kong Island assigns only to Hong Kong Island, and Islands only to Islands.
Kowloon and the New Territories mainland may cross each other.
\begin{equation*}
a_{ij}=
\begin{cases}
1 & \text{both on Hong Kong Island},\\
1 & \text{both in Islands},\\
1 & \text{both in Kowloon or New Territories mainland},\\
0 & \text{otherwise}.
\end{cases}
\end{equation*}

\section*{Decisions and single sourcing}

\begin{align*}
y_j &\in \{0,1\} && \text{open hall \(j\)},\\
x_{ij} &\in \{0,1\} && \text{assign zone \(i\) to hall \(j\)}.
\end{align*}
\begin{equation*}
\sum_{j\in J} x_{ij} = 1 \quad \forall i\in I,
\qquad
x_{ij} \le y_j,
\qquad
x_{ij}=0 \text{ when } a_{ij}=0.
\end{equation*}

\section*{Objective and budget}

\begin{equation*}
\min_{x,y}\ \sum_{i\in I}\sum_{j\in J} w_i\, d_{ij}\, x_{ij}
\qquad\text{subject to}\qquad
\sum_{j\in J} y_j = 25.
\end{equation*}

\section*{Load bound}

With \(\tau=1.6\) and \(p=25\), no open hall carries more than \(6.40\%\) of territory-wide need.
\begin{equation*}
\sum_{i\in I} w_i x_{ij} \le \frac{\tau}{p}\, y_j
\qquad \forall j\in J.
\end{equation*}

\section*{Effective distance cap}

Let \(d_i^{\min}=\min_{j:\,a_{ij}=1} d_{ij}\). A pair is feasible only when
\begin{equation*}
d_{ij} \le \max\!\left(D_{\max},\, d_i^{\min}+10^{-6}\right).
\end{equation*}
\(D_{\max}=7.80\) km is the published knee (7.798 km; the solve uses 7.797693605528123 km).
Zone T09, Lamma and Po Toi, is structurally pinned at 24.73 km to Cheung Chau.
That pin stays feasible and does not set \(L\) or \(D_{\max}\).

\section*{District floor}

\begin{equation*}
\sum_{j\in J_k} y_j \ge 1 \qquad \forall k\in K.
\end{equation*}

\begin{samepage}
\section*{Solved comparison}

Price of fairness is \(100\times(Z-Z_{\mathrm{M1\text{-}Geo}})/Z_{\mathrm{M1\text{-}Geo}}\).
M1-Geo averages @@M1_KM@@ km on this solve.

\begin{center}
\fbox{%
\begin{minipage}{0.94\textwidth}
\vspace{0.3em}
\begin{center}
\begin{tabular}{@{}lccc@{}}
\toprule
Model & Average & Price of fairness & What the quota changes \\
\midrule
M3-Quota & @@QUOTA_KM@@ km & @@QUOTA_POF@@\% & @@COVERAGE@@ districts \\
M3 headline & @@M3_KM@@ km & @@M3_POF@@\% & @@IDENTICAL@@ of 25 sites identical \\
\bottomrule
\end{tabular}
\end{center}
\vspace{0.1em}
Average distance differs by @@DELTA_KM@@ km (@@DELTA_M@@ m).
\vspace{0.3em}
\end{minipage}}
\end{center}
\end{samepage}

\end{document}
"""
    text = template
    for key, value in values.items():
        text = text.replace(f"@@{key}@@", value)
    if "@@" in text:
        raise RuntimeError("Formula sheet has an unfilled token")
    return text


def _compile_formula(tex: Path) -> Path:
    if not PDFLATEX.is_file():
        raise FileNotFoundError(f"pdflatex not found at {PDFLATEX}")
    completed = subprocess.run(
        [str(PDFLATEX), "-interaction=nonstopmode", "-halt-on-error", tex.name],
        cwd=tex.parent,
        check=False,
        capture_output=True,
        text=True,
    )
    log_path = tex.with_suffix(".log")
    log_tail = ""
    if log_path.is_file():
        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
    try:
        if completed.returncode != 0:
            raise RuntimeError(
                "pdflatex failed for the M3-Quota formula sheet.\n"
                + (completed.stdout or "")[-1500:]
                + "\n"
                + log_tail
            )
        pdf = tex.with_suffix(".pdf")
        if not pdf.is_file():
            raise RuntimeError("pdflatex did not write M3_Quota_Formulation_Standalone.pdf")
        return pdf
    finally:
        for side in tex.parent.glob(tex.stem + ".*"):
            if side.suffix.lower() in _LATEX_SIDECARS or side.name.endswith(".synctex.gz"):
                side.unlink()


def _number(metrics: Mapping[str, object], key: str) -> float:
    value = metrics[key]
    if value is None:
        raise RuntimeError(f"Metric {key} is missing")
    return float(value)


def _print_summary(
    *,
    metrics: Mapping[str, Mapping[str, object]],
    crossings: Mapping[str, int],
    only_m3: list[str],
    only_quota: list[str],
    shared: list[str],
    matched: bool,
    covered: int,
    n_districts: int,
) -> None:
    m3 = _number(metrics["M3"], "weighted_avg_dist_km")
    quota = _number(metrics["M3-Quota"], "weighted_avg_dist_km")
    print("M3-Quota pack summary", flush=True)
    print(f"  swap_matches_expected: {matched}", flush=True)
    print(f"  M3 only: {', '.join(only_m3)}", flush=True)
    print(f"  M3-Quota only: {', '.join(only_quota)}", flush=True)
    print(f"  shared open halls: {len(shared)}", flush=True)
    print(
        f"  average km: M1-Geo {_number(metrics['M1-Geo'], 'weighted_avg_dist_km'):.6f}, "
        f"M3 {m3:.6f}, M3-Quota {quota:.6f}, delta {quota - m3:+.6f} km "
        f"({(quota - m3) * 1000.0:+.1f} m)",
        flush=True,
    )
    print(
        f"  price of fairness vs M1-Geo: M3 {_number(metrics['M3'], 'price_of_fairness_pct'):+.4f}%, "
        f"M3-Quota {_number(metrics['M3-Quota'], 'price_of_fairness_pct'):+.4f}%",
        flush=True,
    )
    print(f"  M3-Quota districts with an open hall: {covered}/{n_districts}", flush=True)
    for name in _MODEL_ORDER:
        print(f"  cross-water {name}: {crossings[name]}", flush=True)


def run_m3_quota_pack() -> list[Path]:
    """Solve the four headline assignments and write the supplementary pack."""
    protected = _protected_paths()
    before = _fingerprint(protected)
    written: list[Path] = []
    try:
        print("Loading demand, sites, and distances (no cleaned-table rewrite)...", flush=True)
        prepared = load_and_prepare(write_outputs=False)
        results = _solve(prepared)
        metrics = _metrics(prepared, results)
        frames = {name: assignment_frame(prepared, results[name], name) for name in _MODEL_ORDER}
        stars = {name: open_hall_frame(prepared, results[name], frames[name]) for name in _MODEL_ORDER}
        crossings = {name: int(frames[name]["cross_water_violation"].sum()) for name in _MODEL_ORDER}
        for name in ("M1-Geo", "M3", "M3-Quota"):
            counted = int(metrics[name]["water_barrier_violations"] or 0)
            if crossings[name] != 0 or counted != 0:
                raise RuntimeError(f"{name} has cross-water assignments: frame={crossings[name]}, metrics={counted}")
        covered = _covered_districts(prepared, results["M3-Quota"])
        n_districts = len(_district_index(prepared))
        if covered != n_districts:
            raise RuntimeError(f"M3-Quota covers {covered} of {n_districts} districts")
        only_m3, only_quota, shared, matched = _site_sets(results)
        _print_summary(
            metrics=metrics,
            crossings=crossings,
            only_m3=only_m3,
            only_quota=only_quota,
            shared=shared,
            matched=matched,
            covered=covered,
            n_districts=n_districts,
        )

        figure_dir = _pack_path("figures")
        figure_dir.mkdir(parents=True, exist_ok=True)
        caption = f"{covered}/{n_districts} districts"
        print("Drawing fig1, fig3, and fig4...", flush=True)
        fig1_spatial_network_map(
            prepared,
            [
                {"title": "M0", "result": results["M0"]},
                {"title": "M1-Geo", "result": results["M1-Geo"]},
                {"title": "M3-Quota", "result": results["M3-Quota"], "caption_suffix": caption},
            ],
            figure_dir / "fig1_spatial_network_map_M3_quota.png",
        )
        fig3_access_distribution_comparison(
            prepared,
            {name: results[name] for name in _MODEL_ORDER},
            figure_dir / "fig3_access_and_load_M3_quota.png",
        )
        written.extend(
            _write_tables(prepared, results, stars["M3-Quota"], shared)
        )
        written.extend(
            [
                figure_dir / "fig1_spatial_network_map_M3_quota.png",
                figure_dir / "fig3_access_and_load_M3_quota.png",
                figure_dir / "fig4_district_winners_losers_M3_quota.png",
            ]
        )

        print("Loading coastline polygons...", flush=True)
        zone_xy = prepared.zones.loc[:, ["x_coord", "y_coord"]].to_numpy(dtype=float)
        polygons = load_coastline(zone_xy)
        need_max = float(frames["M3-Quota"]["need_a_pct"].max())
        if not pd.notna(need_max) or need_max <= 0:
            need_max = 1.0
        light = figure_dir / "map_large_M3_quota_light.png"
        dark = figure_dir / "map_large_M3_quota_dark_hero.png"
        compare = figure_dir / "map_compare_M3_headline_vs_M3_quota.png"
        print(f"Drawing {light.name}...", flush=True)
        draw_coastline_map(
            frames["M3-Quota"],
            stars["M3-Quota"],
            polygons,
            light,
            title="Pop-up pantry assignment — M3-Quota",
            theme="light",
            need_max=need_max,
        )
        print(f"Drawing {dark.name}...", flush=True)
        draw_coastline_map(
            frames["M3-Quota"],
            stars["M3-Quota"],
            polygons,
            dark,
            title="M3-Quota — open pantry network",
            theme="dark",
            need_max=need_max,
        )
        m3_km = _number(metrics["M3"], "weighted_avg_dist_km")
        quota_km = _number(metrics["M3-Quota"], "weighted_avg_dist_km")
        shown_delta = round(quota_km, 3) - round(m3_km, 3)
        metres = int(round((quota_km - m3_km) * 1000.0))
        note = "" if matched else " Fresh solve; the swapped hall ids differ from the previously noted set."
        annotation = (
            f"M3 headline only: {', '.join(only_m3)}.  "
            f"M3-Quota only: {', '.join(only_quota)}.\n"
            f"{len(shared)} halls shared. Average distance {shown_delta:+.3f} km ({metres:+d} m). "
            "Filled stars are open on that panel; hollow stars are the swapped halls."
            + note
        )
        print(f"Drawing {compare.name}...", flush=True)
        draw_site_swap_map(
            "M3 headline",
            frames["M3"],
            stars["M3"],
            "M3-Quota",
            frames["M3-Quota"],
            stars["M3-Quota"],
            polygons,
            compare,
            only_left=only_m3,
            only_right=only_quota,
            annotation=annotation,
            need_max=need_max,
        )
        written.extend([light, dark, compare])

        tex = _pack_path("M3_Quota_Formulation_Standalone.tex")
        tex.write_text(
            _formula_tex(
                m3_km=m3_km,
                quota_km=quota_km,
                m1_km=_number(metrics["M1-Geo"], "weighted_avg_dist_km"),
                m3_pof=_number(metrics["M3"], "price_of_fairness_pct"),
                quota_pof=_number(metrics["M3-Quota"], "price_of_fairness_pct"),
                covered=covered,
                n_districts=n_districts,
                identical=len(shared),
            ),
            encoding="utf-8",
        )
        print("Compiling formula sheet...", flush=True)
        pdf = _compile_formula(tex)
        written.extend([tex, pdf])
    finally:
        after = _fingerprint(protected)
        if after != before:
            changed = [key for key, digest in before.items() if after.get(key) != digest]
            raise RuntimeError("Protected publication files changed: " + ", ".join(changed))
    return written


def main() -> int:
    paths = run_m3_quota_pack()
    print("Wrote:", flush=True)
    for path in paths:
        print(f"  {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
