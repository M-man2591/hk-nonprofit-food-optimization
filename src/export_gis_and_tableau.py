"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Expanded coastline maps and a Tableau / Leaflet GIS pack.

Solves the published headline in memory (p=25, Need_A, tau=1.6, and the
Pareto knee D_max where the model uses it) for M0, M1-Raw, M1-Geo, M2,
M2-Load, M3, and M3-Quota. Writes only files under
outputs/figures/maps_expanded/ and outputs/tableau/. Publication figures
and solver CSVs are not rewritten.

The 2021 DCCA polygons are read from their original path. That GeoJSON is
about 25 MB, so it is never copied into this repository.

Run:
    python -m src.export_gis_and_tableau
    python main.py --gis-pack
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Literal, Never, Sequence, TypedDict, cast

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
from PIL import Image
from pyproj import Transformer

from . import config
from .data_prep import PreparedData, load_and_prepare
from .models import (
    solve_m0,
    solve_m1_geo,
    solve_m1_raw,
    solve_m2,
    solve_m2_load,
    solve_m3,
    zone_structural_min,
)
from .solver_adapter import SolveResult, SolverAdapter
from .visualize import (
    _classify_vertex,
    _is_vertex,
    _iter_polygons,
    _path_from_ring,
    _signed_area,
)

# Published Pareto knee. Titles show three decimals (7.798 km); the solve uses
# the unrounded value.
HEADLINE_D_MAX_KM: float = 7.797693605528123
# Headline experiment limit for M2 and M2-Load. Other models keep the adapter default.
HEADLINE_MINIMAX_TIME_LIMIT_SEC: float = 180.0
# 100 * tau / p = 6.4. Halls within 0.05 points still round to 6.4%.
CAP_TOLERANCE_PCT: float = 0.05
LAND_SIMPLIFY_M: float = 18.0
SIZE_LIMIT_BYTES: int = 5 * 1024 * 1024
MAP_DIR: Path = config.FIGURES_DIR / "maps_expanded"
TABLEAU_DIR: Path = config.OUTPUT_DIR / "tableau"
MODEL_ORDER: tuple[str, ...] = (
    "M0",
    "M1-Raw",
    "M1-Geo",
    "M2",
    "M2-Load",
    "M3",
    "M3-Quota",
)
# Dropdown order for the interactive map. Keys match solve_m2 / solve_m2_load.
HTML_MODELS: tuple[tuple[str, str], ...] = (
    ("M3", "M3 Headline — Optimal"),
    ("M3-Quota", "M3-Quota — 18/18 District Floor"),
    ("M1-Geo", "M1-Geo — Pure Efficiency"),
    ("M1-Raw", "M1-Raw — Unconstrained Harbour"),
    ("M2", "M2 — Uncapacitated Minimax"),
    ("M2-Load", "M2-Load — Load-Capped Minimax"),
    ("M0", "M0 — Naive Greedy Baseline"),
)
URBAN_XLIM: tuple[float, float] = (825_000.0, 846_500.0)
URBAN_YLIM: tuple[float, float] = (811_500.0, 831_000.0)
ThemeName = Literal["light", "dark"]
LabelMode = Literal["district", "callout"]

TABLEAU_COLUMNS: tuple[str, ...] = (
    "model",
    "zone_id",
    "zone_name",
    "district",
    "macro_region",
    "zone_lon",
    "zone_lat",
    "need_a_pct",
    "population",
    "low_income_households",
    "elderly_population",
    "lone_parent_households",
    "assigned_site_id",
    "assigned_site_name",
    "assigned_site_district",
    "site_lon",
    "site_lat",
    "distance_km",
    "is_structural_pin",
    "within_1_5km",
    "cross_water_violation",
    "site_load_pct",
    "site_zone_count",
)
SPIDER_COLUMNS: tuple[str, ...] = (
    "path_id",
    "path_order",
    "point_role",
    "lon",
    "lat",
    "need_a_pct",
    "site_load_pct",
)
OPEN_COLUMNS: tuple[str, ...] = (
    "site_id",
    "site_name",
    "district",
    "macro_region",
    "site_lon",
    "site_lat",
    "site_load_pct",
    "assigned_zones_count",
    "is_at_6_4_cap",
)
_ROUND_DIGITS: dict[str, int] = {
    "zone_lon": 6,
    "zone_lat": 6,
    "site_lon": 6,
    "site_lat": 6,
    "lon": 6,
    "lat": 6,
    "need_a_pct": 6,
    "distance_km": 6,
    "site_load_pct": 6,
}
_FORBIDDEN_FIGURES: frozenset[str] = frozenset(
    {
        "fig1_spatial_network_map.png",
        "fig2_pareto_tradeoff_curve.png",
        "fig3_access_distribution_comparison.png",
        "fig4_district_winners_losers.png",
    }
)
_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", "node_modules", ".venv", "venv", "__pycache__", ".cursor", ".conda"}
)
_GEOM_RE = re.compile(
    r'"type"\s*:\s*"(Polygon|MultiPolygon|Point|MultiPoint|LineString|MultiLineString)"'
)
_HALL_SUFFIXES: tuple[str, ...] = (
    " Community Complex",
    " Community Centre",
    " Community Center",
    " Community Hall",
    " Sports Centre",
    " Sports Center",
)

_DARK_NEED = LinearSegmentedColormap.from_list(
    "need_glow",
    ("#4a1c12", "#c2410c", "#f59e0b", "#fff1d6"),
)


class MapStyle(TypedDict):
    sea: str
    land: str
    land_edge: str
    text: str
    muted: str
    spider: str
    spider_alpha: float
    spider_lw: float
    cross: str
    star_face: str
    star_edge: str
    banner_face: str
    banner_edge: str
    grid: str
    zone_edge: str
    glow: bool
    label_face: str
    label_edge: str
    land_lw: float


_LIGHT: MapStyle = {
    "sea": "#d6e6f3",
    "land": "#f7f4ee",
    "land_edge": "#5f7386",
    "text": "#1e293b",
    "muted": "#475569",
    "spider": "#7b8ea3",
    "spider_alpha": 0.42,
    "spider_lw": 0.42,
    "cross": "#ea580c",
    "star_face": "#0f172a",
    "star_edge": "#ffffff",
    "banner_face": "#ffffff",
    "banner_edge": "#cbd5e1",
    "grid": "#ffffff",
    "zone_edge": "#ffffff",
    "glow": False,
    "label_face": "#ffffff",
    "label_edge": "none",
    "land_lw": 0.35,
}
_DARK: MapStyle = {
    "sea": "#0d1117",
    "land": "#1e293b",
    "land_edge": "#64748b",
    "text": "#e6edf3",
    "muted": "#9aa7b5",
    "spider": "#9ae8ff",
    "spider_alpha": 0.40,
    "spider_lw": 0.55,
    "cross": "#fb923c",
    "star_face": "#ffe7a3",
    "star_edge": "#ffffff",
    "banner_face": "#161b22",
    "banner_edge": "#30363d",
    "grid": "#243044",
    "zone_edge": "none",
    "glow": True,
    "label_face": "#0d1117",
    "label_edge": "#3d4f66",
    "land_lw": 0.4,
}


def _style_for(theme: ThemeName) -> MapStyle:
    if theme == "light":
        return _LIGHT
    if theme == "dark":
        return _DARK
    unexpected: Never = theme
    raise AssertionError(unexpected)


def _need_cmap(theme: ThemeName):
    if theme == "light":
        return plt.get_cmap("YlOrRd")
    if theme == "dark":
        return _DARK_NEED
    unexpected: Never = theme
    raise AssertionError(unexpected)


def _cap_pct() -> float:
    return 100.0 * float(config.TAU_HEADLINE) / float(config.P_HEADLINE)


def _fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1_048_576:
        return f"{num_bytes / 1_048_576:.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protected_paths() -> list[Path]:
    paths = [
        config.FIGURES_DIR / name
        for name in (
            "fig1_spatial_network_map.png",
            "fig2_pareto_tradeoff_curve.png",
            "fig3_access_distribution_comparison.png",
            "fig4_district_winners_losers.png",
        )
    ]
    if config.TABLES_DIR.is_dir():
        paths.extend(sorted(config.TABLES_DIR.glob("*.csv")))
    if config.CLEANED_DIR.is_dir():
        paths.extend(sorted(config.CLEANED_DIR.glob("*.csv")))
        audit = config.CLEANED_DIR / "data_prep_audit.txt"
        if audit.is_file():
            paths.append(audit)
    return paths


def _fingerprint(paths: Sequence[Path]) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in paths:
        key = str(path.resolve())
        found[key] = _sha256(path) if path.is_file() else "MISSING"
    return found


def _is_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _assert_safe_output(path: Path) -> None:
    if path.name in _FORBIDDEN_FIGURES:
        raise RuntimeError(f"Refusing to overwrite publication figure {path.name}")
    if _is_inside(path, config.TABLES_DIR) or _is_inside(path, config.CLEANED_DIR):
        raise RuntimeError(f"Refusing to write into solver or cleaned tables: {path}")


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    _assert_safe_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def _rounded(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = frame.loc[:, list(columns)].copy()
    for column, digits in _ROUND_DIGITS.items():
        if column in out.columns:
            out[column] = out[column].astype(float).round(digits)
    return out


def _peek_polygon(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            chunk = handle.read(200_000)
    except OSError:
        return False
    match = _GEOM_RE.search(chunk)
    return bool(match) and match.group(1) in {"Polygon", "MultiPolygon"}


def _rank_polygon(path: Path) -> tuple[int, int, int]:
    name = path.name.lower()
    score = 0
    if "dcca" in name:
        score += 5
    if "coast" in name or "shore" in name:
        score += 4
    if "land" in name or "boundary" in name:
        score += 1
    outside = int(config.PROJECT_ROOT.resolve() not in path.resolve().parents)
    return (score, outside, path.stat().st_size)


def _find_polygon_geojson() -> Path:
    """Search sibling and parent folders. Prefer a polygon layer and do not copy it."""
    search_root = config.PROJECT_ROOT.parent.parent
    found: list[Path] = []
    seen: set[Path] = set()
    if search_root.is_dir():
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS and not name.startswith(".")]
            for filename in filenames:
                if not filename.lower().endswith(".geojson"):
                    continue
                path = (Path(dirpath) / filename).resolve()
                if path in seen:
                    continue
                seen.add(path)
                found.append(path)
    polygons = [path for path in found if _peek_polygon(path)]
    if not polygons:
        raise FileNotFoundError(
            f"No polygon GeoJSON found under {search_root}. "
            "Point files in data/ are not a coastline."
        )
    polygons.sort(key=_rank_polygon, reverse=True)
    chosen = polygons[0]
    if _is_inside(chosen, config.PROJECT_ROOT) and chosen.stat().st_size > SIZE_LIMIT_BYTES:
        raise RuntimeError(
            f"{chosen} is inside the git repo and exceeds 5 MB. "
            "Read the census polygons from their original folder."
        )
    return chosen


def _batch_transform(coords: Any, transformer: Any) -> Any:
    if isinstance(coords, list) and coords and _is_vertex(coords[0]):
        array = np.asarray(coords, dtype=float)
        if array.ndim != 2 or array.shape[1] < 2:
            return coords
        if transformer is None:
            return array[:, :2].tolist()
        easting, northing = transformer.transform(array[:, 0], array[:, 1])
        return np.column_stack((easting, northing)).tolist()
    if isinstance(coords, list):
        return [_batch_transform(item, transformer) for item in coords]
    return coords


def _walk_geoms(geom: Any) -> list[dict[str, Any]]:
    if not isinstance(geom, dict):
        return []
    kind = geom.get("type")
    if kind == "GeometryCollection":
        children: list[dict[str, Any]] = []
        for child in geom.get("geometries") or []:
            children.extend(_walk_geoms(child))
        return children
    return [geom]


def _rdp_keep(points: np.ndarray, tolerance: float) -> np.ndarray:
    count = int(points.shape[0])
    keep = np.zeros(count, dtype=bool)
    if count == 0:
        return keep
    keep[0] = True
    if count == 1:
        return keep
    keep[-1] = True
    if count <= 3:
        keep[:] = True
        return keep
    stack: list[tuple[int, int]] = [(0, count - 1)]
    tol2 = float(tolerance) * float(tolerance)
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        segment = points[end] - points[start]
        length2 = float(segment @ segment)
        window = points[start + 1 : end]
        if length2 <= 1e-12:
            delta = window - points[start]
        else:
            rel = window - points[start]
            scale = np.clip((rel @ segment) / length2, 0.0, 1.0)
            delta = window - (points[start] + scale[:, None] * segment)
        dist2 = np.einsum("ij,ij->i", delta, delta)
        dist2 = np.nan_to_num(dist2, nan=0.0, posinf=0.0, neginf=0.0)
        pivot = int(np.argmax(dist2))
        if float(dist2[pivot]) <= tol2:
            continue
        mid = start + 1 + pivot
        keep[mid] = True
        stack.append((start, mid))
        stack.append((mid, end))
    return keep


def _simplify_closed(ring: np.ndarray, tolerance: float) -> np.ndarray:
    xy = np.asarray(ring[:, :2], dtype=float)
    if len(xy) >= 2 and np.allclose(xy[0], xy[-1]):
        core = xy[:-1]
    else:
        core = xy
    if len(core) <= 4:
        simplified = core
    else:
        closed = np.vstack([core, core[0]])
        simplified = closed[_rdp_keep(closed, tolerance)][:-1]
        if len(simplified) < 3:
            simplified = core
    if len(simplified) == 0:
        return simplified
    if not np.allclose(simplified[0], simplified[-1]):
        simplified = np.vstack([simplified, simplified[0]])
    return simplified


def _load_land(path: Path, zone_xy: np.ndarray) -> tuple[list[tuple[np.ndarray, list[np.ndarray]]], str]:
    started = time.perf_counter()
    payload = json.loads(path.read_text(encoding="utf-8"))
    features = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features, list):
        raise ValueError(f"{path} is not a GeoJSON FeatureCollection")
    raw: list[tuple[str, Any]] = []
    first: tuple[float, float] | None = None
    for feature in features:
        if not isinstance(feature, dict):
            continue
        for geom in _walk_geoms(feature.get("geometry")):
            kind = str(geom.get("type") or "")
            coords = geom.get("coordinates")
            if kind not in {"Polygon", "MultiPolygon"} or coords is None:
                continue
            raw.append((kind, coords))
            if first is None:
                first = _first_xy(coords)
    if first is None:
        raise ValueError(f"No polygon vertices in {path}")
    mode = _classify_vertex(first)
    if mode == "scatter_only":
        raise ValueError(f"Coordinates in {path} are neither WGS84 nor HK1980")
    transformer = None
    if mode == "wgs84":
        transformer = Transformer.from_crs("EPSG:4326", "EPSG:2326", always_xy=True)
    records = [
        {"geometry_type": kind, "coordinates": _batch_transform(coords, transformer)}
        for kind, coords in raw
    ]
    zx = float(np.nanmedian(zone_xy[:, 0]))
    zy = float(np.nanmedian(zone_xy[:, 1]))
    polygons: list[tuple[np.ndarray, list[np.ndarray]]] = []
    vertices = 0
    for exterior, holes in _iter_polygons(records):
        ext = _simplify_closed(exterior, LAND_SIMPLIFY_M)
        if len(ext) < 4 or abs(_signed_area(ext)) < 1.0:
            continue
        centroid_x = float(np.mean(ext[:, 0]))
        centroid_y = float(np.mean(ext[:, 1]))
        if abs(centroid_x - zx) > 80_000 or abs(centroid_y - zy) > 80_000:
            continue
        kept_holes: list[np.ndarray] = []
        for hole in holes:
            simplified = _simplify_closed(hole, LAND_SIMPLIFY_M)
            if len(simplified) >= 4 and abs(_signed_area(simplified)) >= 1.0:
                kept_holes.append(simplified)
                vertices += int(len(simplified))
        polygons.append((ext, kept_holes))
        vertices += int(len(ext))
    if not polygons:
        raise ValueError(f"No land polygons remained after simplifying {path}")
    elapsed = time.perf_counter() - started
    print(
        f"Land polygons: {path} ({_fmt_size(path.stat().st_size)}, {mode}), "
        f"{len(polygons)} parts, {vertices} vertices after {LAND_SIMPLIFY_M:.0f} m simplify, "
        f"{elapsed:.1f}s. Read in place; not copied.",
        flush=True,
    )
    return polygons, mode


def _first_xy(coords: Any) -> tuple[float, float] | None:
    if _is_vertex(coords):
        return (float(coords[0]), float(coords[1]))
    if isinstance(coords, list):
        for item in coords:
            found = _first_xy(item)
            if found is not None:
                return found
    return None


def _require_solved(name: str, result: SolveResult) -> None:
    if not result.is_solved or len(result.x_sol) != config.N_ZONES:
        raise RuntimeError(
            f"{name} status={result.status} solver={result.solver_package} "
            f"assigned={len(result.x_sol)} open={len(result.y_sol)} extras={result.extras}"
        )
    open_ids = [str(site_id) for site_id, flag in result.y_sol.items() if int(flag) == 1]
    if len(open_ids) != config.P_HEADLINE:
        raise RuntimeError(f"{name} opened {len(open_ids)} sites, expected {config.P_HEADLINE}")
    assigned = {str(site_id) for site_id in result.x_sol.values()}
    missing = sorted(assigned - set(open_ids))
    if missing:
        raise RuntimeError(f"{name} assigns zones to closed sites: {missing[:8]}")


def _solve_headline(prepared: PreparedData) -> dict[str, SolveResult]:
    """Solve the headline portfolio at p=25 and Need_A.

    M3 and M3-Quota pass the published knee ``HEADLINE_D_MAX_KM`` and tau=1.6.
    M2 is ``solve_m2`` with tau left unset (uncapacitated effective minimax):
    D_max is not a constraint, because L is the objective. M2-Load is
    ``solve_m2_load`` at tau=1.6, also without a D_max filter. Those two use
    the 180-second headline minimax limit from the experiment runner.
    """
    if config.P_HEADLINE != 25 or config.NEED_HEADLINE != "Need_A" or float(config.TAU_HEADLINE) != 1.6:
        raise RuntimeError("config.py headline no longer matches the GIS pack (p=25, Need_A, tau=1.6).")
    adapter = SolverAdapter()
    saved_limit = float(adapter.time_limit_sec)
    p = config.P_HEADLINE
    need = config.NEED_HEADLINE

    def _solve_m2() -> SolveResult:
        adapter.time_limit_sec = HEADLINE_MINIMAX_TIME_LIMIT_SEC
        try:
            return solve_m2(adapter, prepared, p=p, need_col=need)
        finally:
            adapter.time_limit_sec = saved_limit

    def _solve_m2_load() -> SolveResult:
        adapter.time_limit_sec = HEADLINE_MINIMAX_TIME_LIMIT_SEC
        try:
            return solve_m2_load(
                adapter,
                prepared,
                p=p,
                need_col=need,
                tau=float(config.TAU_HEADLINE),
            )
        finally:
            adapter.time_limit_sec = saved_limit

    jobs: tuple[tuple[str, Callable[[], SolveResult]], ...] = (
        ("M0", lambda: solve_m0(prepared, p=p, need_col=need)),
        ("M1-Raw", lambda: solve_m1_raw(adapter, prepared, p=p, need_col=need)),
        ("M1-Geo", lambda: solve_m1_geo(adapter, prepared, p=p, need_col=need)),
        ("M2", _solve_m2),
        ("M2-Load", _solve_m2_load),
        (
            "M3",
            lambda: solve_m3(
                adapter,
                prepared,
                p=p,
                d_max=HEADLINE_D_MAX_KM,
                need_col=need,
                tau=float(config.TAU_HEADLINE),
                district_quota=False,
            ),
        ),
        (
            "M3-Quota",
            lambda: solve_m3(
                adapter,
                prepared,
                p=p,
                d_max=HEADLINE_D_MAX_KM,
                need_col=need,
                tau=float(config.TAU_HEADLINE),
                district_quota=True,
            ),
        ),
    )
    solved: dict[str, SolveResult] = {}
    for name, call in jobs:
        print(f"Solving {name}...", flush=True)
        result = call()
        fallback = result.extras.get("backend_fallback")
        print(
            f"  {name}: {result.status} via {result.solver_package} "
            f"in {result.runtime_sec:.1f}s, open={len(result.y_sol)}, assigned={len(result.x_sol)}",
            flush=True,
        )
        if fallback:
            print(f"  fallback: {fallback}", flush=True)
        _require_solved(name, result)
        solved[name] = result
    return solved


def _solution_frame(
    prepared: PreparedData,
    result: SolveResult,
    model: str,
    floors: pd.Series,
    to_wgs: Transformer,
) -> pd.DataFrame:
    zones = prepared.zones.copy()
    zones["zone_id"] = zones["zone_id"].astype(str)
    sites = prepared.sites.copy()
    sites["site_id"] = sites["site_id"].astype(str)
    assigned = pd.DataFrame(
        {
            "zone_id": [str(zone_id) for zone_id in result.x_sol.keys()],
            "assigned_site_id": [str(site_id) for site_id in result.x_sol.values()],
        }
    )
    if assigned["zone_id"].duplicated().any() or len(assigned) != len(zones):
        raise RuntimeError(f"{model} assignment does not cover each zone once")
    base = zones.loc[
        :,
        [
            "zone_id",
            "zone_name",
            "district_clean",
            "macro_region",
            "x_coord",
            "y_coord",
            "Need_A",
            "population",
            "low_income_households",
            "elderly_population",
            "lone_parent_households",
        ],
    ].rename(columns={"district_clean": "district", "x_coord": "zx", "y_coord": "zy"})
    frame = base.merge(assigned, on="zone_id", how="left", validate="one_to_one")
    if frame["assigned_site_id"].isna().any():
        missing = frame.loc[frame["assigned_site_id"].isna(), "zone_id"].head(8).tolist()
        raise RuntimeError(f"{model} left zones unassigned: {missing}")
    site_attr = sites.rename(
        columns={
            "site_id": "assigned_site_id",
            "site_name": "assigned_site_name",
            "district_clean": "assigned_site_district",
            "macro_region": "assigned_site_region",
            "x_coord": "sx",
            "y_coord": "sy",
        }
    )
    site_cols = [
        "assigned_site_id",
        "assigned_site_name",
        "assigned_site_district",
        "assigned_site_region",
        "sx",
        "sy",
    ]
    frame = frame.merge(
        site_attr.loc[:, site_cols].drop_duplicates("assigned_site_id"),
        on="assigned_site_id",
        how="left",
        validate="many_to_one",
    )
    if frame[["sx", "sy", "assigned_site_name"]].isna().any().any():
        raise RuntimeError(f"{model} references a site that is not in the candidate table")

    distance = prepared.dist_matrix
    row_idx = distance.index.astype(str).get_indexer(frame["zone_id"])
    col_idx = distance.columns.astype(str).get_indexer(frame["assigned_site_id"])
    if np.any(row_idx < 0) or np.any(col_idx < 0):
        raise KeyError(f"{model} ids are missing from the distance matrix")
    frame["distance_km"] = distance.to_numpy(dtype=float)[row_idx, col_idx]

    barrier = prepared.a_matrix
    a_row = barrier.index.astype(str).get_indexer(frame["zone_id"])
    a_col = barrier.columns.astype(str).get_indexer(frame["assigned_site_id"])
    known = (a_row >= 0) & (a_col >= 0)
    allowed = np.zeros(len(frame), dtype=bool)
    if bool(known.any()):
        allowed[known] = np.asarray(barrier.to_numpy()[a_row[known], a_col[known]], dtype=bool)
    frame["cross_water_violation"] = (~allowed).astype(int)

    dmin = floors.reindex(frame["zone_id"].astype(str)).to_numpy(dtype=float)
    travelled = frame["distance_km"].to_numpy(dtype=float)
    frame["is_structural_pin"] = (np.isfinite(dmin) & (travelled <= dmin + 1e-6)).astype(int)
    frame["within_1_5km"] = (np.isfinite(travelled) & (travelled <= 1.5)).astype(int)
    frame["site_load_pct"] = (
        frame.groupby("assigned_site_id", sort=False)["Need_A"].transform("sum").to_numpy(dtype=float) * 100.0
    )
    frame["site_zone_count"] = (
        frame.groupby("assigned_site_id", sort=False)["zone_id"].transform("count").astype(int)
    )
    frame["need_a_pct"] = frame["Need_A"].to_numpy(dtype=float) * 100.0
    frame["model"] = model
    zone_lon, zone_lat = to_wgs.transform(frame["zx"].to_numpy(dtype=float), frame["zy"].to_numpy(dtype=float))
    site_lon, site_lat = to_wgs.transform(frame["sx"].to_numpy(dtype=float), frame["sy"].to_numpy(dtype=float))
    frame["zone_lon"] = zone_lon
    frame["zone_lat"] = zone_lat
    frame["site_lon"] = site_lon
    frame["site_lat"] = site_lat
    for column in (
        "population",
        "low_income_households",
        "elderly_population",
        "lone_parent_households",
        "site_zone_count",
        "is_structural_pin",
        "within_1_5km",
        "cross_water_violation",
    ):
        frame[column] = frame[column].astype(int)
    return frame


def _star_frame(prepared: PreparedData, result: SolveResult, frame: pd.DataFrame, to_wgs: Transformer) -> pd.DataFrame:
    open_ids = list(dict.fromkeys(str(site_id) for site_id, flag in result.y_sol.items() if int(flag) == 1))
    sites = prepared.sites.copy()
    sites["site_id"] = sites["site_id"].astype(str)
    stars = sites.loc[
        sites["site_id"].isin(open_ids),
        ["site_id", "site_name", "district_clean", "macro_region", "x_coord", "y_coord"],
    ].copy()
    stars = stars.rename(columns={"district_clean": "district", "x_coord": "x", "y_coord": "y"})
    stats = frame.groupby("assigned_site_id", sort=False).agg(
        weight=("Need_A", "sum"),
        assigned_zones_count=("zone_id", "count"),
    )
    stars = stars.merge(stats, left_on="site_id", right_index=True, how="left", validate="one_to_one")
    stars["weight"] = stars["weight"].fillna(0.0)
    stars["assigned_zones_count"] = stars["assigned_zones_count"].fillna(0).astype(int)
    stars["site_load_pct"] = stars["weight"].to_numpy(dtype=float) * 100.0
    stars["is_at_6_4_cap"] = (stars["site_load_pct"] >= _cap_pct() - CAP_TOLERANCE_PCT).astype(int)
    site_lon, site_lat = to_wgs.transform(stars["x"].to_numpy(dtype=float), stars["y"].to_numpy(dtype=float))
    stars["site_lon"] = site_lon
    stars["site_lat"] = site_lat
    stars = stars.sort_values("site_id", kind="mergesort").reset_index(drop=True)
    if len(stars) != config.P_HEADLINE:
        raise RuntimeError(f"Expected {config.P_HEADLINE} open pantries, found {len(stars)}")
    return stars


def _banner(frame: pd.DataFrame) -> str:
    weight = frame["Need_A"].to_numpy(dtype=float)
    distance = frame["distance_km"].to_numpy(dtype=float)
    mass = float(weight.sum())
    average = float(np.dot(weight, distance) / mass) if mass > 0 else float("nan")
    peak = float(frame["site_load_pct"].max())
    crossings = int(frame["cross_water_violation"].sum())
    return f"Avg {average:.2f} km | Peak load {peak:.1f}% | Cross-water {crossings}"


def _effective_l_km(frame: pd.DataFrame) -> float:
    """Worst assigned km among zones that are not already at their structural minimum.

    Matches ``models.effective_worst_case`` when every zone has a finite floor:
    a structural pin does not raise L. If every zone is pinned, return the
    small positive floor used by the minimax models.
    """
    distance = frame["distance_km"].to_numpy(dtype=float)
    pinned = frame["is_structural_pin"].to_numpy(dtype=int).astype(bool)
    free = distance[~pinned]
    free = free[np.isfinite(free)]
    if free.size == 0:
        return float(config.EFFECTIVE_L_FLOOR_KM)
    return float(free.max())


def _spider_frame(frame: pd.DataFrame) -> pd.DataFrame:
    zone_rows = pd.DataFrame(
        {
            "path_id": frame["zone_id"].to_numpy(),
            "path_order": np.ones(len(frame), dtype=int),
            "point_role": "Demand Zone",
            "lon": frame["zone_lon"].to_numpy(dtype=float),
            "lat": frame["zone_lat"].to_numpy(dtype=float),
            "need_a_pct": frame["need_a_pct"].to_numpy(dtype=float),
            "site_load_pct": frame["site_load_pct"].to_numpy(dtype=float),
            "_seq": np.arange(len(frame)),
        }
    )
    hall_rows = pd.DataFrame(
        {
            "path_id": frame["zone_id"].to_numpy(),
            "path_order": np.full(len(frame), 2, dtype=int),
            "point_role": "Open Pantry",
            "lon": frame["site_lon"].to_numpy(dtype=float),
            "lat": frame["site_lat"].to_numpy(dtype=float),
            "need_a_pct": frame["need_a_pct"].to_numpy(dtype=float),
            "site_load_pct": frame["site_load_pct"].to_numpy(dtype=float),
            "_seq": np.arange(len(frame)),
        }
    )
    stacked = pd.concat([zone_rows, hall_rows], ignore_index=True)
    stacked = stacked.sort_values(["_seq", "path_order"], kind="mergesort").drop(columns="_seq")
    return stacked.reset_index(drop=True)


def _nearest_islands(prepared: PreparedData, zone_id: str, limit: int = 5) -> str:
    sites = prepared.sites.copy()
    sites["site_id"] = sites["site_id"].astype(str)
    islands = sites.loc[sites["macro_region"].eq("Islands"), ["site_id", "site_name"]]
    row = prepared.dist_matrix.loc[zone_id].copy()
    row.index = row.index.astype(str)
    picked = row.loc[row.index.isin(islands["site_id"])].astype(float).sort_values()
    names = islands.set_index("site_id")["site_name"]
    parts = [f"{site_id} {names.get(site_id, site_id)} {km:.3f} km" for site_id, km in picked.head(limit).items()]
    return "; ".join(parts)


def _verify_frames(
    prepared: PreparedData,
    results: dict[str, SolveResult],
    frames: dict[str, pd.DataFrame],
    spider: pd.DataFrame,
    open_sites: pd.DataFrame,
) -> None:
    if abs(float(frames["M3"]["need_a_pct"].sum()) - 100.0) > 1e-4:
        raise RuntimeError("Need_A shares do not sum to 100")
    for name in MODEL_ORDER:
        frame = frames[name]
        if len(frame) != config.N_ZONES or frame["zone_id"].nunique() != config.N_ZONES:
            raise RuntimeError(f"{name} does not have {config.N_ZONES} zones")
        if list(_rounded(frame, TABLEAU_COLUMNS).columns) != list(TABLEAU_COLUMNS):
            raise RuntimeError(f"{name} export columns drifted")
        loads = frame.drop_duplicates("assigned_site_id")["site_load_pct"].sum()
        if abs(float(loads) - 100.0) > 1e-4:
            raise RuntimeError(f"{name} site loads sum to {loads}, expected 100")
        counts = frame.groupby("assigned_site_id", sort=False)["zone_id"].transform("count")
        if not np.array_equal(counts.to_numpy(dtype=int), frame["site_zone_count"].to_numpy(dtype=int)):
            raise RuntimeError(f"{name} site_zone_count does not match the assignment")
    for name in ("M1-Geo", "M2", "M2-Load", "M3", "M3-Quota"):
        crossings = int(frames[name]["cross_water_violation"].sum())
        if crossings != 0:
            raise RuntimeError(f"{name} has {crossings} cross-water assignments")
    m0_extra = int(results["M0"].extras.get("water_barrier_violations", -1))
    m0_count = int(frames["M0"]["cross_water_violation"].sum())
    if m0_extra != m0_count:
        raise RuntimeError(f"M0 logged {m0_extra} water fallbacks but a_ij marks {m0_count}")

    m3 = frames["M3"]
    t09 = m3.loc[m3["zone_id"].eq("T09")]
    if len(t09) != 1:
        raise RuntimeError("T09 is missing from the M3 assignment")
    t09_row = t09.iloc[0]
    if t09_row["assigned_site_region"] != "Islands" or t09_row["assigned_site_id"] != "S047":
        raise RuntimeError(
            "T09 should stay on an Islands hall, expected S047 Cheung Chau. "
            f"Got {t09_row['assigned_site_id']} {t09_row['assigned_site_name']} "
            f"({t09_row['assigned_site_region']}). Nearest Islands halls: "
            f"{_nearest_islands(prepared, 'T09')}"
        )
    peng = m3.loc[m3["zone_name"].astype(str).str.contains("Peng Chau", case=False)]
    if len(peng) != 1:
        raise RuntimeError(f"Expected one Peng Chau zone, found {len(peng)}")
    peng_row = peng.iloc[0]
    if peng_row["assigned_site_region"] != "Islands" or "Tuen Mun" in str(peng_row["assigned_site_district"]):
        raise RuntimeError(
            "Peng Chau should stay inside Islands. "
            f"Got {peng_row['assigned_site_id']} {peng_row['assigned_site_name']} "
            f"in {peng_row['assigned_site_district']} ({peng_row['assigned_site_region']})."
        )
    if len(open_sites) != config.P_HEADLINE:
        raise RuntimeError(f"Open pantry table has {len(open_sites)} rows")
    if len(spider) != 2 * config.N_ZONES:
        raise RuntimeError(f"Spider table has {len(spider)} rows, expected {2 * config.N_ZONES}")
    order_counts = spider["path_order"].value_counts()
    if int(order_counts.get(1, 0)) != config.N_ZONES or int(order_counts.get(2, 0)) != config.N_ZONES:
        raise RuntimeError("Spider path_order is not two rows per zone")
    if set(spider["point_role"]) != {"Demand Zone", "Open Pantry"}:
        raise RuntimeError(f"Unexpected spider roles: {set(spider['point_role'])}")


def _print_report(frames: dict[str, pd.DataFrame]) -> None:
    print("GIS pack verification", flush=True)
    for name in MODEL_ORDER:
        print(
            f"  {name} cross-water {int(frames[name]['cross_water_violation'].sum())} | "
            f"{_banner(frames[name])} | Effective L {_effective_l_km(frames[name]):.3f} km",
            flush=True,
        )
    t09 = frames["M3"].loc[frames["M3"]["zone_id"].eq("T09")].iloc[0]
    peng = frames["M3"].loc[frames["M3"]["zone_name"].astype(str).str.contains("Peng Chau", case=False)].iloc[0]
    print(
        f"  T09 {t09['zone_id']} -> {t09['assigned_site_id']} {t09['assigned_site_name']} "
        f"({t09['assigned_site_region']})",
        flush=True,
    )
    print(
        f"  Peng Chau {peng['zone_id']} {peng['zone_name']} -> {peng['assigned_site_id']} "
        f"{peng['assigned_site_name']} ({peng['assigned_site_region']})",
        flush=True,
    )


def _draw_land(ax: Any, polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]], style: MapStyle) -> None:
    ordered = sorted(polygons, key=lambda item: abs(_signed_area(item[0])), reverse=True)
    for exterior, holes in ordered:
        chunks_v: list[np.ndarray] = []
        chunks_c: list[np.ndarray] = []
        exterior_v, exterior_c = _path_from_ring(exterior)
        if len(exterior_c) == 0:
            continue
        chunks_v.append(exterior_v)
        chunks_c.append(exterior_c)
        sign = _signed_area(exterior)
        for hole in holes:
            wound = hole[::-1] if sign * _signed_area(hole) > 0 else hole
            hole_v, hole_c = _path_from_ring(wound)
            if len(hole_c) == 0:
                continue
            chunks_v.append(hole_v)
            chunks_c.append(hole_c)
        path = MplPath(np.concatenate(chunks_v), np.concatenate(chunks_c))
        ax.add_patch(
            PathPatch(
                path,
                facecolor=style["land"],
                edgecolor=style["land_edge"],
                linewidth=style["land_lw"],
                joinstyle="round",
                capstyle="round",
                antialiased=True,
                zorder=1,
            )
        )


def _add_lines(ax: Any, frame: pd.DataFrame, mask: np.ndarray, color: str, alpha: float, width: float, zorder: float) -> None:
    if not bool(mask.any()):
        return
    part = frame.iloc[np.flatnonzero(mask)]
    start = part.loc[:, ["zx", "zy"]].to_numpy(dtype=float)
    end = part.loc[:, ["sx", "sy"]].to_numpy(dtype=float)
    segments = np.stack((start, end), axis=1)
    ax.add_collection(LineCollection(segments, colors=color, linewidths=width, alpha=alpha, zorder=zorder))


def _zone_sizes(need_pct: np.ndarray, base: float, gain: float) -> np.ndarray:
    peak = float(np.nanmax(need_pct)) if len(need_pct) else 1.0
    if not np.isfinite(peak) or peak <= 0:
        peak = 1.0
    return base + gain * (need_pct / peak)


def _star_sizes(load: np.ndarray, base: float, gain: float) -> np.ndarray:
    peak = float(np.nanmax(load)) if len(load) else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return np.full(len(load), base)
    return base + gain * (load / peak)


def _style_axis(ax: Any, style: MapStyle, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor(style["sea"])
    ax.set_xlabel("Easting (m, HK1980 Grid)", fontsize=9, color=style["text"], labelpad=3)
    ax.set_ylabel("Northing (m, HK1980 Grid)", fontsize=9, color=style["text"])
    formatter = FuncFormatter(lambda value, _pos: f"{value:,.0f}")
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=4))
    ax.tick_params(colors=style["muted"], labelsize=8, length=3)
    for spine in ax.spines.values():
        spine.set_color(style["land_edge"])
        spine.set_linewidth(0.6)
    ax.grid(True, linestyle=":", linewidth=0.45, color=style["grid"], alpha=0.95)
    ax.set_axisbelow(True)


def _scatter_zones(
    ax: Any,
    frame: pd.DataFrame,
    sizes: np.ndarray,
    cmap: Any,
    norm: Normalize,
    style: MapStyle,
) -> None:
    need = frame["need_a_pct"].to_numpy(dtype=float)
    if style["glow"]:
        rgba = cmap(norm(need))
        for factor, alpha in ((5.8, 0.055), (3.1, 0.12), (1.7, 0.26)):
            halo = np.array(rgba, copy=True)
            halo[:, 3] = alpha
            ax.scatter(frame["zx"], frame["zy"], s=sizes * factor, c=halo, linewidths=0, zorder=3)
        core = np.array(rgba, copy=True)
        core[:, 3] = 0.96
        ax.scatter(frame["zx"], frame["zy"], s=sizes, c=core, linewidths=0, zorder=4)
        return
    ax.scatter(
        frame["zx"],
        frame["zy"],
        s=sizes,
        c=need,
        cmap=cmap,
        norm=norm,
        linewidths=0.25,
        edgecolors=style["zone_edge"],
        alpha=0.94,
        zorder=4,
    )


def _scatter_stars(ax: Any, stars: pd.DataFrame, sizes: np.ndarray, style: MapStyle, mark_cap: bool) -> None:
    if mark_cap:
        edges = np.where(stars["is_at_6_4_cap"].to_numpy(dtype=int) == 1, "#c2410c", style["star_edge"])
    else:
        edges = style["star_edge"]
    ax.scatter(
        stars["x"],
        stars["y"],
        s=sizes,
        marker="*",
        c=style["star_face"],
        edgecolors=edges,
        linewidths=0.65,
        zorder=5,
    )


def _legend(fig: Figure, style: MapStyle, show_cross: bool, anchor: tuple[float, float]) -> None:
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f4a261",
            markeredgecolor="white",
            markersize=7,
            label="Demand zone (Need_A)",
        ),
        Line2D([0], [0], color=style["spider"], lw=1.3, alpha=0.95, label="Assignment"),
    ]
    if show_cross:
        handles.append(Line2D([0], [0], color=style["cross"], lw=1.4, label="Cross-water fallback"))
    handles.append(
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=style["star_face"],
            markeredgecolor=style["star_edge"],
            markersize=13,
            label="Open pantry (load)",
        )
    )
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=anchor,
    )
    for text in legend.get_texts():
        text.set_color(style["text"])


def _add_colorbar(fig: Figure, axes: Any, cmap: Any, norm: Normalize, style: MapStyle) -> None:
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    colorbar = fig.colorbar(mappable, ax=axes, fraction=0.034, pad=0.02)
    colorbar.set_label("Share of territory-wide Need_A (%)", fontsize=9)
    colorbar.ax.yaxis.label.set_color(style["text"])
    colorbar.ax.tick_params(colors=style["text"], labelsize=8)
    colorbar.outline.set_edgecolor(style["land_edge"])
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.2f}"))


def _data_limits(
    polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]],
    frame: pd.DataFrame,
    stars: pd.DataFrame,
) -> tuple[tuple[float, float], tuple[float, float]]:
    chunks = [
        frame.loc[:, ["zx", "zy"]].to_numpy(dtype=float),
        stars.loc[:, ["x", "y"]].to_numpy(dtype=float),
    ]
    chunks.extend(exterior[:, :2] for exterior, _holes in polygons)
    xy = np.concatenate(chunks, axis=0)
    finite = np.isfinite(xy).all(axis=1)
    xy = xy[finite]
    min_x, min_y = xy.min(axis=0)
    max_x, max_y = xy.max(axis=0)
    pad_x = max(float(max_x - min_x) * 0.035, 700.0)
    pad_y = max(float(max_y - min_y) * 0.05, 700.0)
    return (float(min_x - pad_x), float(max_x + pad_x)), (float(min_y - pad_y), float(max_y + pad_y))


def _label_px(text: str, fontsize: float, dpi: float) -> tuple[float, float]:
    prop = FontProperties(size=fontsize)
    width = 1.0
    height = 0.0
    for line in text.split("\n"):
        extent = TextPath((0, 0), line if line else " ", prop=prop).get_extents()
        width = max(width, float(extent.width))
        height += float(extent.height) + fontsize * 0.35
    pad = fontsize * 1.2
    return (width + pad) * dpi / 72.0, (height + pad * 0.45) * dpi / 72.0


def _center_box(cx: float, cy: float, width: float, height: float) -> Bbox:
    return Bbox.from_bounds(cx - width / 2.0, cy - height / 2.0, width, height)


def _pad_box(box: Bbox, pad: float) -> Bbox:
    return Bbox.from_extents(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad)


def _overlap_area(left: Bbox, right: Bbox) -> float:
    dx = min(left.x1, right.x1) - max(left.x0, right.x0)
    dy = min(left.y1, right.y1) - max(left.y0, right.y0)
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return float(dx * dy)


def _box_inside(box: Bbox, host: Bbox, pad: float) -> bool:
    return box.x0 >= host.x0 + pad and box.y0 >= host.y0 + pad and box.x1 <= host.x1 - pad and box.y1 <= host.y1 - pad


def _isolation_order(points: np.ndarray) -> np.ndarray:
    if len(points) <= 1:
        return np.arange(len(points))
    delta = points[:, None, :] - points[None, :, :]
    dist = np.hypot(delta[:, :, 0], delta[:, :, 1])
    np.fill_diagonal(dist, np.inf)
    return np.argsort(-dist.min(axis=1))


def _choose_offset(
    px: float,
    py: float,
    width: float,
    height: float,
    host: Bbox,
    occupied: Sequence[Bbox],
    *,
    allow_origin: bool,
    radii: Sequence[float],
) -> tuple[float, float]:
    candidates: list[tuple[float, float]] = [(0.0, 0.0)] if allow_origin else []
    for radius in radii:
        for step in range(12):
            angle = 2.0 * np.pi * step / 12.0
            candidates.append((radius * np.cos(angle), radius * np.sin(angle)))
    best_xy = candidates[0]
    best_cost: float | None = None
    for dx, dy in candidates:
        box = _center_box(px + dx, py + dy, width, height)
        inside = _box_inside(box, host, 2.0)
        cost = 0.0 if inside else 1_000_000.0
        for other in occupied:
            cost += _overlap_area(box, other)
        cost += 0.02 * float(np.hypot(dx, dy))
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best_xy = (dx, dy)
        if inside and cost <= 0.02 * float(np.hypot(dx, dy)) + 1e-6:
            return dx, dy
    return best_xy


def _place_labels(
    ax: Any,
    items: Sequence[tuple[float, float, str, str]],
    occupied: list[Bbox],
    style: MapStyle,
    mode: LabelMode,
    fontsize: float,
    radius_px: Sequence[float] | None = None,
) -> list[tuple[Any, float, float]]:
    """Place labels. District mode returns (text, origin x, origin y) for a later nudge."""
    if not items:
        return []
    if mode == "district":
        allow_origin = True
        radii = tuple(radius_px) if radius_px is not None else (18, 38, 58, 82, 108, 134)
    elif mode == "callout":
        allow_origin = False
        radii = tuple(radius_px) if radius_px is not None else (20, 36, 54, 74, 96)
    else:
        unexpected: Never = mode
        raise AssertionError(unexpected)
    figure = ax.figure
    renderer = figure.canvas.get_renderer()
    host = ax.get_window_extent(renderer)
    dpi = float(figure.dpi)
    points = np.asarray([(item[0], item[1]) for item in items], dtype=float)
    bbox_style = {
        "boxstyle": "round,pad=0.18",
        "facecolor": style["label_face"],
        "edgecolor": style["label_edge"],
        "linewidth": 0.4,
        "alpha": 0.9,
    }
    placed: list[tuple[Any, float, float]] = []
    for index in _isolation_order(points):
        x_pos, y_pos, text, color = items[int(index)]
        px, py = ax.transData.transform((x_pos, y_pos))
        width, height = _label_px(text, fontsize, dpi)
        width *= 1.22
        height *= 1.18
        dx, dy = _choose_offset(
            float(px),
            float(py),
            width,
            height,
            host,
            occupied,
            allow_origin=allow_origin,
            radii=radii,
        )
        occupied.append(_pad_box(_center_box(float(px) + dx, float(py) + dy, width, height), 6.0))
        data_x, data_y = ax.transData.inverted().transform((float(px) + dx, float(py) + dy))
        if mode == "callout":
            ax.annotate(
                text,
                xy=(x_pos, y_pos),
                xytext=(dx * 72.0 / dpi, dy * 72.0 / dpi),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=fontsize,
                color=color,
                bbox=bbox_style,
                arrowprops={"arrowstyle": "-", "color": style["muted"], "lw": 0.55, "shrinkA": 2, "shrinkB": 2},
                zorder=7,
                annotation_clip=False,
            )
            continue
        artist = ax.text(
            data_x,
            data_y,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            bbox=bbox_style,
            zorder=6,
            clip_on=False,
        )
        placed.append((artist, float(x_pos), float(y_pos)))
    return placed


def _separate_district_labels(ax: Any, placed: Sequence[tuple[Any, float, float]], style: MapStyle) -> None:
    """Nudge district labels apart using their drawn boxes, then add short leaders."""
    if not placed:
        return
    texts = [artist for artist, _x, _y in placed]
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    inverse = ax.transData.inverted()
    host = ax.get_window_extent(renderer)
    origins = np.array([ax.transData.transform((x, y)) for _artist, x, y in placed], dtype=float)
    anchors = np.array([ax.transData.transform(text.get_position()) for text in texts], dtype=float)
    extents = [text.get_window_extent(renderer) for text in texts]
    boxes = np.array([[ext.x0, ext.y0, ext.x1, ext.y1] for ext in extents], dtype=float)
    gap = 6.0
    max_radius = 128.0
    for _step in range(56):
        shifts = np.zeros_like(anchors)
        for i in range(len(texts)):
            for j in range(i):
                overlap_x = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0]) + gap
                overlap_y = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1]) + gap
                if overlap_x <= 0.0 or overlap_y <= 0.0:
                    continue
                center_i = np.array([(boxes[i, 0] + boxes[i, 2]) * 0.5, (boxes[i, 1] + boxes[i, 3]) * 0.5])
                center_j = np.array([(boxes[j, 0] + boxes[j, 2]) * 0.5, (boxes[j, 1] + boxes[j, 3]) * 0.5])
                direction = center_i - center_j
                if float(np.hypot(direction[0], direction[1])) < 1.0:
                    direction = np.array([1.0, 0.4])
                if overlap_x < overlap_y:
                    push = 0.6 * overlap_x * float(np.sign(direction[0] if direction[0] != 0 else 1.0))
                    shifts[i, 0] += push
                    shifts[j, 0] -= push
                else:
                    push = 0.6 * overlap_y * float(np.sign(direction[1] if direction[1] != 0 else 1.0))
                    shifts[i, 1] += push
                    shifts[j, 1] -= push
            if boxes[i, 0] + shifts[i, 0] < host.x0 + 2.0:
                shifts[i, 0] += (host.x0 + 2.0) - (boxes[i, 0] + shifts[i, 0])
            if boxes[i, 2] + shifts[i, 0] > host.x1 - 2.0:
                shifts[i, 0] -= (boxes[i, 2] + shifts[i, 0]) - (host.x1 - 2.0)
            if boxes[i, 1] + shifts[i, 1] < host.y0 + 2.0:
                shifts[i, 1] += (host.y0 + 2.0) - (boxes[i, 1] + shifts[i, 1])
            if boxes[i, 3] + shifts[i, 1] > host.y1 - 2.0:
                shifts[i, 1] -= (boxes[i, 3] + shifts[i, 1]) - (host.y1 - 2.0)
            proposed = anchors[i] + shifts[i]
            delta = proposed - origins[i]
            radius = float(np.hypot(delta[0], delta[1]))
            if radius > max_radius:
                shifts[i] += delta * (max_radius / radius - 1.0)
        if float(np.max(np.abs(shifts))) < 0.4:
            break
        anchors += shifts
        boxes[:, [0, 2]] += shifts[:, 0:1]
        boxes[:, [1, 3]] += shifts[:, 1:2]
    leftover: list[tuple[str, str]] = []
    for i in range(len(texts)):
        data_x, data_y = inverse.transform((float(anchors[i, 0]), float(anchors[i, 1])))
        texts[i].set_position((float(data_x), float(data_y)))
        for j in range(i):
            overlap_x = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            overlap_y = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if overlap_x > 1.0 and overlap_y > 1.0:
                leftover.append((texts[i].get_text(), texts[j].get_text()))
    if leftover:
        print(f"  district labels still touch: {leftover}", flush=True)
    for text, x_pos, y_pos in placed:
        moved_x, moved_y = text.get_position()
        start = ax.transData.transform((x_pos, y_pos))
        end = ax.transData.transform((moved_x, moved_y))
        if float(np.hypot(end[0] - start[0], end[1] - start[1])) < 14.0:
            continue
        ax.plot(
            [x_pos, moved_x],
            [y_pos, moved_y],
            color=style["muted"],
            lw=0.45,
            alpha=0.75,
            zorder=5,
            solid_capstyle="round",
        )


def _district_items(frame: pd.DataFrame, style: MapStyle) -> list[tuple[float, float, str, str]]:
    centroids = (
        frame.groupby("district", sort=False)
        .agg(x=("zx", "median"), y=("zy", "median"))
        .dropna()
        .reset_index()
    )
    return [
        (float(row.x), float(row.y), str(row.district), style["text"])
        for row in centroids.itertuples(index=False)
    ]


def _star_obstacles(ax: Any, stars: pd.DataFrame, sizes: np.ndarray) -> list[Bbox]:
    if stars.empty:
        return []
    pixels = ax.transData.transform(stars.loc[:, ["x", "y"]].to_numpy(dtype=float))
    half = 0.62 * np.sqrt(np.asarray(sizes, dtype=float)) * float(ax.figure.dpi) / 72.0
    boxes: list[Bbox] = []
    for (px, py), radius in zip(np.atleast_2d(pixels), half):
        boxes.append(Bbox.from_bounds(float(px) - radius, float(py) - radius, 2.0 * radius, 2.0 * radius))
    return boxes


def _other_axes_obstacles(fig: Figure, host: Any) -> list[Bbox]:
    renderer = fig.canvas.get_renderer()
    boxes: list[Bbox] = []
    for axes in fig.axes:
        if axes is host:
            continue
        boxes.append(_pad_box(axes.get_window_extent(renderer), 4.0))
    return boxes


def _short_hall(name: str) -> str:
    text = str(name)
    for suffix in _HALL_SUFFIXES:
        if text.endswith(suffix):
            return text[: -len(suffix)]
    return text


def _cap_items(stars: pd.DataFrame, xlim: tuple[float, float], ylim: tuple[float, float]) -> list[tuple[float, float, str, str]]:
    inside = stars.loc[
        stars["x"].between(xlim[0], xlim[1])
        & stars["y"].between(ylim[0], ylim[1])
        & stars["is_at_6_4_cap"].eq(1)
    ]
    items: list[tuple[float, float, str, str]] = []
    for row in inside.itertuples(index=False):
        color = "#9a3412" if float(row.site_load_pct) > _cap_pct() + CAP_TOLERANCE_PCT else "#1e3a5f"
        label = f"{_short_hall(str(row.site_name))}\n{float(row.site_load_pct):.1f}%"
        items.append((float(row.x), float(row.y), label, color))
    return items


def _finish_png(fig: Figure, path: Path, facecolor: str) -> None:
    _assert_safe_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=300, facecolor=facecolor, pil_kwargs={"compress_level": 9})
    finally:
        plt.close(fig)
    if path.stat().st_size < SIZE_LIMIT_BYTES:
        return
    image = Image.open(path)
    image.save(path, format="PNG", optimize=True, compress_level=9)
    if path.stat().st_size < SIZE_LIMIT_BYTES:
        return
    image.convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT).save(
        path, format="PNG", optimize=True
    )


def _map_subtitle(model: str, crossings: int) -> str:
    if model in {"M3", "M3-Quota"}:
        text = (
            f"p = {config.P_HEADLINE} · Need_A · τ = {float(config.TAU_HEADLINE):g} · "
            f"D_max = {HEADLINE_D_MAX_KM:.3f} km"
        )
        if model == "M3-Quota":
            text += " · at least one hall in every district"
    elif model == "M1-Geo":
        text = f"p = {config.P_HEADLINE} · Need_A · water barrier enforced"
    elif model == "M0":
        text = f"p = {config.P_HEADLINE} · Need_A · greedy, compatible halls preferred"
    else:
        text = f"p = {config.P_HEADLINE} · Need_A"
    if model == "M0" and crossings:
        text += " · orange lines are cross-water fallbacks"
    return text


def _draw_large_map(
    frame: pd.DataFrame,
    stars: pd.DataFrame,
    polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]],
    path: Path,
    *,
    title: str,
    theme: ThemeName,
    need_max: float,
) -> None:
    style = _style_for(theme)
    cmap = _need_cmap(theme)
    norm = Normalize(vmin=0.0, vmax=need_max)
    xlim, ylim = _data_limits(polygons, frame, stars)
    figure = plt.figure(figsize=(16, 11), facecolor=style["sea"])
    figure.subplots_adjust(left=0.07, right=0.90, bottom=0.10, top=0.84)
    axes = figure.add_subplot(111)
    _draw_land(axes, polygons, style)
    violation = frame["cross_water_violation"].to_numpy(dtype=int) == 1
    _add_lines(axes, frame, ~violation, style["spider"], style["spider_alpha"], style["spider_lw"], 2)
    _add_lines(axes, frame, violation, style["cross"], 0.8, 0.85, 2.4)
    zone_sizes = _zone_sizes(frame["need_a_pct"].to_numpy(dtype=float), 14.0, 46.0)
    star_sizes = _star_sizes(stars["site_load_pct"].to_numpy(dtype=float), 80.0, 640.0)
    _scatter_zones(axes, frame, zone_sizes, cmap, norm, style)
    _scatter_stars(axes, stars, star_sizes, style, mark_cap=False)
    _style_axis(axes, style, xlim, ylim)
    _add_colorbar(figure, axes, cmap, norm, style)
    figure.text(0.50, 0.975, title, ha="center", va="top", fontsize=16, fontweight="bold", color=style["text"])
    figure.text(
        0.50,
        0.942,
        _map_subtitle(str(frame["model"].iloc[0]), int(violation.sum())),
        ha="center",
        va="top",
        fontsize=10,
        color=style["muted"],
    )
    figure.text(
        0.50,
        0.902,
        _banner(frame),
        ha="center",
        va="top",
        fontsize=10,
        color=style["text"],
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": style["banner_face"],
            "edgecolor": style["banner_edge"],
            "linewidth": 0.7,
        },
    )
    _legend(figure, style, bool(violation.any()), (0.46, 0.012))
    figure.text(
        0.012,
        0.018,
        "DCCA 2021 polygons · HK1980 Grid (EPSG:2326)",
        ha="left",
        va="bottom",
        fontsize=8,
        color=style["muted"],
    )
    figure.canvas.draw()
    occupied = _other_axes_obstacles(figure, axes)
    occupied.extend(_star_obstacles(axes, stars, star_sizes))
    placed = _place_labels(axes, _district_items(frame, style), occupied, style, "district", 8.0)
    _separate_district_labels(axes, placed, style)
    _finish_png(figure, path, style["sea"])


def _draw_zoom_map(
    left_name: str,
    left: pd.DataFrame,
    left_stars: pd.DataFrame,
    right_name: str,
    right: pd.DataFrame,
    right_stars: pd.DataFrame,
    polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]],
    path: Path,
    need_max: float,
) -> None:
    style = _style_for("light")
    cmap = _need_cmap("light")
    norm = Normalize(vmin=0.0, vmax=need_max)
    figure = plt.figure(figsize=(18, 9), facecolor=style["sea"])
    figure.subplots_adjust(left=0.05, right=0.90, bottom=0.12, top=0.80, wspace=0.16)
    axes = [figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2)]
    panels = ((left_name, left, left_stars), (right_name, right, right_stars))
    star_size_rows: list[np.ndarray] = []
    for ax, (name, frame, stars) in zip(axes, panels):
        _draw_land(ax, polygons, style)
        violation = frame["cross_water_violation"].to_numpy(dtype=int) == 1
        _add_lines(ax, frame, ~violation, style["spider"], style["spider_alpha"], 0.55, 2)
        _add_lines(ax, frame, violation, style["cross"], 0.85, 0.9, 2.4)
        zone_sizes = _zone_sizes(frame["need_a_pct"].to_numpy(dtype=float), 28.0, 80.0)
        star_sizes = _star_sizes(stars["site_load_pct"].to_numpy(dtype=float), 120.0, 820.0)
        star_size_rows.append(star_sizes)
        _scatter_zones(ax, frame, zone_sizes, cmap, norm, style)
        _scatter_stars(ax, stars, star_sizes, style, mark_cap=True)
        _style_axis(ax, style, URBAN_XLIM, URBAN_YLIM)
        title = ax.set_title(f"{name}\n{_banner(frame)}", fontsize=11, color=style["text"], pad=8, linespacing=1.35)
        title.set_bbox(
            {
                "boxstyle": "round,pad=0.28",
                "facecolor": style["banner_face"],
                "edgecolor": style["banner_edge"],
                "linewidth": 0.6,
            }
        )
    axes[1].set_ylabel("")
    _add_colorbar(figure, axes, cmap, norm, style)
    figure.text(
        0.46,
        0.975,
        "Urban core — M1-Geo and M3 headline",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=style["text"],
    )
    figure.text(
        0.46,
        0.938,
        "Easting 825,000–846,500 m · Northing 811,500–831,000 m · labels mark halls at the 6.4% cap",
        ha="center",
        va="top",
        fontsize=9,
        color=style["muted"],
    )
    _legend(figure, style, False, (0.46, 0.015))
    figure.canvas.draw()
    for ax, (_name, _frame, stars), star_sizes in zip(axes, panels, star_size_rows):
        occupied = _other_axes_obstacles(figure, ax)
        occupied.extend(_star_obstacles(ax, stars, star_sizes))
        _place_labels(ax, _cap_items(stars, URBAN_XLIM, URBAN_YLIM), occupied, style, "callout", 7.5)
    _finish_png(figure, path, style["sea"])


def _hex_colors(values: np.ndarray, cmap: Any, norm: Normalize) -> list[str]:
    rgba = cmap(norm(np.asarray(values, dtype=float)))
    return [to_hex(row, keep_alpha=False) for row in rgba]


def _aligned_zones(frame: pd.DataFrame, zone_ids: pd.Series) -> pd.DataFrame:
    labels = zone_ids.astype(str).tolist()
    indexed = frame.set_index(frame["zone_id"].astype(str), drop=False)
    aligned = indexed.loc[labels]
    if aligned["zone_id"].astype(str).tolist() != labels:
        raise RuntimeError("Zone ids could not be aligned across models")
    return aligned.reset_index(drop=True)


def _assignment_blobs(frame: pd.DataFrame) -> list[dict[str, object]]:
    distance = frame["distance_km"].to_numpy(dtype=float)
    within_2 = np.isfinite(distance) & (distance <= 2.0)
    site_id = frame["assigned_site_id"].astype(str).to_numpy()
    site_name = frame["assigned_site_name"].astype(str).to_numpy()
    site_district = frame["assigned_site_district"].astype(str).to_numpy()
    lon = frame["site_lon"].to_numpy(dtype=float)
    lat = frame["site_lat"].to_numpy(dtype=float)
    cross = frame["cross_water_violation"].to_numpy(dtype=int)
    within_15 = frame["within_1_5km"].to_numpy(dtype=int)
    pin = frame["is_structural_pin"].to_numpy(dtype=int)
    blobs: list[dict[str, object]] = []
    for i in range(len(frame)):
        blobs.append(
            {
                "site_id": str(site_id[i]),
                "site_name": str(site_name[i]),
                "site_district": str(site_district[i]),
                "lon": round(float(lon[i]), 6),
                "lat": round(float(lat[i]), 6),
                "km": round(float(distance[i]), 6),
                "cross_water": int(cross[i]),
                "within_1_5km": int(within_15[i]),
                "within_2_0km": int(bool(within_2[i])),
                "structural_pin": bool(int(pin[i])),
            }
        )
    return blobs


def _hall_blobs(stars: pd.DataFrame) -> list[dict[str, object]]:
    load = stars["site_load_pct"].to_numpy(dtype=float)
    zones = stars["assigned_zones_count"].to_numpy(dtype=int)
    cap = stars["is_at_6_4_cap"].to_numpy(dtype=int)
    lon = stars["site_lon"].to_numpy(dtype=float)
    lat = stars["site_lat"].to_numpy(dtype=float)
    site_id = stars["site_id"].astype(str).to_numpy()
    site_name = stars["site_name"].astype(str).to_numpy()
    district = stars["district"].astype(str).to_numpy()
    region = stars["macro_region"].astype(str).to_numpy()
    blobs: list[dict[str, object]] = []
    for i in range(len(stars)):
        blobs.append(
            {
                "id": str(site_id[i]),
                "name": str(site_name[i]),
                "district": str(district[i]),
                "region": str(region[i]),
                "lon": round(float(lon[i]), 6),
                "lat": round(float(lat[i]), 6),
                "load_pct": round(float(load[i]), 4),
                "zones_count": int(zones[i]),
                "at_cap": bool(int(cap[i])),
            }
        )
    return blobs


def _html_payload(
    frames: dict[str, pd.DataFrame],
    stars: dict[str, pd.DataFrame],
    need_max: float,
) -> dict[str, Any]:
    if {key for key, _label in HTML_MODELS} != set(MODEL_ORDER):
        raise RuntimeError("HTML model keys and MODEL_ORDER diverged")
    missing = [key for key, _label in HTML_MODELS if key not in frames or key not in stars]
    if missing:
        raise RuntimeError(f"HTML payload is missing solved models: {missing}")
    m3 = frames["M3"]
    zone_ids = m3["zone_id"].astype(str)
    colors = _hex_colors(
        m3["need_a_pct"].to_numpy(dtype=float),
        plt.get_cmap("YlOrRd"),
        Normalize(vmin=0.0, vmax=need_max),
    )
    assignments = {
        key: _assignment_blobs(_aligned_zones(frames[key], zone_ids))
        for key, _label in HTML_MODELS
    }
    need = m3["need_a_pct"].to_numpy(dtype=float)
    population = m3["population"].to_numpy(dtype=int)
    lih = m3["low_income_households"].to_numpy(dtype=int)
    eld = m3["elderly_population"].to_numpy(dtype=int)
    lph = m3["lone_parent_households"].to_numpy(dtype=int)
    pin = m3["is_structural_pin"].to_numpy(dtype=int)
    lon = m3["zone_lon"].to_numpy(dtype=float)
    lat = m3["zone_lat"].to_numpy(dtype=float)
    names = m3["zone_name"].astype(str).to_numpy()
    districts = m3["district"].astype(str).to_numpy()
    regions = m3["macro_region"].astype(str).to_numpy()
    ids = zone_ids.to_numpy()
    zones: list[dict[str, Any]] = []
    for i in range(len(m3)):
        zone: dict[str, Any] = {
            "id": str(ids[i]),
            "name": str(names[i]),
            "district": str(districts[i]),
            "region": str(regions[i]),
            "lon": round(float(lon[i]), 6),
            "lat": round(float(lat[i]), 6),
            "need": round(float(need[i]), 6),
            "pop": int(population[i]),
            "lih": int(lih[i]),
            "eld": int(eld[i]),
            "lph": int(lph[i]),
            "pin": bool(int(pin[i])),
            "color": colors[i],
        }
        for key, _label in HTML_MODELS:
            zone[key] = assignments[key][i]
        zones.append(zone)
    halls = {key: _hall_blobs(stars[key]) for key, _label in HTML_MODELS}
    for key, rows in halls.items():
        if len(rows) != config.P_HEADLINE:
            raise RuntimeError(f"{key} roster has {len(rows)} halls, expected {config.P_HEADLINE}")
    if len(zones) != config.N_ZONES:
        raise RuntimeError(f"HTML payload has {len(zones)} zones, expected {config.N_ZONES}")
    return {
        "needMax": need_max,
        "goldLoadPct": round(_cap_pct() - CAP_TOLERANCE_PCT, 4),
        "effectiveFloorKm": float(config.EFFECTIVE_L_FLOOR_KM),
        "models": [{"key": key, "name": label} for key, label in HTML_MODELS],
        "zones": zones,
        "halls": halls,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Hong Kong pop-up pantries — headline portfolio</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin=""/>
<style>
  html, body, #map { height: 100%; margin: 0; background: #0d1117; }
  .panel {
    position: absolute; z-index: 900; top: 12px; left: 12px; box-sizing: border-box;
    max-height: calc(100vh - 32px); overflow-y: auto; width: 370px;
    background: rgba(13, 17, 23, 0.9); color: #e6edf3; color-scheme: dark;
    padding: 12px 14px 16px; border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
    backdrop-filter: blur(12px);
  }
  .panel h1 { font-size: 16px; line-height: 1.25; margin: 0; font-weight: 650; letter-spacing: -0.01em; }
  .panel h2 { font-size: 13px; margin: 10px 0 4px; font-weight: 650; }
  .panel p { margin: 8px 0; color: #c9d1d9; }
  .kicker { font-size: 11px; letter-spacing: 0.04em; text-transform: uppercase; color: #93c5fd; margin-bottom: 2px; }
  .bar { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
  .note { font-size: 12px; color: #9fb0c3; margin: 6px 0; }
  button, select {
    font: inherit; color: inherit; background: #1c2430;
    border: 1px solid #334155; border-radius: 8px;
  }
  button { cursor: pointer; padding: 6px 8px; }
  button.on { background: #164e63; border-color: #22d3ee; color: #ecfeff; }
  #panel-toggle { flex: 0 0 auto; padding: 4px 8px; }
  .row { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0; }
  .row button { flex: 1 1 100%; text-align: left; }
  #mode-switch button { flex: 1 1 0; text-align: center; }
  select { width: 100%; padding: 6px 8px; margin: 2px 0 6px; }
  label.field { display: block; font-size: 11px; color: #9fb0c3; margin-top: 4px; }
  .toggle { display: flex; gap: 8px; align-items: flex-start; margin: 8px 0; }
  .kpi-row { display: flex; justify-content: space-between; gap: 10px; padding: 3px 0; border-top: 1px solid rgba(255,255,255,0.07); font-variant-numeric: tabular-nums; }
  .kpi-row span { color: #9fb0c3; }
  .kpi-row b { font-weight: 620; color: #f8fafc; text-align: right; }
  table.score { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  table.score th, table.score td { padding: 3px 2px; border-top: 1px solid rgba(255,255,255,0.07); text-align: right; vertical-align: top; }
  table.score th:first-child, table.score td:first-child { text-align: left; color: #9fb0c3; font-weight: 500; width: 42%; }
  table.score th { color: #f8fafc; font-weight: 620; }
  .swatch { display: inline-block; width: 8px; height: 8px; border-radius: 99px; margin-right: 4px; }
  .hall-star { background: none; border: 0; }
  .hall-star .glyph { display: block; text-align: center; line-height: 1; text-shadow: 0 0 4px #000, 0 1px 2px #000; }
  .hall-star .sid {
    display: block; margin: 1px auto 0; width: max-content;
    font: 700 10px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace;
    color: #082f49; background: #fff; border-radius: 3px; padding: 0 3px;
  }
  [hidden] { display: none !important; }
  .leaflet-control-layers { font: 13px/1.35 system-ui, sans-serif; }
</style>
</head>
<body>
<div id="map"></div>
<aside class="panel" id="panel">
  <div class="bar">
    <div>
      <div class="kicker">Headline portfolio</div>
      <h1>Hong Kong pop-up pantries</h1>
    </div>
    <button type="button" id="panel-toggle" aria-expanded="true" aria-controls="panel-body">Hide</button>
  </div>
  <div id="panel-body">
    <p>p = 25 · Need_A · τ = 1.6 · D_max = 7.798 km on M3. Straight lines are Euclidean HK1980 assignments drawn in WGS84, not roads. Hong Kong Island and the Islands stay on their own shores except in M0 and M1-Raw.</p>
    <div class="row" id="mode-switch">
      <button type="button" data-mode="single" class="on">Single-Model Inspector</button>
      <button type="button" data-mode="diff">Head-to-head</button>
    </div>
    <section id="single-controls">
      <label class="field" for="model-select">Model</label>
      <select id="model-select"></select>
      <div id="kpi-single"></div>
    </section>
    <section id="diff-controls" hidden>
      <h2>Head-to-head (Model A vs Model B)</h2>
      <div class="row">
        <button type="button" data-preset-a="M3" data-preset-b="M3-Quota">[M3 Headline vs M3-Quota (+13m)]</button>
        <button type="button" data-preset-a="M3" data-preset-b="M1-Geo">[M3 Headline vs M1-Geo (+50m)]</button>
        <button type="button" data-preset-a="M3" data-preset-b="M0">[M3 Headline vs M0 Greedy]</button>
      </div>
      <label class="field" for="model-a">Model A</label>
      <select id="model-a"></select>
      <label class="field" for="model-b">Model B</label>
      <select id="model-b"></select>
      <label class="toggle" for="reassign-only"><input id="reassign-only" type="checkbox" checked> Highlight Reassigned Zones Only</label>
      <p class="note"><span class="swatch" style="background:#10b981"></span>Emerald: Model A is shorter (negative delta km). <span class="swatch" style="background:#fb7185"></span>Coral: Model A is longer (positive delta km). Cyan solid lines are A; amber dashed lines are B.</p>
      <div id="kpi-diff"></div>
    </section>
    <h2>Q&amp;A bookmarks</h2>
    <div class="row">
      <button type="button" id="bm-full">[Full HK]</button>
      <button type="button" id="bm-swap">[Tsuen Wan / Shek Lei Swap (S058 vs S097)]</button>
      <button type="button" id="bm-kowloon">[Kowloon Capped Hubs (S033 Lai Kok 6.39%)]</button>
      <button type="button" id="bm-t09">[T09 Lamma -> S047 Pin (24.73 km)]</button>
    </div>
    <p class="note">Gold star: at_cap when load is at least 6.35% of Need_A (the 6.4% cap less 0.05 points). A hall under that line stays light. In head-to-head, shared halls are white stars without id labels.</p>
    <p class="note">Avg km is the Need_A-weighted mean. Effective L is the longest assigned kilometre among zones that are not structural pins. &lt;=1.5 km % and &lt;=2.0 km % are need-weighted coverage percents.</p>
  </div>
</aside>
<script id="pack" type="application/json">__PAYLOAD__</script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("pack").textContent);
  const map = L.map("map", { zoomControl: false, preferCanvas: true });
  L.control.zoom({ position: "bottomright" }).addTo(map);
  map.createPane("zonePane");
  map.getPane("zonePane").style.zIndex = "410";
  map.createPane("linePane");
  map.getPane("linePane").style.zIndex = "450";
  const zoneCanvas = L.canvas({ pane: "zonePane", padding: 0.5 });
  const lineCanvas = L.canvas({ pane: "linePane", padding: 0.5 });
  const dark = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Tiles &copy; Esri", maxZoom: 16
  });
  const light = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Tiles &copy; Esri", maxZoom: 16
  });
  const imagery = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    attribution: "Tiles &copy; Esri", maxZoom: 19
  });
  dark.addTo(map);
  const layers = {
    zones: L.layerGroup().addTo(map),
    lines: L.layerGroup().addTo(map),
    halls: L.layerGroup().addTo(map)
  };
  const needMax = Math.max(Number(DATA.needMax) || 0, 1e-6);
  const metricCache = {};
  let mode = "single";

  function esc(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }
  function yn(flag) {
    return flag ? "yes" : "no";
  }
  function modelName(key) {
    for (let i = 0; i < DATA.models.length; i++) {
      if (DATA.models[i].key === key) return DATA.models[i].name;
    }
    return key;
  }
  function formatDelta(km) {
    if (!Number.isFinite(km)) return "n/a";
    const metres = Math.round(km * 1000);
    if (metres === 0) return "0.000 km / 0 m";
    const sign = metres < 0 ? "-" : "+";
    return sign + (Math.abs(metres) / 1000).toFixed(3) + " km / " + sign + String(Math.abs(metres)) + " m";
  }
  function modelMetrics(key) {
    if (metricCache[key]) return metricCache[key];
    let weight = 0;
    let weightedKm = 0;
    let within15 = 0;
    let within20 = 0;
    let crossings = 0;
    let effective = null;
    DATA.zones.forEach(function (zone) {
      const item = zone[key];
      const need = Number(zone.need);
      const km = Number(item.km);
      weight += need;
      weightedKm += need * km;
      if (item.within_1_5km) within15 += need;
      if (item.within_2_0km) within20 += need;
      if (item.cross_water) crossings += 1;
      if (!item.structural_pin && Number.isFinite(km)) {
        effective = effective === null ? km : Math.max(effective, km);
      }
    });
    let peak = 0;
    const districts = Object.create(null);
    DATA.halls[key].forEach(function (hall) {
      peak = Math.max(peak, Number(hall.load_pct));
      districts[hall.district] = true;
    });
    const row = {
      avg: weight > 0 ? weightedKm / weight : NaN,
      effectiveL: effective === null ? Number(DATA.effectiveFloorKm) : effective,
      cov15: weight > 0 ? (within15 / weight) * 100 : NaN,
      cov20: weight > 0 ? (within20 / weight) * 100 : NaN,
      peak: peak,
      districts: Object.keys(districts).length,
      cross: crossings
    };
    metricCache[key] = row;
    return row;
  }
  function metricPairs(row) {
    const geo = modelMetrics("M1-Geo").avg;
    return [
      ["Avg km", row.avg.toFixed(3) + " km"],
      ["Effective L", row.effectiveL.toFixed(3) + " km"],
      ["<=1.5 km % need-weighted", row.cov15.toFixed(1) + "%"],
      ["<=2.0 km % need-weighted", row.cov20.toFixed(1) + "%"],
      ["Peak Load %", row.peak.toFixed(2) + "%"],
      ["PoF vs M1-Geo", formatDelta(row.avg - geo)],
      ["Districts w/ Open Hall", String(row.districts)],
      ["Cross-Water Count", String(row.cross)]
    ];
  }
  function kpiRow(label, value) {
    return '<div class="kpi-row"><span>' + esc(label) + "</span><b>" + esc(value) + "</b></div>";
  }
  function singleCard(key) {
    return "<h2>" + esc(modelName(key)) + "</h2>" + metricPairs(modelMetrics(key)).map(function (pair) {
      return kpiRow(pair[0], pair[1]);
    }).join("");
  }
  function diffCard(a, b) {
    const left = modelMetrics(a);
    const right = modelMetrics(b);
    const leftPairs = metricPairs(left);
    const rightPairs = metricPairs(right);
    const openB = Object.create(null);
    let shared = 0;
    let moved = 0;
    DATA.halls[b].forEach(function (hall) { openB[hall.id] = true; });
    DATA.halls[a].forEach(function (hall) { if (openB[hall.id]) shared += 1; });
    DATA.zones.forEach(function (zone) {
      if (zone[a].site_id !== zone[b].site_id) moved += 1;
    });
    const head = "<tr><th>Metric</th><th>" + esc(modelName(a)) + "</th><th>" + esc(modelName(b)) + "</th></tr>";
    const body = leftPairs.map(function (pair, index) {
      return "<tr><td>" + esc(pair[0]) + "</td><td>" + esc(pair[1]) + "</td><td>" + esc(rightPairs[index][1]) + "</td></tr>";
    }).join("");
    return "<h2>" + esc(modelName(a)) + " vs " + esc(modelName(b)) + '</h2><table class="score">' + head + body + "</table>" +
      kpiRow("Delta Avg km", formatDelta(left.avg - right.avg)) +
      kpiRow("Shared halls", shared + " / " + DATA.halls[a].length) +
      kpiRow("Reassigned zones", String(moved));
  }
  function singleZonePopup(zone, key) {
    const item = zone[key];
    return [
      "<strong>" + esc(zone.name) + "</strong>",
      esc(zone.id) + " · " + esc(zone.district) + " · " + esc(zone.region),
      "Need_A " + Number(zone.need).toFixed(3) + "% · population " + Number(zone.pop).toLocaleString(),
      "Low-income households " + Number(zone.lih).toLocaleString(),
      "Elderly population " + Number(zone.eld).toLocaleString(),
      "Lone-parent households " + Number(zone.lph).toLocaleString(),
      "Structural pin " + yn(item.structural_pin),
      "Hall " + esc(item.site_name) + " (" + esc(item.site_id) + ") · " + esc(item.site_district),
      Number(item.km).toFixed(2) + " km",
      "Cross-water " + yn(item.cross_water),
      "Within 1.5 km " + yn(item.within_1_5km),
      "Within 2.0 km " + yn(item.within_2_0km)
    ].join("<br>");
  }
  function diffZonePopup(zone, a, b) {
    const left = zone[a];
    const right = zone[b];
    return [
      "<strong>" + esc(zone.name) + "</strong>",
      esc(zone.id) + " · " + esc(zone.district) + " · " + esc(zone.region),
      "Need_A " + Number(zone.need).toFixed(3) + "% · population " + Number(zone.pop).toLocaleString(),
      "Low-income households " + Number(zone.lih).toLocaleString(),
      "Elderly " + Number(zone.eld).toLocaleString() + " · lone-parent households " + Number(zone.lph).toLocaleString(),
      "Delta km (A − B) " + formatDelta(Number(left.km) - Number(right.km)),
      esc(modelName(a)) + ": " + esc(left.site_name) + " (" + esc(left.site_id) + "), " + Number(left.km).toFixed(2) + " km",
      esc(modelName(b)) + ": " + esc(right.site_name) + " (" + esc(right.site_id) + "), " + Number(right.km).toFixed(2) + " km"
    ].join("<br>");
  }
  function hallPopup(hall) {
    return "<strong>" + esc(hall.name) + "</strong><br>" +
      esc(hall.id) + " · " + esc(hall.district) + " · " + esc(hall.region) + "<br>" +
      "Load " + Number(hall.load_pct).toFixed(2) + "% · " + hall.zones_count + " zones<br>" +
      "At cap " + yn(hall.at_cap);
  }
  function sideLine(label, hall) {
    if (!hall) return esc(label) + ": not open";
    return esc(label) + ": " + esc(hall.name) + " (" + esc(hall.id) + ")<br>" +
      esc(hall.district) + " · " + esc(hall.region) + "<br>" +
      "Load " + Number(hall.load_pct).toFixed(2) + "% · " + hall.zones_count + " zones · At cap " + yn(hall.at_cap);
  }
  function paintZone(marker, fill, opacity, radius) {
    marker.setStyle({
      radius: radius,
      color: opacity < 0.4 ? "#64748b" : "#ffffff",
      weight: opacity < 0.4 ? 0.25 : 0.45,
      fillColor: fill,
      fillOpacity: opacity
    });
  }
  function needRadius(zone) {
    return 3.2 + 5.8 * (Number(zone.need) / needMax);
  }
  function addLine(zone, item, color, dash, weight) {
    const style = {
      renderer: lineCanvas,
      pane: "linePane",
      color: color,
      weight: weight,
      opacity: 0.75,
      interactive: false
    };
    if (dash) style.dashArray = dash;
    L.polyline([[zone.lat, zone.lon], [item.lat, item.lon]], style).addTo(layers.lines);
  }
  function addStar(hall, color, labeled, maxLoad, html) {
    const size = 14 + 10 * (Number(hall.load_pct) / maxLoad);
    const label = labeled ? '<span class="sid">' + esc(hall.id) + "</span>" : "";
    const width = Math.ceil(size + 32);
    const icon = L.divIcon({
      className: "hall-star",
      html: '<span class="glyph" style="font-size:' + size.toFixed(0) + "px;color:" + color + '">★</span>' + label,
      iconSize: [width, Math.ceil(size + (labeled ? 18 : 4))],
      iconAnchor: [width / 2, size / 2]
    });
    L.marker([hall.lat, hall.lon], { icon: icon, zIndexOffset: labeled ? 700 : 200 })
      .bindPopup(html)
      .addTo(layers.halls);
  }
  function peakOf(halls) {
    let maxLoad = 1;
    halls.forEach(function (hall) { maxLoad = Math.max(maxLoad, Number(hall.load_pct)); });
    return maxLoad;
  }
  function deltaFill(zone, a, b) {
    const delta = Number(zone[a].km) - Number(zone[b].km);
    if (delta < -1e-6) return "#10b981";
    if (delta > 1e-6) return "#fb7185";
    return "#e2e8f0";
  }
  function renderSingle() {
    const key = document.getElementById("model-select").value || "M3";
    const halls = DATA.halls[key];
    const maxLoad = peakOf(halls);
    DATA.zones.forEach(function (zone, index) {
      const item = zone[key];
      paintZone(zoneMarkers[index], zone.color, 0.9, needRadius(zone));
      zoneMarkers[index].setPopupContent(singleZonePopup(zone, key));
      if (item.cross_water) addLine(zone, item, "#fb923c", "4 4", 1.6);
      else addLine(zone, item, "#67e8f9", null, 1.15);
    });
    halls.forEach(function (hall) {
      addStar(hall, hall.at_cap ? "#ffd56a" : "#f8fafc", false, maxLoad, hallPopup(hall));
    });
    document.getElementById("kpi-single").innerHTML = singleCard(key);
  }
  function renderDiff() {
    const a = document.getElementById("model-a").value || "M3";
    const b = document.getElementById("model-b").value || "M3-Quota";
    const onlyChanged = document.getElementById("reassign-only").checked;
    const mapA = Object.create(null);
    const mapB = Object.create(null);
    DATA.halls[a].forEach(function (hall) { mapA[hall.id] = hall; });
    DATA.halls[b].forEach(function (hall) { mapB[hall.id] = hall; });
    const ids = Object.keys(mapA);
    Object.keys(mapB).forEach(function (id) { if (!mapA[id]) ids.push(id); });
    let maxLoad = 1;
    ids.forEach(function (id) {
      maxLoad = Math.max(maxLoad, mapA[id] ? Number(mapA[id].load_pct) : 0, mapB[id] ? Number(mapB[id].load_pct) : 0);
    });
    DATA.zones.forEach(function (zone, index) {
      const changed = zone[a].site_id !== zone[b].site_id;
      if (!onlyChanged || changed) {
        const weight = onlyChanged ? 2.15 : 1.15;
        addLine(zone, zone[a], "#22d3ee", null, weight);
        addLine(zone, zone[b], "#f59e0b", "5 5", weight);
      }
      if (onlyChanged && !changed) paintZone(zoneMarkers[index], "#64748b", 0.16, 3);
      else if (onlyChanged) paintZone(zoneMarkers[index], deltaFill(zone, a, b), 0.95, needRadius(zone));
      else paintZone(zoneMarkers[index], zone.color, 0.9, needRadius(zone));
      zoneMarkers[index].setPopupContent(diffZonePopup(zone, a, b));
    });
    ids.forEach(function (id) {
      const inA = !!mapA[id];
      const inB = !!mapB[id];
      const hall = inA ? mapA[id] : mapB[id];
      let color = "#f8fafc";
      let labeled = false;
      if (inA && !inB) { color = "#22d3ee"; labeled = true; }
      else if (!inA && inB) { color = "#f59e0b"; labeled = true; }
      addStar(hall, color, labeled, maxLoad, sideLine(modelName(a), mapA[id]) + "<br>" + sideLine(modelName(b), mapB[id]));
    });
    document.getElementById("kpi-diff").innerHTML = diffCard(a, b);
  }
  function render() {
    map.closePopup();
    layers.lines.clearLayers();
    layers.halls.clearLayers();
    if (mode === "diff") renderDiff();
    else renderSingle();
  }
  function setMode(next) {
    mode = next === "diff" ? "diff" : "single";
    document.getElementById("single-controls").hidden = mode !== "single";
    document.getElementById("diff-controls").hidden = mode !== "diff";
    document.querySelectorAll("#mode-switch button").forEach(function (button) {
      button.classList.toggle("on", button.getAttribute("data-mode") === mode);
    });
    render();
  }
  function fillSelect(id, value) {
    const select = document.getElementById(id);
    select.innerHTML = DATA.models.map(function (model) {
      return '<option value="' + esc(model.key) + '">' + esc(model.name) + "</option>";
    }).join("");
    select.value = value;
  }
  function findHall(id) {
    const keys = Object.keys(DATA.halls);
    for (let i = 0; i < keys.length; i++) {
      const rows = DATA.halls[keys[i]];
      for (let j = 0; j < rows.length; j++) {
        if (rows[j].id === id) return rows[j];
      }
    }
    return null;
  }
  function findZone(id) {
    for (let i = 0; i < DATA.zones.length; i++) {
      if (DATA.zones[i].id === id) return DATA.zones[i];
    }
    return null;
  }
  function flyToPoints(points, maxZoom) {
    if (!points.length) return;
    const options = {
      paddingTopLeft: [410, 36],
      paddingBottomRight: [48, 48],
      duration: 0.85
    };
    if (maxZoom) options.maxZoom = maxZoom;
    map.flyToBounds(points, options);
  }
  function bookmarkFull() {
    flyToPoints(DATA.zones.map(function (zone) { return [zone.lat, zone.lon]; }));
  }
  function namedSwapHalls() {
    const left = DATA.halls.M3;
    const right = DATA.halls["M3-Quota"];
    const only = [];
    left.forEach(function (hall) {
      if (!right.some(function (other) { return other.id === hall.id; })) only.push(hall);
    });
    right.forEach(function (hall) {
      if (!left.some(function (other) { return other.id === hall.id; })) only.push(hall);
    });
    return only.filter(function (hall) {
      const text = (hall.name + " " + hall.district).toLowerCase();
      return text.indexOf("shek lei") !== -1 || text.indexOf("tsuen wan") !== -1;
    });
  }
  function bookmarkSwap() {
    const points = [];
    const shekLei = findHall("S058");
    const other = findHall("S097");
    if (shekLei) points.push([shekLei.lat, shekLei.lon]);
    if (other) points.push([other.lat, other.lon]);
    if (!shekLei || !other) {
      namedSwapHalls().forEach(function (hall) { points.push([hall.lat, hall.lon]); });
    }
    DATA.zones.forEach(function (zone) {
      const ids = [zone.M3.site_id, zone["M3-Quota"].site_id];
      if (ids.indexOf("S058") !== -1 || ids.indexOf("S097") !== -1) points.push([zone.lat, zone.lon]);
    });
    flyToPoints(points, 14);
  }
  function bookmarkKowloon() {
    const halls = DATA.halls.M3.filter(function (hall) {
      return hall.region === "Kowloon" && (hall.id === "S033" || hall.at_cap || Number(hall.load_pct) >= 5.5);
    });
    const points = halls.map(function (hall) { return [hall.lat, hall.lon]; });
    if (!points.length) {
      const laiKok = findHall("S033");
      if (laiKok) points.push([laiKok.lat, laiKok.lon]);
    }
    flyToPoints(points, 14);
  }
  function refreshT09Label() {
    const zone = findZone("T09");
    const button = document.getElementById("bm-t09");
    const base = "[T09 Lamma -> S047 Pin (24.73 km)]";
    if (!zone || !zone.M3) {
      button.textContent = base;
      return;
    }
    const km = Number(zone.M3.km);
    button.textContent = Math.abs(km - 24.73) > 0.01 ? base + " · " + km.toFixed(2) + " km" : base;
  }
  function bookmarkT09() {
    const points = [];
    const zone = findZone("T09");
    const hall = findHall("S047");
    if (zone) points.push([zone.lat, zone.lon]);
    if (hall) points.push([hall.lat, hall.lon]);
    flyToPoints(points, 12);
  }

  const zoneMarkers = DATA.zones.map(function (zone) {
    return L.circleMarker([zone.lat, zone.lon], {
      renderer: zoneCanvas,
      pane: "zonePane",
      radius: 4,
      color: "#ffffff",
      weight: 0.45,
      fillColor: zone.color,
      fillOpacity: 0.9
    }).bindPopup("").addTo(layers.zones);
  });
  fillSelect("model-select", "M3");
  fillSelect("model-a", "M3");
  fillSelect("model-b", "M3-Quota");
  refreshT09Label();
  document.querySelectorAll("#mode-switch button").forEach(function (button) {
    button.addEventListener("click", function () { setMode(button.getAttribute("data-mode")); });
  });
  document.getElementById("model-select").addEventListener("change", render);
  document.getElementById("model-a").addEventListener("change", render);
  document.getElementById("model-b").addEventListener("change", render);
  document.getElementById("reassign-only").addEventListener("change", render);
  document.querySelectorAll("[data-preset-a]").forEach(function (button) {
    button.addEventListener("click", function () {
      document.getElementById("model-a").value = button.getAttribute("data-preset-a");
      document.getElementById("model-b").value = button.getAttribute("data-preset-b");
      if (mode !== "diff") setMode("diff");
      else render();
    });
  });
  document.getElementById("panel-toggle").addEventListener("click", function () {
    const body = document.getElementById("panel-body");
    const open = this.getAttribute("aria-expanded") === "true";
    this.setAttribute("aria-expanded", open ? "false" : "true");
    this.textContent = open ? "Show" : "Hide";
    body.hidden = open;
  });
  document.getElementById("bm-full").addEventListener("click", bookmarkFull);
  document.getElementById("bm-swap").addEventListener("click", bookmarkSwap);
  document.getElementById("bm-kowloon").addEventListener("click", bookmarkKowloon);
  document.getElementById("bm-t09").addEventListener("click", bookmarkT09);
  L.control.layers(
    {
      "Dark GIS Canvas (Esri)": dark,
      "Light Gray Map (Esri)": light,
      "Satellite Imagery (Esri)": imagery
    },
    {},
    { collapsed: true, position: "topright" }
  ).addTo(map);
  L.control.scale({ imperial: false, metric: true, position: "bottomleft" }).addTo(map);
  map.setView([22.35, 114.15], 11);
  map.invalidateSize();
  render();
  bookmarkFull();
})();
</script>
</body>
</html>
"""
def _write_html(path: Path, payload: dict[str, Any]) -> None:
    _assert_safe_output(path)
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HTML_TEMPLATE.replace("__PAYLOAD__", data), encoding="utf-8")


def _assert_small(paths: Sequence[Path]) -> None:
    for path in paths:
        size = path.stat().st_size
        if size >= SIZE_LIMIT_BYTES:
            raise RuntimeError(f"{path.name} is {_fmt_size(size)}, which is not under 5 MB")


def _build_pack(prepared: PreparedData) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame, dict[str, SolveResult]]:
    results = _solve_headline(prepared)
    floors = zone_structural_min(prepared)
    to_wgs = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)
    frames = {
        name: _solution_frame(prepared, results[name], name, floors, to_wgs)
        for name in MODEL_ORDER
    }
    stars = {name: _star_frame(prepared, results[name], frames[name], to_wgs) for name in MODEL_ORDER}
    spider = _spider_frame(frames["M3"])
    _verify_frames(prepared, results, frames, spider, stars["M3"])
    _print_report(frames)
    return frames, stars, spider, results


def _write_outputs(
    prepared: PreparedData,
    frames: dict[str, pd.DataFrame],
    stars: dict[str, pd.DataFrame],
    spider: pd.DataFrame,
) -> list[Path]:
    zone_xy = prepared.zones.loc[:, ["x_coord", "y_coord"]].to_numpy(dtype=float)
    polygons, _mode = _load_land(_find_polygon_geojson(), zone_xy)
    median_x = float(np.nanmedian(zone_xy[:, 0]))
    median_y = float(np.nanmedian(zone_xy[:, 1]))
    land_xy = np.concatenate([exterior[:, :2] for exterior, _holes in polygons], axis=0)
    if not (
        float(land_xy[:, 0].min()) - 5_000 <= median_x <= float(land_xy[:, 0].max()) + 5_000
        and float(land_xy[:, 1].min()) - 5_000 <= median_y <= float(land_xy[:, 1].max()) + 5_000
    ):
        raise RuntimeError("Simplified land polygons do not cover the demand-zone HK1980 coordinates.")
    need_max = float(frames["M3"]["need_a_pct"].max())
    if not np.isfinite(need_max) or need_max <= 0:
        need_max = 1.0

    paths: list[Path] = []
    large_specs = (
        ("M0", "map_large_M0_greedy_light.png", "Pop-up pantry assignment — M0 greedy", "light"),
        ("M1-Geo", "map_large_M1_geo_light.png", "Pop-up pantry assignment — M1-Geo", "light"),
        ("M3", "map_large_M3_headline_light.png", "Pop-up pantry assignment — M3 headline", "light"),
    )
    for model, filename, title, theme_name in large_specs:
        dest = MAP_DIR / filename
        print(f"Drawing {filename}...", flush=True)
        theme: ThemeName = "light" if theme_name == "light" else "dark"
        _draw_large_map(frames[model], stars[model], polygons, dest, title=title, theme=theme, need_max=need_max)
        paths.append(dest)
    dark_path = MAP_DIR / "map_large_M3_headline_dark_hero.png"
    print(f"Drawing {dark_path.name}...", flush=True)
    _draw_large_map(
        frames["M3"],
        stars["M3"],
        polygons,
        dark_path,
        title="M3 headline — open pantry network",
        theme="dark",
        need_max=need_max,
    )
    paths.append(dark_path)
    zoom_path = MAP_DIR / "map_zoom_urban_core_M1_vs_M3.png"
    print(f"Drawing {zoom_path.name}...", flush=True)
    _draw_zoom_map(
        "M1-Geo",
        frames["M1-Geo"],
        stars["M1-Geo"],
        "M3 headline",
        frames["M3"],
        stars["M3"],
        polygons,
        zoom_path,
        need_max,
    )
    paths.append(zoom_path)

    m3_csv = TABLEAU_DIR / "tableau_m3_headline_3layer.csv"
    all_csv = TABLEAU_DIR / "tableau_all_models_3layer.csv"
    spider_csv = TABLEAU_DIR / "tableau_m3_spider_paths_long.csv"
    open_csv = TABLEAU_DIR / "tableau_m3_open_pantries_25.csv"
    html_path = TABLEAU_DIR / "hk_m3_interactive_map.html"
    _write_table(_rounded(frames["M3"], TABLEAU_COLUMNS), m3_csv)
    stacked = pd.concat([_rounded(frames[name], TABLEAU_COLUMNS) for name in MODEL_ORDER], ignore_index=True)
    _write_table(stacked, all_csv)
    _write_table(_rounded(spider, SPIDER_COLUMNS), spider_csv)
    _write_table(_rounded(stars["M3"], OPEN_COLUMNS), open_csv)
    _write_html(html_path, _html_payload(frames, stars, need_max))
    paths.extend([m3_csv, all_csv, spider_csv, open_csv, html_path])
    _assert_small(paths)
    return paths


def load_coastline(zone_xy: np.ndarray) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Read the DCCA polygons in place and return simplified HK1980 rings.

    The source GeoJSON stays outside this repository. The rings are the same
    ones used by the headline coastline maps.
    """
    xy = np.asarray(zone_xy, dtype=float)
    polygons, _mode = _load_land(_find_polygon_geojson(), xy)
    median_x = float(np.nanmedian(xy[:, 0]))
    median_y = float(np.nanmedian(xy[:, 1]))
    land_xy = np.concatenate([exterior[:, :2] for exterior, _holes in polygons], axis=0)
    covers = (
        float(land_xy[:, 0].min()) - 5_000 <= median_x <= float(land_xy[:, 0].max()) + 5_000
        and float(land_xy[:, 1].min()) - 5_000 <= median_y <= float(land_xy[:, 1].max()) + 5_000
    )
    if not covers:
        raise RuntimeError("Simplified land polygons do not cover the demand-zone HK1980 coordinates.")
    return polygons


def assignment_frame(prepared: PreparedData, result: SolveResult, model: str) -> pd.DataFrame:
    """Zone assignment table in HK1980 metres, with Need_A percent and WGS84."""
    floors = zone_structural_min(prepared)
    to_wgs = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)
    return _solution_frame(prepared, result, model, floors, to_wgs)


def open_hall_frame(prepared: PreparedData, result: SolveResult, frame: pd.DataFrame) -> pd.DataFrame:
    """One row per open hall, with HK1980 coordinates and load percent."""
    to_wgs = Transformer.from_crs("EPSG:2326", "EPSG:4326", always_xy=True)
    return _star_frame(prepared, result, frame, to_wgs)


def draw_coastline_map(
    frame: pd.DataFrame,
    stars: pd.DataFrame,
    polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]],
    path: Path,
    *,
    title: str,
    theme: ThemeName,
    need_max: float,
) -> None:
    """One full-territory coastline map in the headline light or dark style."""
    _draw_large_map(frame, stars, polygons, path, title=title, theme=theme, need_max=need_max)


def _recolored(style: MapStyle, face: str, edge: str) -> MapStyle:
    copied = dict(style)
    copied["star_face"] = face
    copied["star_edge"] = edge
    return cast(MapStyle, copied)


def _membership_sizes(part: pd.DataFrame, base: float, gain: float, floor: float) -> np.ndarray:
    if part.empty:
        return np.array([], dtype=float)
    sizes = _star_sizes(part["site_load_pct"].to_numpy(dtype=float), base, gain)
    return np.maximum(sizes, floor)


def draw_site_swap_map(
    left_name: str,
    left_frame: pd.DataFrame,
    left_stars: pd.DataFrame,
    right_name: str,
    right_frame: pd.DataFrame,
    right_stars: pd.DataFrame,
    polygons: Sequence[tuple[np.ndarray, list[np.ndarray]]],
    path: Path,
    *,
    only_left: Sequence[str],
    only_right: Sequence[str],
    annotation: str,
    need_max: float,
) -> None:
    """Side-by-side coastline maps that separate shared halls from a site swap.

    Filled stars are open on that panel. Hollow stars are the halls the other
    panel opens instead. Land, sea, need colour, and spiders match the light
    headline maps.
    """
    style = _style_for("light")
    cmap = _need_cmap("light")
    norm = Normalize(vmin=0.0, vmax=need_max)
    left_ids = set(left_stars["site_id"].astype(str))
    right_ids = set(right_stars["site_id"].astype(str))
    only_left_ids = {str(site_id) for site_id in only_left}
    only_right_ids = {str(site_id) for site_id in only_right}
    if only_left_ids != left_ids - right_ids or only_right_ids != right_ids - left_ids:
        raise RuntimeError("Swap ids do not match the open-hall sets on the two maps.")
    shared_ids = left_ids & right_ids
    shared_face = style["star_face"]
    left_only_face = "#1d4ed8"
    right_only_face = "#c2410c"
    xlim, ylim = _data_limits(polygons, left_frame, pd.concat([left_stars, right_stars], ignore_index=True))
    figure = plt.figure(figsize=(18, 9), facecolor=style["sea"])
    figure.subplots_adjust(left=0.045, right=0.90, bottom=0.13, top=0.76, wspace=0.14)
    axes = [figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2)]
    panels = (
        (left_name, left_frame, left_stars, only_left_ids, left_only_face, right_stars, only_right_ids, right_only_face),
        (right_name, right_frame, right_stars, only_right_ids, right_only_face, left_stars, only_left_ids, left_only_face),
    )
    label_jobs: list[tuple[Any, pd.DataFrame, np.ndarray, list[tuple[float, float, str, str]]]] = []
    for ax, panel in zip(axes, panels):
        name, frame, own, own_ids, own_face, other, other_ids, other_face = panel
        _draw_land(ax, polygons, style)
        violation = frame["cross_water_violation"].to_numpy(dtype=int) == 1
        _add_lines(ax, frame, ~violation, style["spider"], style["spider_alpha"], style["spider_lw"], 2)
        _add_lines(ax, frame, violation, style["cross"], 0.8, 0.85, 2.4)
        zone_sizes = _zone_sizes(frame["need_a_pct"].to_numpy(dtype=float), 11.0, 36.0)
        _scatter_zones(ax, frame, zone_sizes, cmap, norm, style)
        own_key = own["site_id"].astype(str)
        other_key = other["site_id"].astype(str)
        shared = own.loc[own_key.isin(shared_ids)]
        unique = own.loc[own_key.isin(own_ids)]
        hollow = other.loc[other_key.isin(other_ids)]
        shared_sizes = _membership_sizes(shared, 70.0, 520.0, 70.0)
        unique_sizes = _membership_sizes(unique, 160.0, 640.0, 260.0)
        hollow_sizes = np.full(len(hollow), 240.0)
        _scatter_stars(ax, shared, shared_sizes, _recolored(style, shared_face, "#ffffff"), mark_cap=False)
        _scatter_stars(ax, unique, unique_sizes, _recolored(style, own_face, "#ffffff"), mark_cap=False)
        if not hollow.empty:
            ax.scatter(
                hollow["x"],
                hollow["y"],
                s=hollow_sizes * 1.55,
                marker="*",
                c="#ffffff",
                linewidths=0,
                zorder=5.2,
            )
            ax.scatter(
                hollow["x"],
                hollow["y"],
                s=hollow_sizes,
                marker="*",
                facecolors="none",
                edgecolors=other_face,
                linewidths=1.15,
                zorder=5.4,
            )
        _style_axis(ax, style, xlim, ylim)
        title = ax.set_title(
            f"{name}\n{_banner(frame)}",
            fontsize=11,
            color=style["text"],
            pad=8,
            linespacing=1.35,
        )
        title.set_bbox(
            {
                "boxstyle": "round,pad=0.28",
                "facecolor": style["banner_face"],
                "edgecolor": style["banner_edge"],
                "linewidth": 0.6,
            }
        )
        pieces = [part.loc[:, ["x", "y"]] for part in (shared, unique, hollow) if not part.empty]
        size_parts = [arr for arr in (shared_sizes, unique_sizes, hollow_sizes) if len(arr)]
        stacked = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=["x", "y"])
        stacked_sizes = np.concatenate(size_parts) if size_parts else np.array([], dtype=float)
        labels: list[tuple[float, float, str, str]] = []
        if not unique.empty:
            labels.extend(
                (float(row.x), float(row.y), str(row.site_id), own_face)
                for row in unique.itertuples(index=False)
            )
        if not hollow.empty:
            labels.extend(
                (float(row.x), float(row.y), str(row.site_id), other_face)
                for row in hollow.itertuples(index=False)
            )
        label_jobs.append((ax, stacked, stacked_sizes, labels))
    axes[1].set_ylabel("")
    _add_colorbar(figure, axes, cmap, norm, style)
    figure.text(
        0.46,
        0.975,
        f"{left_name} and {right_name}",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color=style["text"],
    )
    figure.text(
        0.46,
        0.928,
        annotation,
        ha="center",
        va="top",
        fontsize=9,
        color=style["text"],
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": style["banner_face"],
            "edgecolor": style["banner_edge"],
            "linewidth": 0.7,
        },
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f4a261",
            markeredgecolor="white",
            markersize=7,
            label="Demand zone (Need_A)",
        ),
        Line2D([0], [0], color=style["spider"], lw=1.3, label="Assignment"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=shared_face,
            markeredgecolor="white",
            markersize=13,
            label=f"Shared hall ({len(shared_ids)})",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=left_only_face,
            markeredgecolor="white",
            markersize=13,
            label=f"{left_name} only",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=right_only_face,
            markeredgecolor="white",
            markersize=13,
            label=f"{right_name} only",
        ),
    ]
    legend = figure.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.46, 0.012),
    )
    for text in legend.get_texts():
        text.set_color(style["text"])
    figure.text(
        0.012,
        0.018,
        "DCCA 2021 polygons · HK1980 Grid (EPSG:2326)",
        ha="left",
        va="bottom",
        fontsize=8,
        color=style["muted"],
    )
    figure.canvas.draw()
    for ax, stacked, stacked_sizes, labels in label_jobs:
        occupied = _other_axes_obstacles(figure, ax)
        occupied.extend(_star_obstacles(ax, stacked, np.maximum(stacked_sizes, 1.0) * 10.0))
        _place_labels(
            ax,
            labels,
            occupied,
            style,
            "callout",
            7.5,
            radius_px=(48, 78, 112, 150, 190),
        )
    _finish_png(figure, path, style["sea"])


def run_gis_pack() -> list[Path]:
    """Solve the headline case and write the GIS / Tableau pack.

    Does not run the experiment matrix and does not rewrite publication figures
    or solver tables. ``load_and_prepare`` is called with ``write_outputs=False``.
    """
    protected = _protected_paths()
    before = _fingerprint(protected)
    paths: list[Path] = []
    try:
        print("Loading demand, sites, and distances (no cleaned-table rewrite)...", flush=True)
        prepared = load_and_prepare(write_outputs=False)
        frames, stars, spider, _results = _build_pack(prepared)
        paths = _write_outputs(prepared, frames, stars, spider)
    finally:
        after = _fingerprint(protected)
        if after != before:
            changed = [key for key, digest in before.items() if after.get(key) != digest]
            raise RuntimeError("Protected publication files changed: " + ", ".join(changed))
    return paths


def main() -> int:
    paths = run_gis_pack()
    print("Wrote:", flush=True)
    for path in paths:
        print(f"  {path.relative_to(config.PROJECT_ROOT)} ({_fmt_size(path.stat().st_size)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
