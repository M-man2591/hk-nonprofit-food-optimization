"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Publication figures for Project F (matplotlib only, HK1980 metres).

GeoJSON is parsed with the stdlib JSON parser. Point geometries are a CRS
check against the CSV coordinates. Polygon and MultiPolygon rings are the
only overlay, drawn after the same CRS normalization. Need weights are census
proxies, not food-insecurity counts. Load shares are a policy concentration
bound, not building capacity.

Public functions
----------------
normalize_geojson_coords(path) -> dict
    Keys: mode ("hk1980" | "wgs84" | "scatter_only"), coordinates (HK1980
    metres when converted), geometry_types, log.
fig1_spatial_network_map(prepared, panels, out_path) -> str
    panels: sequence of {"title", "result"} and an optional "caption_suffix".
    Returns the CRS log. Each panel has a one-line subtitle under the map:
    average km, peak load, cross-water count, then the suffix when one is set.
fig2_pareto_tradeoff_curve(pareto_df, out_path) -> None
    Left panel: need-weighted average distance versus effective D_max for the
    tau=1.6 grid and the no-load-cap grid (curve_id A_load_cap and B_no_load_cap).
    M1-Geo, M2, and the knee are marked with leader-line labels.
    Right panel: average km and price of fairness across the tau sweep at the knee.
    OPTIMAL and FEASIBLE_AT_TIME_LIMIT use different markers.
    Price of fairness uses M1-Geo as the reference.
fig3_access_distribution_comparison(prepared, results_by_name, out_path) -> None
    results_by_name maps a model name to SolveResult.
fig4_district_winners_losers(district_delta_df, out_path, comparison_name="M3") -> None
    Columns: district_clean (or district) and delta_avg_dist_km
    (comparison model minus M1-Geo). Negative means a shorter trip under that model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.transforms import Bbox
from pyproj import Transformer

from . import config
from .data_prep import PreparedData
from .solver_adapter import SolveResult

Mode = Literal["hk1980", "wgs84", "scatter_only"]

_MODEL_COLORS: dict[str, str] = {
    "M0": "#4C78A8",
    "M1-Geo": "#F58518",
    "M1-Raw": "#54A24B",
    "M2": "#E45756",
    "M2-Load": "#B279A2",
    "M3": "#72B7B2",
    "M3-Quota": "#9D755D",
}
_COLOR_CYCLE: tuple[str, ...] = (
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#9D755D",
    "#FF9DA6",
)
_ACCESS_KM: float = 1.5
_SOLVED_STATUS: frozenset[str] = frozenset({"OPTIMAL", "FEASIBLE_AT_TIME_LIMIT"})


class NormalizedGeoJSON(TypedDict):
    """CRS classification of a GeoJSON file."""

    mode: Mode
    coordinates: list[dict[str, Any]]
    geometry_types: list[str]
    log: str


def _is_vertex(obj: Any) -> bool:
    if not isinstance(obj, (list, tuple)) or len(obj) < 2:
        return False
    x, y = obj[0], obj[1]
    return (
        isinstance(x, (int, float))
        and isinstance(y, (int, float))
        and not isinstance(x, bool)
        and not isinstance(y, bool)
    )


def _first_vertex(coords: Any) -> Optional[tuple[float, float]]:
    if _is_vertex(coords):
        return (float(coords[0]), float(coords[1]))
    if isinstance(coords, list):
        for item in coords:
            found = _first_vertex(item)
            if found is not None:
                return found
    return None


def _classify_vertex(vertex: tuple[float, float]) -> Mode:
    """HK1980 if either component has absolute value above 1000; else degrees or scatter."""
    ax = abs(float(vertex[0]))
    ay = abs(float(vertex[1]))
    if ax > 1000.0 or ay > 1000.0:
        return "hk1980"
    if ax <= 180.0 and ay <= 90.0:
        return "wgs84"
    return "scatter_only"


def _map_coords(coords: Any, fn: Any) -> Any:
    if _is_vertex(coords):
        x, y = fn(float(coords[0]), float(coords[1]))
        return [float(x), float(y)]
    if isinstance(coords, list):
        return [_map_coords(item, fn) for item in coords]
    return coords


def _walk_geometries(geom: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(geom, dict):
        return
    gtype = geom.get("type")
    if gtype == "GeometryCollection":
        for child in geom.get("geometries") or []:
            yield from _walk_geometries(child)
        return
    yield geom


def _feature_list(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    kind = payload.get("type")
    if kind == "FeatureCollection":
        features = payload.get("features") or []
        return [f for f in features if isinstance(f, dict)]
    if kind == "Feature":
        return [payload]
    if "coordinates" in payload or kind == "GeometryCollection":
        return [{"type": "Feature", "properties": {}, "geometry": payload}]
    return []


def _feature_id(properties: Any) -> Optional[str]:
    if not isinstance(properties, dict):
        return None
    for key in ("zone_id", "site_id", "id"):
        value = properties.get(key)
        if value is not None and str(value).strip() != "":
            return str(value)
    return None


def _empty_norm(log: str) -> NormalizedGeoJSON:
    return {
        "mode": "scatter_only",
        "coordinates": [],
        "geometry_types": [],
        "log": log,
    }


def normalize_geojson_coords(path: str | Path) -> NormalizedGeoJSON:
    """Classify GeoJSON coordinates and convert degree vertices to HK1980 metres.

    The first vertex sets the file mode. Absolute value above 1000 is HK1980
    Grid metres and is plotted as-is. Degree-scale longitude/latitude
    (EPSG:4326) is transformed to EPSG:2326 with ``always_xy=True``. Anything
    else is ``scatter_only`` and leaves coordinates empty so the caller uses
    the CSV. Point features are returned for a CRS check; they are not a coastline.
    """
    geo_path = Path(path)
    if not geo_path.is_file():
        return _empty_norm(
            f"scatter_only: GeoJSON not found at {geo_path}; use CSV x_coord/y_coord."
        )
    try:
        payload = json.loads(geo_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return _empty_norm(
            f"scatter_only: failed to parse GeoJSON ({exc}); use CSV x_coord/y_coord."
        )

    features = _feature_list(payload)
    first: Optional[tuple[float, float]] = None
    geometry_types: list[str] = []
    for feature in features:
        for geom in _walk_geometries(feature.get("geometry")):
            gtype = str(geom.get("type") or "None")
            if gtype not in geometry_types:
                geometry_types.append(gtype)
            if first is None:
                first = _first_vertex(geom.get("coordinates"))

    if first is None:
        types = ",".join(geometry_types) if geometry_types else "none"
        return _empty_norm(
            "scatter_only: GeoJSON has no vertex; use CSV x_coord/y_coord. "
            f"geometry_types={types}."
        )

    mode = _classify_vertex(first)
    type_label = ",".join(geometry_types) if geometry_types else "none"
    if mode == "scatter_only":
        return NormalizedGeoJSON(
            mode="scatter_only",
            coordinates=[],
            geometry_types=geometry_types,
            log=(
                "scatter_only: first vertex "
                f"({first[0]:.6g}, {first[1]:.6g}) matched neither HK1980 metres "
                "(absolute value > 1000) nor WGS84 degrees; use CSV x_coord/y_coord. "
                f"geometry_types={type_label}."
            ),
        )

    transform = None
    if mode == "wgs84":
        transform = Transformer.from_crs("EPSG:4326", "EPSG:2326", always_xy=True).transform

    def _xy(x: float, y: float) -> tuple[float, float]:
        if transform is None:
            return (float(x), float(y))
        tx, ty = transform(x, y)
        return (float(tx), float(ty))

    records: list[dict[str, Any]] = []
    for feature in features:
        fid = _feature_id(feature.get("properties"))
        for geom in _walk_geometries(feature.get("geometry")):
            gtype = str(geom.get("type") or "None")
            raw = geom.get("coordinates")
            converted = _map_coords(raw, _xy) if raw is not None else None
            records.append(
                {
                    "geometry_type": gtype,
                    "coordinates": converted,
                    "feature_id": fid,
                }
            )

    if mode == "hk1980":
        log = (
            "hk1980: first vertex absolute value > 1000 "
            f"({first[0]:.3f}, {first[1]:.3f}); coordinates kept in HK1980 metres. "
            f"features={len(records)}, geometry_types={type_label}. "
            "Point geometries are a CRS check, not a coastline."
        )
    else:
        sample = _first_vertex(records[0]["coordinates"]) if records else None
        sample_txt = (
            f" sample HK1980=({sample[0]:.3f}, {sample[1]:.3f})." if sample else ""
        )
        log = (
            "wgs84: first vertex "
            f"({first[0]:.6f}, {first[1]:.6f}) is degree-scale lon/lat; "
            "pyproj Transformer EPSG:4326 -> EPSG:2326 with always_xy=True. "
            f"features={len(records)}, geometry_types={type_label}.{sample_txt} "
            "Point geometries are a CRS check, not a coastline."
        )
    return NormalizedGeoJSON(
        mode=mode,
        coordinates=records,
        geometry_types=geometry_types,
        log=log,
    )


def _ring_array(ring: Any) -> Optional[np.ndarray]:
    if not isinstance(ring, list) or len(ring) < 3:
        return None
    pts = [(float(v[0]), float(v[1])) for v in ring if _is_vertex(v)]
    if len(pts) < 3:
        return None
    return np.asarray(pts, dtype=float)


def _iter_polygons(
    records: Sequence[Mapping[str, Any]],
) -> Iterable[tuple[np.ndarray, list[np.ndarray]]]:
    for record in records:
        gtype = record.get("geometry_type")
        coords = record.get("coordinates")
        if gtype == "Polygon" and isinstance(coords, list) and coords:
            exterior = _ring_array(coords[0])
            if exterior is None:
                continue
            holes = [arr for arr in (_ring_array(r) for r in coords[1:]) if arr is not None]
            yield exterior, holes
        elif gtype == "MultiPolygon" and isinstance(coords, list):
            for poly in coords:
                if not isinstance(poly, list) or not poly:
                    continue
                exterior = _ring_array(poly[0])
                if exterior is None:
                    continue
                holes = [arr for arr in (_ring_array(r) for r in poly[1:]) if arr is not None]
                yield exterior, holes


def _signed_area(ring: np.ndarray) -> float:
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _path_from_ring(ring: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(ring[:, :2], dtype=float)
    if len(xy) >= 2 and np.allclose(xy[0], xy[-1]):
        xy = xy[:-1]
    if len(xy) < 3:
        return np.zeros((0, 2)), np.zeros((0,), dtype=np.uint8)
    verts = np.vstack([xy, [[0.0, 0.0]]])
    codes = np.empty(len(verts), dtype=np.uint8)
    codes[0] = MplPath.MOVETO
    codes[1:-1] = MplPath.LINETO
    codes[-1] = MplPath.CLOSEPOLY
    return verts, codes


def _draw_polygons(ax: Axes, records: Sequence[Mapping[str, Any]]) -> int:
    """Fill polygon exteriors under the scatter. Return the exterior count."""
    polygons = list(_iter_polygons(records))
    if not polygons:
        return 0
    polygons.sort(key=lambda item: abs(_signed_area(item[0])), reverse=True)
    drawn = 0
    for exterior, holes in polygons:
        chunks_v: list[np.ndarray] = []
        chunks_c: list[np.ndarray] = []
        ev, ec = _path_from_ring(exterior)
        if len(ec) == 0:
            continue
        chunks_v.append(ev)
        chunks_c.append(ec)
        exterior_sign = _signed_area(exterior)
        for hole in holes:
            wound = hole[::-1] if exterior_sign * _signed_area(hole) > 0 else hole
            hv, hc = _path_from_ring(wound)
            if len(hc) == 0:
                continue
            chunks_v.append(hv)
            chunks_c.append(hc)
        path = MplPath(np.concatenate(chunks_v), np.concatenate(chunks_c))
        ax.add_patch(
            PathPatch(
                path,
                facecolor="#e4edf5",
                edgecolor="#6d8296",
                linewidth=0.35,
                alpha=0.95,
                zorder=1,
            )
        )
        drawn += 1
    return drawn


def _polygon_bounds(records: Sequence[Mapping[str, Any]]) -> Optional[np.ndarray]:
    parts: list[np.ndarray] = []
    for exterior, holes in _iter_polygons(records):
        parts.append(exterior[:, :2])
        parts.extend(hole[:, :2] for hole in holes)
    if not parts:
        return None
    return np.concatenate(parts, axis=0)


def _color_for(name: str, index: int) -> str:
    return _MODEL_COLORS.get(name, _COLOR_CYCLE[index % len(_COLOR_CYCLE)])


def _save(fig: Figure, out_path: str | Path) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return dest


def _zone_frame(prepared: PreparedData) -> pd.DataFrame:
    missing = [c for c in ("zone_id", "x_coord", "y_coord", "Need_A") if c not in prepared.zones.columns]
    if missing:
        raise KeyError(f"prepared.zones missing {missing}")
    columns = ["zone_id", "x_coord", "y_coord", "Need_A"]
    if "macro_region" in prepared.zones.columns:
        columns.append("macro_region")
    zones = prepared.zones.loc[:, columns].copy()
    zones["zone_id"] = zones["zone_id"].astype(str)
    zones["x_coord"] = zones["x_coord"].astype(float)
    zones["y_coord"] = zones["y_coord"].astype(float)
    zones["Need_A"] = zones["Need_A"].astype(float)
    return zones.drop_duplicates("zone_id")


def _site_frame(prepared: PreparedData) -> pd.DataFrame:
    missing = [c for c in ("site_id", "x_coord", "y_coord") if c not in prepared.sites.columns]
    if missing:
        raise KeyError(f"prepared.sites missing {missing}")
    sites = prepared.sites.loc[:, ["site_id", "x_coord", "y_coord"]].copy()
    sites["site_id"] = sites["site_id"].astype(str)
    sites["x_coord"] = sites["x_coord"].astype(float)
    sites["y_coord"] = sites["y_coord"].astype(float)
    return sites.drop_duplicates("site_id")


def _is_solved(result: Any) -> bool:
    if result is None or not getattr(result, "is_solved", False):
        return False
    return bool(getattr(result, "x_sol", None))


def _assignment_frame(prepared: PreparedData, result: SolveResult) -> pd.DataFrame:
    """Vectorized zone-site link with CSV coordinates, Need_A, and distance_km."""
    columns = [
        "zone_id",
        "site_id",
        "zx",
        "zy",
        "sx",
        "sy",
        "distance_km",
        "need",
    ]
    if not result.x_sol:
        return pd.DataFrame(columns=columns)
    assigned = pd.DataFrame(
        {
            "zone_id": [str(z) for z in result.x_sol.keys()],
            "site_id": [str(s) for s in result.x_sol.values()],
        }
    )
    zones = _zone_frame(prepared).set_index("zone_id")
    sites = _site_frame(prepared).set_index("site_id")
    assigned["zx"] = assigned["zone_id"].map(zones["x_coord"])
    assigned["zy"] = assigned["zone_id"].map(zones["y_coord"])
    assigned["need"] = assigned["zone_id"].map(zones["Need_A"])
    assigned["sx"] = assigned["site_id"].map(sites["x_coord"])
    assigned["sy"] = assigned["site_id"].map(sites["y_coord"])

    dist = prepared.dist_matrix
    row_idx = dist.index.astype(str).get_indexer(assigned["zone_id"])
    col_idx = dist.columns.astype(str).get_indexer(assigned["site_id"])
    mat = dist.to_numpy(dtype=float)
    valid = (row_idx >= 0) & (col_idx >= 0)
    distance = np.full(len(assigned), np.nan, dtype=float)
    if valid.any():
        distance[valid] = mat[row_idx[valid], col_idx[valid]]
    assigned["distance_km"] = distance
    return assigned


def _open_loads(prepared: PreparedData, result: SolveResult, assigned: pd.DataFrame) -> pd.DataFrame:
    sites = _site_frame(prepared).set_index("site_id")
    if assigned.empty:
        loads = pd.Series(dtype=float)
    else:
        loads = assigned.groupby("site_id", sort=False)["need"].sum()
    open_ids = [str(site_id) for site_id, flag in result.y_sol.items() if flag]
    if not open_ids:
        open_ids = [str(s) for s in loads.index]
    load_on_open = loads.reindex(open_ids, fill_value=0.0).astype(float)
    frame = sites.reindex(open_ids)
    frame["load"] = load_on_open.to_numpy()
    return frame.dropna(subset=["x_coord", "y_coord"])


def _crs_check_log(prepared: PreparedData, norm: NormalizedGeoJSON) -> str:
    points: list[tuple[str, float, float]] = []
    for record in norm["coordinates"]:
        if record.get("geometry_type") != "Point":
            continue
        fid = record.get("feature_id")
        xy = record.get("coordinates")
        if not fid or not _is_vertex(xy):
            continue
        points.append((str(fid), float(xy[0]), float(xy[1])))
    if not points:
        return " CRS check: no Point feature ids to compare with the CSV."
    geo = pd.DataFrame(points, columns=["zone_id", "gx", "gy"]).drop_duplicates("zone_id")
    zones = _zone_frame(prepared)
    matched = geo.merge(zones, on="zone_id", how="inner")
    if matched.empty:
        return " CRS check: Point ids did not match CSV zone_id; zone markers use CSV coordinates."
    de = (matched["gx"] - matched["x_coord"]).abs()
    dn = (matched["gy"] - matched["y_coord"]).abs()
    note = (
        f" CRS check vs CSV HK1980: n={len(matched)}, "
        f"median |ΔE|={float(de.median()) * 1000:.1f} mm, "
        f"median |ΔN|={float(dn.median()) * 1000:.1f} mm, "
        f"max |ΔE|={float(de.max()) * 1000:.1f} mm, "
        f"max |ΔN|={float(dn.max()) * 1000:.1f} mm."
    )
    if float(de.median()) > 100.0 or float(dn.median()) > 100.0:
        note += " Zone markers stay on CSV coordinates."
    return note


def _cross_water_count(prepared: PreparedData, result: SolveResult) -> int:
    """Assignments with a_ij = 0, plus pairs missing from the compatibility matrix."""
    if not result.x_sol:
        return 0
    zones = [str(zone) for zone in result.x_sol.keys()]
    sites = [str(result.x_sol[zone]) for zone in zones]
    matrix = prepared.a_matrix
    row_idx = matrix.index.astype(str).get_indexer(zones)
    col_idx = matrix.columns.astype(str).get_indexer(sites)
    known = (row_idx >= 0) & (col_idx >= 0)
    violations = int((~known).sum())
    if bool(known.any()):
        allowed = np.asarray(matrix.to_numpy()[row_idx[known], col_idx[known]], dtype=bool)
        violations += int((~allowed).sum())
    return violations


def _panel_caption(prepared: PreparedData, result: Any) -> str:
    """One line under a map panel. Does not draw on the map."""
    if not _is_solved(result):
        return "No feasible assignment"
    assigned = _assignment_frame(prepared, result)
    need = assigned["need"].to_numpy(dtype=float)
    distance = assigned["distance_km"].to_numpy(dtype=float)
    mask = np.isfinite(need) & np.isfinite(distance) & (need >= 0)
    mass = float(need[mask].sum()) if bool(mask.any()) else 0.0
    if mass > 0:
        average = float(np.dot(need[mask], distance[mask]) / mass)
        avg_txt = f"{average:.2f}"
    else:
        avg_txt = "—"
    territory = float(_zone_frame(prepared)["Need_A"].sum())
    if bool(mask.any()) and territory > 0:
        peak = 100.0 * float(assigned.loc[mask].groupby("site_id")["need"].sum().max()) / territory
        peak_txt = f"{peak:.1f}%"
    else:
        peak_txt = "—"
    crossings = _cross_water_count(prepared, result)
    return f"Avg {avg_txt} km | Peak load {peak_txt} | Cross-water {crossings}"


def _format_metre(value: float, _pos: int) -> str:
    return f"{value:.0f}"


def _style_map_axis(ax: Axes, title: str) -> None:
    """Axis chrome for one map panel. The caption is placed later, under these labels."""
    ax.set_title(title, pad=8, fontsize=11)
    ax.set_xlabel("Easting (m, HK1980)", fontsize=8, labelpad=2)
    ax.set_ylabel("Northing (m, HK1980)", fontsize=8)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45)
    ax.set_axisbelow(True)
    formatter = FuncFormatter(_format_metre)
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.tick_params(axis="x", labelrotation=0, labelsize=7, pad=2)
    ax.tick_params(axis="y", labelsize=7, pad=2)
    ax.set_aspect("equal", adjustable="box")


def _pad_bbox(box: Bbox, px: float) -> Bbox:
    return Bbox.from_extents(box.x0 - px, box.y0 - px, box.x1 + px, box.y1 + px)


def _bbox_inside(inner: Bbox, outer: Bbox, pad: float) -> bool:
    return (
        inner.x0 >= outer.x0 + pad
        and inner.y0 >= outer.y0 + pad
        and inner.x1 <= outer.x1 - pad
        and inner.y1 <= outer.y1 - pad
    )


def _overlaps_any(box: Bbox, occupied: Sequence[Bbox], gap: float) -> bool:
    padded = _pad_bbox(box, gap)
    return any(padded.overlaps(other) for other in occupied)


def _place_map_subtitles(fig: Figure, axes: Sequence[Axes], captions: Sequence[str]) -> list[Text]:
    """One caption under each map, below the easting label, not on the map."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    height = float(fig.bbox.height)
    width = float(fig.bbox.width)
    artists: list[Text] = []
    for ax, caption in zip(axes, captions):
        blocks = [ax.xaxis.label.get_window_extent(renderer)]
        for tick in ax.get_xticklabels():
            if tick.get_visible() and tick.get_text().strip():
                blocks.append(tick.get_window_extent(renderer))
        floor = min(float(block.y0) for block in blocks)
        ax_box = ax.get_window_extent(renderer)
        artists.append(
            fig.text(
                0.5 * (float(ax_box.x0) + float(ax_box.x1)) / width,
                (floor - 9.0) / height,
                caption,
                ha="center",
                va="top",
                fontsize=8,
                color="#222222",
                gid="panel-subtitle",
                clip_on=False,
            )
        )
    return artists


def _place_legend_below(
    fig: Figure,
    handles: Sequence[Line2D],
    above: Sequence[Text],
    anchor_x: float,
) -> Any:
    """Legend under the lowest caption, so it does not cover a subtitle or a map."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    floor = min(float(text.get_window_extent(renderer).y0) for text in above)
    return fig.legend(
        handles=handles,
        loc="upper center",
        ncol=min(3, len(handles)),
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(anchor_x, max((floor - 8.0) / float(fig.bbox.height), 0.02)),
        borderaxespad=0.0,
    )


def _annotate_macro_regions(ax_list: Sequence[Axes], zones: pd.DataFrame) -> None:
    """Place one quiet label per isolated landmass on every map panel."""
    if "macro_region" not in zones.columns:
        return
    groups = {
        "Hong Kong Island": zones["macro_region"].eq("HK_Island"),
        "Islands": zones["macro_region"].eq("Islands"),
        "Kowloon & NT": zones["macro_region"].isin(["Kowloon", "New_Territories_Mainland"]),
    }
    anchors: list[tuple[str, float, float]] = []
    for label, mask in groups.items():
        block = zones.loc[mask, ["x_coord", "y_coord"]].dropna()
        if block.empty:
            continue
        anchors.append(
            (label, float(block["x_coord"].median()), float(block["y_coord"].median()))
        )
    for ax in ax_list:
        for label, x_pos, y_pos in anchors:
            ax.text(
                x_pos,
                y_pos,
                label,
                fontsize=8,
                color="#334155",
                alpha=0.85,
                ha="center",
                va="center",
                style="italic",
                zorder=4,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.55,
                },
            )


def fig1_spatial_network_map(
    prepared: PreparedData,
    panels: Sequence[Mapping[str, Any]],
    out_path: str | Path,
) -> str:
    """1×N HK1980 map of zone need, assignment spiders, and open-site load.

    Zone markers always use CSV ``x_coord`` / ``y_coord``. When the demand
    GeoJSON classifies as ``wgs84`` or ``hk1980`` and contains polygons, those
    rings are drawn underneath. ``scatter_only`` keeps the CSV scatter and
    draws no overlay. Returns the CRS log.
    """
    if len(panels) == 0:
        raise ValueError("panels must contain at least one {title, result} mapping.")

    norm = normalize_geojson_coords(config.DEMAND_GEOJSON)
    zones = _zone_frame(prepared)
    sites = _site_frame(prepared)
    draw_polygons = norm["mode"] in {"wgs84", "hk1980"} and any(
        t in {"Polygon", "MultiPolygon"} for t in norm["geometry_types"]
    )
    n_rings = 0

    need = zones["Need_A"].to_numpy(dtype=float)
    need_max = float(np.nanmax(need)) if len(need) else 1.0
    if not np.isfinite(need_max) or need_max <= 0:
        sizes = np.full(len(zones), 14.0)
        need_max = 1.0
    else:
        sizes = 8.0 + 70.0 * (need / need_max)
    norm_color = Normalize(vmin=float(np.nanmin(need)) if len(need) else 0.0, vmax=need_max)
    cmap = plt.get_cmap("YlOrRd")

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.90, bottom=0.26, top=0.86, wspace=0.28)
    ax_list: list[Axes] = [axes] if n == 1 else list(axes)

    xs = [zones["x_coord"].to_numpy(dtype=float), sites["x_coord"].to_numpy(dtype=float)]
    ys = [zones["y_coord"].to_numpy(dtype=float), sites["y_coord"].to_numpy(dtype=float)]
    if draw_polygons:
        poly_xy = _polygon_bounds(norm["coordinates"])
        if poly_xy is not None and len(poly_xy):
            xs.append(poly_xy[:, 0])
            ys.append(poly_xy[:, 1])
    all_x = np.concatenate(xs)
    all_y = np.concatenate(ys)
    finite = np.isfinite(all_x) & np.isfinite(all_y)
    all_x, all_y = all_x[finite], all_y[finite]
    if len(all_x) == 0:
        plt.close(fig)
        raise ValueError("No finite HK1980 coordinates to plot.")
    pad_x = max(float(all_x.max() - all_x.min()) * 0.04, 500.0)
    pad_y = max(float(all_y.max() - all_y.min()) * 0.04, 500.0)
    xlim = (float(all_x.min()) - pad_x, float(all_x.max()) + pad_x)
    ylim = (float(all_y.min()) - pad_y, float(all_y.max()) + pad_y)
    captions: list[str] = []

    for ax, panel in zip(ax_list, panels):
        if "title" not in panel or "result" not in panel:
            plt.close(fig)
            raise KeyError("Each panel needs 'title' and 'result'.")
        title = str(panel["title"])
        result = panel["result"]
        if draw_polygons:
            n_rings = _draw_polygons(ax, norm["coordinates"])
        ax.scatter(
            zones["x_coord"],
            zones["y_coord"],
            s=sizes,
            c=need,
            cmap=cmap,
            norm=norm_color,
            linewidths=0,
            alpha=0.9,
            zorder=3,
        )
        if _is_solved(result):
            assigned = _assignment_frame(prepared, result)
            linked = assigned.dropna(subset=["zx", "zy", "sx", "sy"])
            if not linked.empty:
                segments = np.stack(
                    [
                        linked[["zx", "zy"]].to_numpy(dtype=float),
                        linked[["sx", "sy"]].to_numpy(dtype=float),
                    ],
                    axis=1,
                )
                ax.add_collection(
                    LineCollection(
                        segments,
                        colors="#8b97a6",
                        linewidths=0.35,
                        alpha=0.35,
                        zorder=2,
                    )
                )
            open_sites = _open_loads(prepared, result, assigned)
            if not open_sites.empty:
                load = open_sites["load"].to_numpy(dtype=float)
                load_max = float(np.nanmax(load)) if len(load) else 0.0
                if not np.isfinite(load_max) or load_max <= 0:
                    star_s = np.full(len(open_sites), 90.0)
                else:
                    star_s = 70.0 + 520.0 * (load / load_max)
                ax.scatter(
                    open_sites["x_coord"],
                    open_sites["y_coord"],
                    s=star_s,
                    marker="*",
                    c="#1c1c1c",
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=5,
                )
        caption = _panel_caption(prepared, result)
        suffix = str(panel.get("caption_suffix") or "").strip()
        if suffix:
            caption = f"{caption} | {suffix}"
        captions.append(caption)
        _style_map_axis(ax, title)
        if ax is not ax_list[0]:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    _annotate_macro_regions(ax_list, zones)
    sm = plt.cm.ScalarMappable(norm=norm_color, cmap=cmap)
    sm.set_array(need)
    cbar = fig.colorbar(sm, ax=ax_list, fraction=0.03, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value * 100:.2f}"))
    cbar.set_label("Share of territory-wide Need_A (%)")
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#f4a261",
            markersize=6,
            label="Demand zone (Need_A)",
        ),
        Line2D([0], [0], color="#8b97a6", lw=0.8, label="Assignment"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="#1c1c1c",
            markersize=12,
            label="Open site (load)",
        ),
    ]
    fig.suptitle("Pop-up pantry assignment on the HK1980 Grid", fontsize=13, y=0.975)
    subtitles = _place_map_subtitles(fig, ax_list, captions)
    legend = _place_legend_below(fig, handles, subtitles, anchor_x=0.46)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_box = legend.get_window_extent(renderer)
    footer = fig.text(
        0.012,
        0.5 * (float(legend_box.y0) + float(legend_box.y1)) / float(fig.bbox.height),
        f"HK1980 Grid metres  |  GeoJSON {norm['mode']}",
        fontsize=8,
        color="0.35",
        ha="left",
        va="center",
    )
    fig.canvas.draw()
    footer_box = footer.get_window_extent(fig.canvas.get_renderer())
    if footer_box.overlaps(_pad_bbox(legend_box, 6)):
        footer.set_ha("right")
        footer.set_position((0.988, footer.get_position()[1]))
    if norm["mode"] == "scatter_only":
        overlay = " scatter_only: zone markers are CSV x_coord/y_coord only."
        check = ""
    elif n_rings:
        noun = "exterior" if n_rings == 1 else "exteriors"
        overlay = f" Drew {n_rings} polygon {noun} under the scatter."
        check = _crs_check_log(prepared, norm)
    else:
        overlay = " No polygon overlay; zone markers are CSV HK1980 coordinates."
        check = _crs_check_log(prepared, norm)
    log = norm["log"] + check + overlay
    _save(fig, out_path)
    return log


def _column(df: pd.DataFrame, options: Sequence[str], label: str) -> str:
    for name in options:
        if name in df.columns:
            return name
    raise KeyError(f"{label} column not found; expected one of {list(options)}")


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value) == 1
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return False
        return float(value) == 1.0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "knee"}
    return False


def _model_role(name: Any) -> str:
    text = str(name).strip().lower().replace("_", "-").replace(" ", "")
    if text in {"", "nan", "none", "pareto"}:
        return "curve"
    if "m1" in text and "geo" in text:
        return "m1geo"
    if text.startswith("m2"):
        return "m2"
    return "curve"


def _series_key(tau: Any, curve: Any) -> str:
    """Label a Pareto series. Missing tau is one unspecified curve, not 'no load cap'."""
    if isinstance(curve, str) and curve.strip() and curve.strip().lower() not in {"nan", "none"}:
        return curve.strip()
    if isinstance(tau, str):
        text = tau.strip().lower()
        if text in {"inf", "infinity", "uncapped"}:
            return "No load cap"
        try:
            number = float(text)
        except ValueError:
            return "M3"
    else:
        try:
            if tau is None or pd.isna(tau):
                return "M3"
            number = float(tau)
        except (TypeError, ValueError):
            return "M3"
    if np.isinf(number):
        return "No load cap"
    if not np.isfinite(number):
        return "M3"
    return f"tau={number:g}"


def _is_headline_name(name: str) -> bool:
    """True when a series label refers to the tau=1.6 curve."""
    tokens = name.replace("_", " ").replace("=", " ").replace("-", " ").split()
    for token in tokens:
        try:
            if abs(float(token) - 1.6) <= 1e-8:
                return True
        except ValueError:
            continue
    return False


def _headline_curve(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    named = df.loc[df["series"].astype(str).map(_is_headline_name)]
    if not named.empty:
        return named
    if "tau" not in df.columns:
        return df.iloc[0:0]
    tau_values = pd.to_numeric(df["tau"], errors="coerce").to_numpy(dtype=float)
    series = df["series"].astype(str).str.lower()
    uncapped = series.str.contains("no load") | series.str.contains("uncap")
    mask = np.isfinite(tau_values) & np.isclose(tau_values, 1.6) & ~uncapped.to_numpy(dtype=bool)
    if bool(mask.any()):
        return df.loc[mask]
    return df.iloc[0:0]


def _select_knee(curve: pd.DataFrame) -> Optional[pd.Series]:
    """Knee on the tau=1.6 curve, or the flagged is_knee row when present."""
    if curve.empty:
        return None
    if "is_knee" in curve.columns:
        flagged = curve.loc[curve["is_knee"].map(_as_bool)]
        if not flagged.empty:
            prefer = _headline_curve(flagged)
            return (prefer if not prefer.empty else flagged).iloc[0]
    ref = _headline_curve(curve)
    if ref.empty:
        capped = curve.loc[curve["series"] != "No load cap"]
        ref = capped if not capped.empty else curve
    if int(ref["series"].nunique()) > 1:
        largest = ref.groupby("series").size().idxmax()
        ref = ref.loc[ref["series"] == largest]
    ref = ref.reset_index(drop=True)
    pos = _knee_position(
        ref["D_max"].to_numpy(dtype=float),
        ref["weighted_avg_dist_km"].to_numpy(dtype=float),
    )
    return ref.iloc[pos]


def _safe_legend(ax: Axes, loc: str = "best") -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, frameon=False, fontsize=8, loc=loc)


def _knee_position(dmax: np.ndarray, wavg: np.ndarray) -> int:
    """Index closest to the utopia of smallest D_max and lowest average distance."""
    dmax = np.asarray(dmax, dtype=float)
    wavg = np.asarray(wavg, dtype=float)
    d_span = float(np.nanmax(dmax) - np.nanmin(dmax))
    w_span = float(np.nanmax(wavg) - np.nanmin(wavg))
    d_norm = (dmax - np.nanmin(dmax)) / d_span if d_span > 0 else np.zeros_like(dmax)
    w_norm = (wavg - np.nanmin(wavg)) / w_span if w_span > 0 else np.zeros_like(wavg)
    return int(np.nanargmin(np.hypot(d_norm, w_norm)))


def _x_value(row: Mapping[str, Any] | pd.Series) -> Optional[float]:
    for key in ("D_max", "d_max", "max_dist_km"):
        if key not in row:
            continue
        number = _finite(row[key])
        if number is not None:
            return number
    return None


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if np.isfinite(number):
        return number
    return None


def _label_bbox(
    px: float,
    py: float,
    dx: float,
    dy: float,
    text: str,
    ha: str,
    va: str,
    dpi: float,
    fontsize: float = 8.0,
) -> Bbox:
    """Approximate annotation box in display pixels. Offset is in points."""
    scale = float(dpi) / 72.0
    width = fontsize * (0.58 * len(text) + 1.35) * scale
    height = fontsize * 1.7 * scale
    anchor_x = px + dx * scale
    anchor_y = py + dy * scale
    if ha == "left":
        left = anchor_x
    elif ha == "right":
        left = anchor_x - width
    else:
        left = anchor_x - 0.5 * width
    if va == "bottom":
        bottom = anchor_y
    elif va == "top":
        bottom = anchor_y - height
    else:
        bottom = anchor_y - 0.5 * height
    return Bbox.from_bounds(left, bottom, width, height)


def _offset_candidates(px: float, py: float, bounds: Bbox) -> list[tuple[float, float, str, str]]:
    """Point offsets, inward first, as (dx points, dy points, ha, va)."""
    cx = 0.5 * (bounds.x0 + bounds.x1)
    cy = 0.5 * (bounds.y0 + bounds.y1)
    inward = float(np.arctan2(cy - py, cx - px))
    angles = [inward + k * (np.pi / 10.0) for k in range(-8, 9)]
    angles.extend(
        (
            0.0,
            np.pi / 2,
            np.pi,
            -np.pi / 2,
            np.pi / 4,
            -np.pi / 4,
            3 * np.pi / 4,
            -3 * np.pi / 4,
        )
    )
    found: list[tuple[float, float, str, str]] = []
    seen: set[tuple[int, int]] = set()
    for radius in (16, 26, 38, 52, 68, 86, 106):
        for angle in angles:
            dx = float(radius * np.cos(angle))
            dy = float(radius * np.sin(angle))
            key = (int(round(dx / 4.0)), int(round(dy / 4.0)))
            if key in seen:
                continue
            seen.add(key)
            if dx >= 6:
                ha = "left"
            elif dx <= -6:
                ha = "right"
            else:
                ha = "center"
            if dy >= 6:
                va = "bottom"
            elif dy <= -6:
                va = "top"
            else:
                va = "center"
            found.append((dx, dy, ha, va))
    return found


def _occupied_region(fig: Figure, ax: Axes) -> list[Bbox]:
    """Legend, titles, axis labels, and every other axes. The host axes stays free."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied: list[Bbox] = []
    legend = ax.get_legend()
    if legend is not None:
        occupied.append(_pad_bbox(legend.get_window_extent(renderer), 4))
    for artist in (ax.title, ax.xaxis.label, ax.yaxis.label):
        if artist.get_text().strip():
            occupied.append(_pad_bbox(artist.get_window_extent(renderer), 3))
    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None and suptitle.get_text().strip():
        occupied.append(_pad_bbox(suptitle.get_window_extent(renderer), 3))
    for other in fig.axes:
        if other is ax or not other.get_visible():
            continue
        occupied.append(_pad_bbox(other.get_window_extent(renderer), 6))
    return occupied


def _make_callout(
    ax: Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    dx: float,
    dy: float,
    ha: str,
    va: str,
) -> Any:
    return ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va=va,
        fontsize=8,
        color=color,
        arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6, "shrinkA": 0, "shrinkB": 3},
        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.94},
        zorder=6,
        annotation_clip=False,
        gid="pareto-callout",
    )


def _leader_labels(ax: Axes, specs: Sequence[tuple[float, float, str, str, str]]) -> None:
    """Mark M1-Geo, M2, and the knee with short labels that do not cover each other."""
    if not specs:
        return
    fig = ax.figure
    order = sorted(
        range(len(specs)),
        key=lambda i: (
            min(
                abs(float(specs[i][0]) - ax.get_xlim()[0]),
                abs(ax.get_xlim()[1] - float(specs[i][0])),
                abs(float(specs[i][1]) - ax.get_ylim()[0]),
                abs(ax.get_ylim()[1] - float(specs[i][1])),
            ),
            i,
        ),
    )
    for index in order:
        x, y, text, color, marker = specs[index]
        ax.scatter(
            [x],
            [y],
            s=78,
            marker=marker,
            color=color,
            zorder=5,
            label="_nolegend_",
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    host = ax.get_window_extent(renderer)
    occupied = _occupied_region(fig, ax)
    for collection in ax.collections:
        offsets = np.asarray(collection.get_offsets(), dtype=float)
        if offsets.size == 0:
            continue
        pixels = ax.transData.transform(offsets)
        for px, py in np.atleast_2d(pixels):
            occupied.append(Bbox.from_bounds(float(px) - 7, float(py) - 7, 14, 14))

    for index in order:
        x, y, text, color, _marker = specs[index]
        px, py = ax.transData.transform((x, y))
        chosen: Optional[Any] = None
        fallback: Optional[tuple[float, float, str, str]] = None
        for dx, dy, ha, va in _offset_candidates(float(px), float(py), host):
            estimate = _label_bbox(float(px), float(py), dx, dy, text, ha, va, fig.dpi)
            if fallback is None and not _overlaps_any(estimate, occupied, 2):
                fallback = (dx, dy, ha, va)
            if not _bbox_inside(estimate, host, 3):
                continue
            if _overlaps_any(estimate, occupied, 3):
                continue
            trial = _make_callout(ax, x, y, text, color, dx, dy, ha, va)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            real = trial.get_window_extent(renderer)
            if _bbox_inside(real, host, 1) and not _overlaps_any(real, occupied, 2):
                chosen = trial
                occupied.append(_pad_bbox(real, 3))
                break
            trial.remove()
        if chosen is None and fallback is not None:
            dx, dy, ha, va = fallback
            chosen = _make_callout(ax, x, y, text, color, dx, dy, ha, va)
            fig.canvas.draw()
            occupied.append(_pad_bbox(chosen.get_window_extent(fig.canvas.get_renderer()), 3))
        elif chosen is None:
            chosen = _make_callout(ax, x, y, text, color, 18, 16, "left", "bottom")
            fig.canvas.draw()
            occupied.append(_pad_bbox(chosen.get_window_extent(fig.canvas.get_renderer()), 3))


def _legend_hits_data(legend: Any, axes: Sequence[Axes]) -> bool:
    fig = axes[0].figure
    fig.canvas.draw()
    box = _pad_bbox(legend.get_window_extent(fig.canvas.get_renderer()), 2)
    for ax in axes:
        clouds: list[np.ndarray] = []
        for line in ax.get_lines():
            data = np.asarray(line.get_xydata(), dtype=float)
            if data.size == 0 or data.ndim != 2 or data.shape[1] != 2:
                continue
            span = float(np.nanmax(data[:, 0]) - np.nanmin(data[:, 0]))
            if not np.isfinite(span) or span < 1e-9:
                continue
            clouds.append(data)
        for collection in ax.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.size == 0:
                continue
            clouds.append(np.atleast_2d(offsets))
        if not clouds:
            continue
        stacked = np.vstack(clouds)
        finite = np.isfinite(stacked).all(axis=1)
        stacked = stacked[finite]
        if len(stacked) == 0:
            continue
        pixels = ax.transData.transform(stacked)
        hit = (
            (pixels[:, 0] >= box.x0)
            & (pixels[:, 0] <= box.x1)
            & (pixels[:, 1] >= box.y0)
            & (pixels[:, 1] <= box.y1)
        )
        if bool(np.any(hit)):
            return True
    return False


def _lift_legend_off_data(legend: Any, axes: Sequence[Axes], steps: int = 6) -> None:
    """Raise shared y-limits until an in-axes legend sits above the series."""
    if legend is None or not axes:
        return
    for _ in range(steps):
        if not _legend_hits_data(legend, axes):
            return
        for ax in axes:
            lo, hi = ax.get_ylim()
            span = float(hi - lo) if hi > lo else 1.0
            ax.set_ylim(lo, hi + 0.12 * span)


def _tau_axis_label(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"inf", "infinity", "+inf", "tau=inf", "no cap", "uncapped"}:
        return "inf"
    number = _finite(value)
    if number is None:
        return str(value)
    if np.isinf(number):
        return "inf"
    rounded = round(number, 1)
    if abs(number - rounded) <= 1e-8:
        return f"{rounded:.1f}"
    return f"{number:g}"


def fig2_pareto_tradeoff_curve(pareto_df: pd.DataFrame, out_path: str | Path) -> None:
    """1×2 efficiency–fairness figure.

    Left: need-weighted average distance against effective D_max, for tau=1.6
    and for no load cap. M1-Geo, M2, and the knee are marked off the curve.
    Right: average distance and price of fairness across tau at the knee.
    Time-limit incumbents use a different marker from proven optima.
    """
    if not isinstance(pareto_df, pd.DataFrame):
        raise TypeError("pareto_df must be a pandas DataFrame.")
    d_col = _column(pareto_df, ("D_max", "d_max"), "D_max")
    w_col = _column(
        pareto_df,
        ("weighted_avg_dist_km", "weighted_avg_distance_km"),
        "weighted average distance",
    )
    p_col = _column(
        pareto_df,
        ("price_of_fairness_pct", "price_of_fairness"),
        "price of fairness",
    )
    frame = pareto_df.copy()
    frame = frame.rename(
        columns={d_col: "D_max", w_col: "weighted_avg_dist_km", p_col: "price_of_fairness_pct"}
    )
    if "model" not in frame.columns:
        frame["model"] = "M3"
    if "curve_id" not in frame.columns:
        frame["curve_id"] = "A_load_cap"
    if "status" not in frame.columns:
        frame["status"] = "OPTIMAL"
    frame["role"] = frame["model"].map(_model_role)
    frame["status"] = frame["status"].astype(str)
    solved = frame["status"].isin(_SOLVED_STATUS)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.8, 5.8))
    fig.subplots_adjust(left=0.08, right=0.91, bottom=0.14, top=0.84, wspace=0.40)
    series_style = (
        ("A_load_cap", "tau = 1.6", "#1f4e79", "-"),
        ("B_no_load_cap", "No load cap", "#E07A3D", "--"),
    )
    any_time_limit = False
    plotted_left = False
    for curve_id, label, color, linestyle in series_style:
        part = frame.loc[frame["curve_id"] == curve_id].sort_values("D_max")
        if part.empty:
            continue
        y = pd.to_numeric(part["weighted_avg_dist_km"], errors="coerce")
        status = part["status"]
        y = y.where(status.isin(_SOLVED_STATUS))
        if not bool(y.notna().any()):
            continue
        plotted_left = True
        ax_l.plot(
            part["D_max"],
            y,
            color=color,
            linestyle=linestyle,
            linewidth=1.7,
            label=label,
            zorder=2,
        )
        optimal = status.eq("OPTIMAL") & y.notna()
        limited = status.eq("FEASIBLE_AT_TIME_LIMIT") & y.notna()
        if bool(optimal.any()):
            ax_l.scatter(
                part.loc[optimal, "D_max"],
                y.loc[optimal],
                s=28,
                marker="o",
                color=color,
                zorder=3,
            )
        if bool(limited.any()):
            any_time_limit = True
            ax_l.scatter(
                part.loc[limited, "D_max"],
                y.loc[limited],
                s=36,
                marker="X",
                color=color,
                zorder=4,
            )
    if any_time_limit:
        ax_l.scatter([], [], marker="X", c="#333333", s=36, label="Time-limit incumbent")

    specs: list[tuple[float, float, str, str, str]] = []
    seen_models: set[str] = set()
    for _, row in frame.loc[frame["role"].isin(["m1geo", "m2"])].iterrows():
        model_name = str(row["model"])
        if model_name in seen_models or not solved.loc[row.name]:
            continue
        seen_models.add(model_name)
        x_val = _x_value(row)
        y_val = _finite(row.get("weighted_avg_dist_km"))
        if x_val is None or y_val is None:
            continue
        if row["role"] == "m1geo":
            specs.append((x_val, y_val, "M1-Geo", "#F58518", "s"))
        else:
            specs.append((x_val, y_val, "M2", "#E45756", "^"))

    knee_rows = frame.loc[frame["is_knee"].map(_as_bool)] if "is_knee" in frame.columns else frame.iloc[0:0]
    if not knee_rows.empty and "curve_id" in knee_rows.columns:
        preferred = knee_rows.loc[knee_rows["curve_id"] == "A_load_cap"]
        knee_rows = preferred if not preferred.empty else knee_rows
    if not knee_rows.empty:
        knee = knee_rows.iloc[0]
        x_knee = _x_value(knee)
        y_knee = _finite(knee.get("weighted_avg_dist_km"))
        if x_knee is not None and y_knee is not None:
            ax_l.axvline(x_knee, color="#333333", lw=0.7, ls=":", zorder=1)
            specs.append((x_knee, y_knee, "Knee", "#222222", "*"))
    if specs:
        plotted_left = True

    if not plotted_left:
        ax_l.text(0.5, 0.5, "No feasible Pareto points", ha="center", va="center", transform=ax_l.transAxes)
    else:
        x_left, x_right = ax_l.get_xlim()
        y_low, y_high = ax_l.get_ylim()
        if float(x_right - x_left) < 0.05:
            mid = 0.5 * float(x_left + x_right)
            x_left, x_right = mid - 0.2, mid + 0.2
        x_pad = 0.12 * float(x_right - x_left)
        y_span = float(y_high - y_low) if y_high > y_low else 0.4
        ax_l.set_xlim(float(x_left) - x_pad, float(x_right) + x_pad)
        ax_l.set_ylim(float(y_low) - 0.08 * y_span, float(y_high) + 0.18 * y_span)
    ax_l.set_xlabel("Effective D_max (km)")
    ax_l.set_ylabel("Need-weighted average distance (km)")
    ax_l.set_title("Average distance versus effective D_max")
    ax_l.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    _safe_legend(ax_l)
    _lift_legend_off_data(ax_l.get_legend(), [ax_l])
    if specs:
        _leader_labels(ax_l, specs)

    sweep = frame.loc[frame["curve_id"] == "tau_sweep"].copy()
    if sweep.empty:
        ax_r.text(
            0.5,
            0.5,
            "No tau sweep at the knee",
            ha="center",
            va="center",
            transform=ax_r.transAxes,
        )
        ax_r.set_axis_off()
    else:
        sweep["tau_num"] = pd.to_numeric(sweep["tau"], errors="coerce")
        sweep["_ord"] = sweep["tau_num"].where(np.isfinite(sweep["tau_num"]), np.inf)
        text_tau = sweep["tau"].astype(str).str.lower()
        sweep.loc[text_tau.isin(["inf", "infinity", "+inf"]), "_ord"] = np.inf
        sweep = sweep.sort_values(["_ord"]).drop_duplicates("_ord", keep="first")
        x_pos = np.arange(len(sweep))
        labels = [_tau_axis_label(value) for value in sweep["tau"].tolist()]
        avg = pd.to_numeric(sweep["weighted_avg_dist_km"], errors="coerce")
        pof = pd.to_numeric(sweep["price_of_fairness_pct"], errors="coerce")
        status = sweep["status"].astype(str)
        feasible = status.isin(_SOLVED_STATUS)
        ax_r.plot(x_pos, avg.where(feasible), color="#1f4e79", lw=1.6, zorder=2)
        ax_p = ax_r.twinx()
        ax_p.plot(x_pos, pof.where(feasible), color="#C44E52", lw=1.6, ls="--", zorder=2)
        status_handles: list[Line2D] = []
        for mask, marker, name in (
            (status.eq("OPTIMAL") & feasible, "o", "OPTIMAL"),
            (status.eq("FEASIBLE_AT_TIME_LIMIT") & feasible, "X", "Time limit"),
        ):
            if not bool(mask.any()):
                continue
            ax_r.scatter(
                x_pos[mask.to_numpy()],
                avg.loc[mask],
                marker=marker,
                s=46,
                color="#1f4e79",
                zorder=4,
                label="_nolegend_",
            )
            ax_p.scatter(
                x_pos[mask.to_numpy()],
                pof.loc[mask],
                marker=marker,
                s=46,
                facecolors="none",
                edgecolors="#C44E52",
                linewidths=1.3,
                zorder=4,
                label="_nolegend_",
            )
            status_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=marker,
                    color="none",
                    markerfacecolor="#333333",
                    markeredgecolor="#333333",
                    markersize=7,
                    linestyle="None",
                    label=name,
                )
            )
        ax_r.set_xlim(-0.45, float(len(sweep) - 1) + 0.45)
        ax_r.set_xticks(x_pos)
        ax_r.set_xticklabels(labels)
        ax_r.set_xlabel("Load-cap multiplier tau")
        ax_r.set_ylabel("Need-weighted average distance (km)", color="#1f4e79")
        ax_p.set_ylabel("Price of fairness vs M1-Geo (%)", color="#C44E52")
        ax_r.tick_params(axis="y", colors="#1f4e79")
        ax_p.tick_params(axis="y", colors="#C44E52")
        knee_caps = pd.to_numeric(sweep["D_max"], errors="coerce").dropna()
        if knee_caps.empty:
            ax_r.set_title("Average distance and price of fairness at the knee")
        else:
            ax_r.set_title(
                f"Average distance and price of fairness at the knee ({float(knee_caps.iloc[0]):.2f} km)"
            )
        ax_r.grid(True, axis="y", linestyle="--", linewidth=0.4, alpha=0.5)
        metric_handles = [
            Line2D([0], [0], color="#1f4e79", lw=1.6, label="Average km"),
            Line2D([0], [0], color="#C44E52", lw=1.6, ls="--", label="Price of fairness (%)"),
        ]
        right_legend = ax_r.legend(
            handles=metric_handles + status_handles,
            frameon=False,
            fontsize=7.5,
            loc="upper right",
        )
        _lift_legend_off_data(right_legend, [ax_r, ax_p])
        if not bool(feasible.any()):
            ax_r.text(
                0.5,
                0.5,
                "No feasible tau-sweep points",
                ha="center",
                va="center",
                transform=ax_r.transAxes,
            )

    fig.suptitle("Efficiency–fairness trade-off", fontsize=13, y=0.98)
    _save(fig, out_path)


def _weighted_ecdf(distance: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = np.isfinite(distance) & np.isfinite(weight) & (weight >= 0)
    d = np.asarray(distance, dtype=float)[mask]
    w = np.asarray(weight, dtype=float)[mask]
    if d.size == 0 or float(w.sum()) <= 0:
        return np.array([]), np.array([])
    order = np.argsort(d, kind="mergesort")
    d = d[order]
    w = w[order]
    cum = np.cumsum(w)
    cum /= cum[-1]
    return d, cum


def fig3_access_distribution_comparison(
    prepared: PreparedData,
    results_by_name: Mapping[str, SolveResult],
    out_path: str | Path,
) -> None:
    """Need-weighted ECDF of assigned distance and the open-site load distribution."""
    if not isinstance(results_by_name, Mapping):
        raise TypeError("results_by_name must map model name -> SolveResult.")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0))
    ax_e, ax_l = axes
    ecdf_drawn = 0
    load_sets: list[np.ndarray] = []
    load_names: list[str] = []
    load_colors: list[str] = []
    skipped: list[str] = []

    for i, (name, result) in enumerate(results_by_name.items()):
        color = _color_for(str(name), i)
        if not _is_solved(result):
            skipped.append(str(name))
            continue
        assigned = _assignment_frame(prepared, result)
        d, cum = _weighted_ecdf(
            assigned["distance_km"].to_numpy(dtype=float),
            assigned["need"].to_numpy(dtype=float),
        )
        if d.size:
            ax_e.step(
                np.concatenate(([d[0]], d)),
                np.concatenate(([0.0], cum)),
                where="post",
                color=color,
                lw=1.8,
                label=str(name),
            )
            ecdf_drawn += 1
        open_sites = _open_loads(prepared, result, assigned)
        if not open_sites.empty:
            load_sets.append(open_sites["load"].to_numpy(dtype=float) * 100.0)
            load_names.append(str(name))
            load_colors.append(color)

    ax_e.axvline(_ACCESS_KM, color="#E45756", linestyle="--", linewidth=1.0, label="1.5 km")
    ax_e.set_xlabel("Assigned distance (km)")
    ax_e.set_ylabel("Need-weighted cumulative share")
    ax_e.set_xlim(0.0, 8.0)
    ax_e.set_ylim(0.0, 1.02)
    ax_e.set_title("Need-weighted ECDF of access distance")
    ax_e.grid(True, linestyle="--", linewidth=0.4, alpha=0.5)
    ax_e.text(
        0.98,
        0.04,
        "Structural tail: T09 (Lamma & Po Toi) is assigned 24.73 km.\n"
        "The need-weighted ECDF reaches 1.0 at that distance.",
        transform=ax_e.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="0.25",
        linespacing=1.25,
    )
    _safe_legend(ax_e, loc="center right")
    if ecdf_drawn == 0:
        ax_e.text(0.5, 0.5, "No solved assignments", ha="center", va="center", transform=ax_e.transAxes)

    if load_sets:
        box = ax_l.boxplot(
            load_sets,
            vert=False,
            tick_labels=load_names,
            patch_artist=True,
            widths=0.55,
            showfliers=False,
        )
        for patch, color in zip(box["boxes"], load_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
        for pos, (vals, color) in enumerate(zip(load_sets, load_colors), start=1):
            ax_l.scatter(
                vals,
                np.full(len(vals), pos),
                s=16,
                color=color,
                alpha=0.9,
                zorder=3,
            )
    else:
        ax_l.text(0.5, 0.5, "No open-site loads", ha="center", va="center", transform=ax_l.transAxes)
    ax_l.set_xlabel("Open-site Need_A share (%)")
    ax_l.set_title("Site-load distribution")
    ax_l.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.5)

    fig.suptitle("Community access and site load", fontsize=13)
    if skipped:
        fig.text(0.01, -0.02, "Unsolved, omitted: " + ", ".join(skipped), fontsize=8, color="0.4")
    fig.tight_layout()
    _save(fig, out_path)


def _district_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.index.name in {"district_clean", "district"} and not any(
        c in out.columns for c in ("district_clean", "district")
    ):
        out = out.reset_index()
    if "district_clean" in out.columns:
        out["district_clean"] = out["district_clean"].astype(str)
        return out
    if "district" in out.columns:
        out["district_clean"] = out["district"].astype(str)
        return out
    raise KeyError("district_delta_df needs a district_clean or district column.")


def _delta_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for name in ("delta_avg_dist_km", "delta_km", "delta_average_distance_km", "delta_m3_m1"):
        if name in out.columns:
            out["delta_avg_dist_km"] = out[name].astype(float)
            return out
    m1 = _match_column(out.columns, ("m1",), ("delta",))
    m3 = _match_column(out.columns, ("m3",), ("delta", "quota"))
    if m1 and m3:
        out["delta_avg_dist_km"] = out[m3].astype(float) - out[m1].astype(float)
        return out
    if "delta" in out.columns:
        out["delta_avg_dist_km"] = out["delta"].astype(float)
        return out
    raise KeyError(
        "district_delta_df needs delta_avg_dist_km (M3 minus M1-Geo) "
        "or a pair of M1-Geo and M3 mean-distance columns."
    )


def _match_column(columns: Sequence[str], must: Sequence[str], avoid: Sequence[str]) -> Optional[str]:
    scored: list[tuple[int, str]] = []
    for name in columns:
        low = name.lower()
        if any(token in low for token in avoid):
            continue
        if all(token in low for token in must):
            score = int(any(token in low for token in ("avg", "dist", "km")))
            scored.append((score, name))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def fig4_district_winners_losers(
    district_delta_df: pd.DataFrame,
    out_path: str | Path,
    *,
    comparison_name: str = "M3",
) -> None:
    """Diverging district bars of mean-distance change from M1-Geo.

    ``delta_avg_dist_km`` is the comparison model minus M1-Geo. Negative bars
    are shorter trips under that model. The default name keeps the M3 labels.
    """
    if not isinstance(district_delta_df, pd.DataFrame):
        raise TypeError("district_delta_df must be a pandas DataFrame.")
    frame = _delta_column(_district_column(district_delta_df))
    frame = frame.dropna(subset=["delta_avg_dist_km", "district_clean"])
    if frame.empty:
        raise ValueError("district_delta_df has no finite district deltas.")
    frame = (
        frame.groupby("district_clean", as_index=False)["delta_avg_dist_km"]
        .mean()
        .sort_values("delta_avg_dist_km", ascending=True)
    )
    values = frame["delta_avg_dist_km"].to_numpy(dtype=float)
    labels = frame["district_clean"].tolist()
    colors = np.where(values < 0.0, "#3B6D8C", np.where(values > 0.0, "#C44E52", "#8A8A8A"))

    fig_h = max(4.8, 0.36 * len(frame) + 1.3)
    fig, ax = plt.subplots(figsize=(8.4, fig_h))
    ax.barh(labels, values, color=colors, height=0.72, zorder=2)
    ax.axvline(0.0, color="#222222", linewidth=0.8, zorder=3)
    span = float(np.nanmax(np.abs(values)))
    pad = max(span * 0.45, 0.12)
    ax.set_xlim(float(values.min()) - pad, float(values.max()) + pad)
    for y, val in enumerate(values):
        ha = "left" if val >= 0 else "right"
        nudge = pad * 0.08
        ax.text(
            val + (nudge if val >= 0 else -nudge),
            y,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=7.5,
            color="#222222",
        )
    ax.invert_yaxis()
    ax.set_xlabel(
        f"Δ mean assigned distance (km), {comparison_name} − M1-Geo\n"
        f"Negative values: shorter trip under {comparison_name}"
    )
    ax.set_ylabel("District")
    ax.set_title(f"District change in mean distance from M1-Geo to {comparison_name}")
    ax.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.5)
    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#3B6D8C",
            markersize=8,
            label=f"Shorter under {comparison_name}",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="#C44E52",
            markersize=8,
            label=f"Longer under {comparison_name}",
        ),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right")
    fig.tight_layout()
    _save(fig, out_path)
