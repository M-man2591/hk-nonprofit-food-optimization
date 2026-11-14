"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Ingestion, district harmonization, audits, water barriers, and need weights.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd

from . import config


@dataclass
class PreparedData:
    """Audited demand, sites, distances, and sparse compatibility structures."""

    zones: pd.DataFrame
    sites: pd.DataFrame
    distances: pd.DataFrame
    district_summary: pd.DataFrame
    audit_log: List[str]
    # Dense distance matrix indexed by (zone_id, site_id) -> km
    dist_matrix: pd.DataFrame
    # Compatibility a_ij as boolean DataFrame (zones x sites)
    a_matrix: pd.DataFrame
    restricted_site_ids: List[str]


def _harmonize_district(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace("&", "and", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _regions_compatible(zone_region: str, site_region: str) -> bool:
    if zone_region == "HK_Island":
        return site_region == "HK_Island"
    if zone_region == "Islands":
        return site_region == "Islands"
    if zone_region in config.CONTIGUOUS_REGIONS:
        return site_region in config.CONTIGUOUS_REGIONS
    return False


def _normalize_share(values: pd.Series) -> pd.Series:
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Need weight denominator is zero.")
    return values.astype(float) / total


def build_need_weights(zones: pd.DataFrame) -> pd.DataFrame:
    """Construct Need_A..Need_Pop (derived; sum to 1)."""
    out = zones.copy()
    lih = out["low_income_households"].astype(float)
    eld = out["elderly_population"].astype(float)
    lph = out["lone_parent_households"].astype(float)
    deep = out["dhi_1"].astype(float) + out["dhi_2"].astype(float)
    pop = out["population"].astype(float)

    out["Need_A"] = (
        config.NEED_A_WEIGHTS["low_income_households"] * _normalize_share(lih)
        + config.NEED_A_WEIGHTS["elderly_population"] * _normalize_share(eld)
        + config.NEED_A_WEIGHTS["lone_parent_households"] * _normalize_share(lph)
    )
    out["Need_B"] = _normalize_share(lih)
    out["Need_C"] = _normalize_share(eld)
    out["Need_D"] = _normalize_share(deep)
    out["Need_Pop"] = _normalize_share(pop)

    for col in config.NEED_COLUMNS:
        s = float(out[col].sum())
        if abs(s - 1.0) > 1e-8:
            raise AssertionError(f"{col} sums to {s}, expected 1.0")
    return out


def _build_a_matrix(zones: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    zone_regions = zones.set_index("zone_id")["macro_region"]
    site_regions = sites.set_index("site_id")["macro_region"]
    rows: Dict[str, Dict[str, bool]] = {}
    for zid, zr in zone_regions.items():
        rows[zid] = {
            sid: _regions_compatible(zr, sr) for sid, sr in site_regions.items()
        }
    return pd.DataFrame.from_dict(rows, orient="index")[list(site_regions.index)]


def load_and_prepare(write_outputs: bool = True) -> PreparedData:
    """Load CSVs, audit, derive flags/weights/a_ij, optionally write cleaned tables."""
    audit: List[str] = []
    zones = pd.read_csv(config.DEMAND_CSV)
    sites = pd.read_csv(config.SITES_CSV)
    distances = pd.read_csv(config.DISTANCE_CSV)

    # --- Cardinality & keys (observed) ---
    assert len(zones) == config.N_ZONES, f"Expected {config.N_ZONES} zones, got {len(zones)}"
    assert zones["zone_id"].is_unique, "zone_id not unique"
    assert len(sites) == config.N_SITES, f"Expected {config.N_SITES} sites, got {len(sites)}"
    assert sites["site_id"].is_unique, "site_id not unique"
    assert len(distances) == config.N_DISTANCES, (
        f"Expected {config.N_DISTANCES} distances, got {len(distances)}"
    )
    assert not distances.duplicated(["zone_id", "site_id"]).any(), "duplicate (zone,site)"
    assert distances["distance_km"].isna().sum() == 0, "NaN in distance_km"
    audit.append(
        f"PASS cardinality: zones={len(zones)}, sites={len(sites)}, "
        f"distances={len(distances)}"
    )

    census_cols = [
        "population",
        "elderly_population",
        "lone_parent_households",
        "dhi_1",
        "dhi_2",
        "dhi_3",
        "low_income_households",
    ]
    assert int(zones["suppression_or_missing_flag"].sum()) == 0
    assert zones[census_cols].isna().sum().sum() == 0
    audit.append("PASS census completeness: no suppression flags / missing fields")

    # --- District harmonization ---
    zones["district_clean"] = _harmonize_district(zones["district"])
    sites["district_clean"] = _harmonize_district(sites["district"])
    zone_districts = set(zones["district_clean"])
    site_districts = set(sites["district_clean"])
    assert zone_districts == site_districts, (
        f"District mismatch: zones-only={zone_districts - site_districts}, "
        f"sites-only={site_districts - zone_districts}"
    )
    assert len(zone_districts) == config.N_DISTRICTS
    audit.append(f"PASS district_clean: {config.N_DISTRICTS} harmonized districts")

    # --- Macro-region mapping ---
    unknown = zone_districts - set(config.DISTRICT_TO_REGION)
    assert not unknown, f"Unmapped districts: {unknown}"
    zones["macro_region"] = zones["district_clean"].map(config.DISTRICT_TO_REGION)
    sites["macro_region"] = sites["district_clean"].map(config.DISTRICT_TO_REGION)

    # --- Site suitability flags ---
    sites["has_blank_matched_address"] = (
        sites["matched_address"].isna()
        | (sites["matched_address"].astype(str).str.strip() == "")
    )
    blank_n = int(sites["has_blank_matched_address"].sum())
    audit.append(f"INFO blank matched_address count: {blank_n}")

    room_pat = re.compile(config.RESTRICTED_ROOM_REGEX, re.IGNORECASE)
    sites["is_restricted_room_only"] = sites["site_name"].astype(str).apply(
        lambda name: bool(room_pat.search(name))
    )
    restricted_ids = sites.loc[sites["is_restricted_room_only"], "site_id"].tolist()
    audit.append(
        f"INFO restricted-room (only.*room) site_ids: {restricted_ids} "
        f"(n={len(restricted_ids)}; not asserting ==1 or S003)"
    )

    # --- Need weights (derived) ---
    zones = build_need_weights(zones)

    # --- Distance pivot & a_ij ---
    dist_matrix = distances.pivot(
        index="zone_id", columns="site_id", values="distance_km"
    )
    dist_matrix = dist_matrix.loc[zones["zone_id"], sites["site_id"]]
    a_matrix = _build_a_matrix(zones, sites)
    a_matrix = a_matrix.loc[zones["zone_id"], sites["site_id"]]
    n_compat = int(a_matrix.to_numpy().sum())
    audit.append(f"INFO compatible pairs a_ij=1: {n_compat} / {config.N_DISTANCES}")

    # --- District summary ---
    zone_agg = (
        zones.groupby("district_clean", as_index=False)
        .agg(
            n_zones=("zone_id", "count"),
            population=("population", "sum"),
            elderly_population=("elderly_population", "sum"),
            low_income_households=("low_income_households", "sum"),
        )
    )
    site_agg = (
        sites.groupby("district_clean", as_index=False)
        .agg(n_sites=("site_id", "count"))
    )
    district_summary = zone_agg.merge(site_agg, on="district_clean", how="outer")
    district_summary = district_summary.sort_values("district_clean").reset_index(drop=True)

    if write_outputs:
        config.CLEANED_DIR.mkdir(parents=True, exist_ok=True)
        zones.to_csv(config.CLEANED_DIR / "demand_zones_cleaned.csv", index=False)
        sites.to_csv(config.CLEANED_DIR / "candidate_sites_cleaned.csv", index=False)
        distances.to_csv(config.CLEANED_DIR / "distance_matrix.csv", index=False)
        district_summary.to_csv(
            config.CLEANED_DIR / "district_summary.csv", index=False
        )
        with open(config.CLEANED_DIR / "data_prep_audit.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(audit) + "\n")

    return PreparedData(
        zones=zones,
        sites=sites,
        distances=distances,
        district_summary=district_summary,
        audit_log=audit,
        dist_matrix=dist_matrix,
        a_matrix=a_matrix,
        restricted_site_ids=restricted_ids,
    )


def weight_series(prepared: PreparedData, need_col: str) -> pd.Series:
    if need_col not in prepared.zones.columns:
        raise KeyError(f"Unknown need column: {need_col}")
    return prepared.zones.set_index("zone_id")[need_col].astype(float)


def filter_sites(
    prepared: PreparedData, drop_restricted: bool = False
) -> Tuple[PreparedData, List[str]]:
    """Return a shallow-filtered view excluding restricted-room sites if requested."""
    if not drop_restricted:
        return prepared, list(prepared.sites["site_id"])
    keep = ~prepared.sites["is_restricted_room_only"]
    sites = prepared.sites.loc[keep].copy()
    site_ids = sites["site_id"].tolist()
    dist_matrix = prepared.dist_matrix[site_ids]
    a_matrix = prepared.a_matrix[site_ids]
    distances = prepared.distances[prepared.distances["site_id"].isin(site_ids)].copy()
    return (
        PreparedData(
            zones=prepared.zones,
            sites=sites,
            distances=distances,
            district_summary=prepared.district_summary,
            audit_log=prepared.audit_log
            + [f"INFO dropped restricted sites: {prepared.restricted_site_ids}"],
            dist_matrix=dist_matrix,
            a_matrix=a_matrix,
            restricted_site_ids=prepared.restricted_site_ids,
        ),
        site_ids,
    )
