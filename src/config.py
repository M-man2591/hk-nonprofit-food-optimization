"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Central parameters, region mappings, and scenario grids for Project F.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
CLEANED_DIR: Path = OUTPUT_DIR / "cleaned_data"
TABLES_DIR: Path = OUTPUT_DIR / "tables"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"

DEMAND_CSV: Path = DATA_DIR / "demand_zones.csv"
SITES_CSV: Path = DATA_DIR / "candidate_sites.csv"
DISTANCE_CSV: Path = DATA_DIR / "distance_matrix.csv"
DEMAND_GEOJSON: Path = DATA_DIR / "demand_zones.geojson"
SITES_GEOJSON: Path = DATA_DIR / "candidate_sites.geojson"

# ---------------------------------------------------------------------------
# Observed / derived / assumed labels (for notes & tables)
# ---------------------------------------------------------------------------
INPUT_CLASSIFICATION: Mapping[str, str] = {
    "census_counts": "observed",
    "hk1980_coords": "observed",
    "euclidean_distance_km": "derived",
    "need_weights": "derived",
    "water_barrier_a_ij": "derived",
    "p": "assumed",
    "tau": "assumed",
    "D_max": "assumed",
    "district_quota": "assumed",
    "disruption_closures": "assumed",
}

# ---------------------------------------------------------------------------
# Headline case (assumed / policy)
# ---------------------------------------------------------------------------
P_HEADLINE: int = 25
TAU_HEADLINE: float = 1.6
NEED_HEADLINE: str = "Need_A"
TIME_LIMIT_SEC: float = 120.0
# Secondary weight on need-weighted distance in the minimax objective.
# 1e-2 keeps 0.01 * average distance outside a 1e-6 relative MIP gap without
# trading a meaningfully worse effective L for a shorter average.
M2_EPSILON: float = 1e-2
# A zone may exceed the cap only when it is already within this distance of
# its nearest compatible hall. T09's structural minimum must not raise L.
STRUCTURAL_TOL_KM: float = 1e-6
# Used as L_max only when every assigned zone is already at its structural minimum.
EFFECTIVE_L_FLOOR_KM: float = 1e-6
MIP_REL_GAP: float = 1e-6
D_MAX_ROUND_KM: float = 0.1

NEED_A_WEIGHTS: Mapping[str, float] = {
    "low_income_households": 0.50,
    "elderly_population": 0.30,
    "lone_parent_households": 0.20,
}

NEED_COLUMNS: List[str] = ["Need_A", "Need_B", "Need_C", "Need_D", "Need_Pop"]

# ---------------------------------------------------------------------------
# Geography (derived policy rule)
# ---------------------------------------------------------------------------
REGION_TO_DISTRICTS: Dict[str, List[str]] = {
    "HK_Island": [
        "Central and Western",
        "Wan Chai",
        "Eastern",
        "Southern",
    ],
    "Kowloon": [
        "Yau Tsim Mong",
        "Sham Shui Po",
        "Kowloon City",
        "Wong Tai Sin",
        "Kwun Tong",
    ],
    "New_Territories_Mainland": [
        "Kwai Tsing",
        "Tsuen Wan",
        "Tuen Mun",
        "Yuen Long",
        "North",
        "Tai Po",
        "Sha Tin",
        "Sai Kung",
    ],
    "Islands": ["Islands"],
}

DISTRICT_TO_REGION: Dict[str, str] = {
    district: region
    for region, districts in REGION_TO_DISTRICTS.items()
    for district in districts
}

# Isolated macro-regions that cannot cross water under a_ij.
ISOLATED_REGIONS: List[str] = ["HK_Island", "Islands"]
CONTIGUOUS_REGIONS: List[str] = ["Kowloon", "New_Territories_Mainland"]

# Restricted-room flag: dynamic regex on site_name (case-insensitive).
RESTRICTED_ROOM_REGEX: str = r"only.*room"

# ---------------------------------------------------------------------------
# Experiment grids (milestone 2)
# ---------------------------------------------------------------------------
P_SWEEP: List[int] = [10, 15, 20, 25, 30, 35, 40]
COVERAGE_RADII_KM: List[float] = [1.0, 1.5, 2.0]
PARETO_N_POINTS: int = 12
# 1.6 is included so the headline tau sits on the knee sweep, not only on the frontier.
TAU_SWEEP: List[float] = [1.3, 1.4, 1.5, 1.6, 1.8, 2.0, float("inf")]
DISRUPTION_SEED: int = 3010
DISRUPTION_N_TRIALS: int = 50
DISRUPTION_CLOSE_COUNT: int = 5
DISRUPTION_TOP_LOAD_CLOSE: int = 3

# Expected cardinalities (observed data integrity)
N_ZONES: int = 452
N_SITES: int = 115
N_DISTANCES: int = 51_980
N_DISTRICTS: int = 18
