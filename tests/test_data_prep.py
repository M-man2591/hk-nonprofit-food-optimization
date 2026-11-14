"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Solver-free checks for ingestion, need weights, and the water barrier.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src import config
from src.data_prep import load_and_prepare


class DataPrepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prepared = load_and_prepare(write_outputs=False)

    def test_load_and_prepare(self) -> None:
        prepared = self.prepared
        self.assertEqual(len(prepared.zones), config.N_ZONES)
        self.assertEqual(len(prepared.sites), config.N_SITES)
        self.assertEqual(len(prepared.distances), config.N_DISTANCES)
        self.assertEqual(prepared.dist_matrix.shape, (config.N_ZONES, config.N_SITES))
        self.assertEqual(prepared.a_matrix.shape, (config.N_ZONES, config.N_SITES))
        self.assertTrue(prepared.zones["zone_id"].is_unique)
        self.assertTrue(prepared.sites["site_id"].is_unique)

    def test_need_weights_sum_to_one(self) -> None:
        for col in config.NEED_COLUMNS:
            total = float(self.prepared.zones[col].sum())
            self.assertAlmostEqual(total, 1.0, places=8, msg=col)
            self.assertTrue((self.prepared.zones[col] >= 0).all(), msg=col)

    def test_eighteen_harmonized_districts(self) -> None:
        zone_districts = set(self.prepared.zones["district_clean"])
        site_districts = set(self.prepared.sites["district_clean"])
        self.assertEqual(len(zone_districts), config.N_DISTRICTS)
        self.assertEqual(zone_districts, site_districts)
        self.assertEqual(zone_districts, set(config.DISTRICT_TO_REGION))
        self.assertEqual(len(self.prepared.district_summary), config.N_DISTRICTS)

    def test_restricted_room_flag_uses_regex(self) -> None:
        """Flag is the case-insensitive ``only.*room`` regex, not a fixed count."""
        pattern = re.compile(config.RESTRICTED_ROOM_REGEX, re.IGNORECASE)
        sites = self.prepared.sites
        expected = sites["site_name"].astype(str).str.contains(pattern, na=False)
        flagged = sites["is_restricted_room_only"].astype(bool)
        self.assertTrue(
            expected.reset_index(drop=True).equals(flagged.reset_index(drop=True))
        )
        self.assertEqual(
            set(self.prepared.restricted_site_ids),
            set(sites.loc[flagged, "site_id"].astype(str)),
        )
        # Match count is data-dependent. Do not assert it equals 1.
        self.assertGreaterEqual(int(flagged.sum()), 1)

    def test_a_matrix_blocks_hk_island_cross_kowloon(self) -> None:
        zones = self.prepared.zones
        sites = self.prepared.sites
        hk_zones = zones.loc[zones["macro_region"] == "HK_Island", "zone_id"].astype(str).tolist()
        hk_sites = sites.loc[sites["macro_region"] == "HK_Island", "site_id"].astype(str).tolist()
        kowloon_sites = sites.loc[sites["macro_region"] == "Kowloon", "site_id"].astype(str).tolist()
        self.assertTrue(hk_zones)
        self.assertTrue(hk_sites)
        self.assertTrue(kowloon_sites)

        blocked = self.prepared.a_matrix.loc[hk_zones, kowloon_sites]
        self.assertIsInstance(blocked, pd.DataFrame)
        self.assertFalse(bool(blocked.to_numpy().any()))

        allowed = self.prepared.a_matrix.loc[hk_zones, hk_sites]
        self.assertIsInstance(allowed, pd.DataFrame)
        self.assertTrue(bool(allowed.to_numpy().all()))


if __name__ == "__main__":
    unittest.main()
