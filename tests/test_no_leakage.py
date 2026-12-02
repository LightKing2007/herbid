"""Automated data leakage and Track A / Track B compliance tests across all 4 local datasets."""

from __future__ import annotations

import unittest
from pathlib import Path

from herbid.config import PROJECT_ROOT, assert_dataset_allowed, load_datasets_config
from herbid.data.splits import load_splits, validate_splits_no_leakage


class TestDatasetNoLeakageAndCompliance(unittest.TestCase):
    def test_all_four_datasets_zero_leakage(self) -> None:
        datasets = load_datasets_config()
        for name, meta in datasets.items():
            csv_path = PROJECT_ROOT / meta["splits_csv"]
            self.assertTrue(csv_path.is_file(), f"Missing splits.csv for {name}: {csv_path}")
            records = load_splits(
                csv_path=csv_path,
                path_col=meta["path_col"],
                label_col=meta["label_col"],
                split_col=meta["split_col"],
                group_col=meta.get("group_col"),
                part_col=meta.get("part_col"),
                domain_col=meta.get("domain_col"),
            )
            self.assertGreater(len(records), 0, f"{name} splits.csv is empty")
            report = validate_splits_no_leakage(records)
            self.assertTrue(report["ok"], f"Leakage detected in {name}: {report}")
            self.assertEqual(report["path_overlaps"], {})
            self.assertEqual(report["group_overlaps"], {})

    def test_nbtcm_domain_isolation(self) -> None:
        meta = load_datasets_config()["nbtcm"]
        records = load_splits(
            csv_path=PROJECT_ROOT / meta["splits_csv"],
            path_col=meta["path_col"],
            label_col=meta["label_col"],
            split_col=meta["split_col"],
            group_col=meta["group_col"],
            domain_col=meta["domain_col"],
        )
        # Dataset 2 (pharmacy_mobile) must appear ONLY in test split
        mobile_splits = {r.split for r in records if r.domain == "pharmacy_mobile"}
        self.assertEqual(mobile_splits, {"test"})
        web_splits = {r.split for r in records if r.domain == "web"}
        self.assertEqual(web_splits, {"train", "val"})

    def test_track_b_blocks_non_commercial_datasets(self) -> None:
        for forbidden in ("chm315", "chm100", "zenodo56"):
            assert_dataset_allowed(forbidden, track="A")
            with self.assertRaises(PermissionError):
                assert_dataset_allowed(forbidden, track="B")
        # NB-TCM-CHM has clean CC BY 4.0 license
        assert_dataset_allowed("nbtcm", track="B")


if __name__ == "__main__":
    unittest.main()
