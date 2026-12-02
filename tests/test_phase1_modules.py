"""Unit tests for Phase 1 L0 QC, L2 train-only retrieval index, and L4 temperature calibration."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from herbid.config import PROJECT_ROOT, load_datasets_config
from herbid.data.splits import load_splits
from herbid.decision.calibration import TemperatureScaler, calibrate_operating_thresholds
from herbid.preprocess.qc import evaluate_image_qc
from herbid.vision.retrieval import TrainOnlyVectorIndex


class TestPhase1Modules(unittest.TestCase):
    def test_l0_qc_runs_on_real_sample(self) -> None:
        meta = load_datasets_config()["nbtcm"]
        recs = load_splits(
            PROJECT_ROOT / meta["splits_csv"],
            path_col=meta["path_col"],
            label_col=meta["label_col"],
            split_col=meta["split_col"],
            group_col=meta["group_col"],
            domain_col=meta["domain_col"],
        )
        sample_path = PROJECT_ROOT / meta["root_dir"] / recs[0].path
        qc = evaluate_image_qc(sample_path)
        self.assertGreaterEqual(qc.blur_score, 0.0)
        self.assertGreaterEqual(qc.std_luminance, 0.0)

    def test_vector_index_rejects_non_train_splits(self) -> None:
        idx = TrainOnlyVectorIndex()
        embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            idx.build(embs, ["a", "b"], ["p1", "p2"], ["train", "val"])

        idx.build(embs, ["a", "b"], ["p1", "p2"], ["train", "train"])
        hits, dists = idx.search(np.array([[0.99, 0.01]], dtype=np.float32), top_k=1)
        self.assertEqual(hits[0][0].label, "a")
        self.assertLess(float(dists[0]), 0.01)

    def test_temperature_scaler_and_thresholds(self) -> None:
        rng = np.random.default_rng(0)
        # Overconfident logits (temperature > 1 should reduce NLL)
        logits = np.array(
            [[8.0, 0.0], [0.0, 8.0], [6.0, 0.0], [0.0, 6.0], [3.0, 0.0], [0.0, 3.0]] * 10,
            dtype=np.float32,
        )
        targets = np.array([0, 1, 0, 1, 1, 0] * 10, dtype=np.int64)
        scaler = TemperatureScaler()
        t = scaler.fit(logits, targets)
        self.assertGreater(t, 1.0)
        probs = scaler.predict_proba(logits)
        th = calibrate_operating_thresholds(probs, targets, rng.uniform(0.05, 0.25, size=len(targets)))
        self.assertIn("l4_high_conf_min", th)
        self.assertIn("l4_ood_distance_max", th)


if __name__ == "__main__":
    unittest.main()
