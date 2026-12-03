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

    def test_l0_qc_center_foreground_and_defect_cases(self) -> None:
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            rng = np.random.default_rng(42)

            # 1. Sharp bright herb on pure black tray -> should PASS (not UNDEREXPOSED)
            arr_dark_bg = np.zeros((300, 300), dtype=np.uint8)
            patch = rng.integers(120, 220, size=(120, 120), dtype=np.uint8)
            arr_dark_bg[90:210, 90:210] = patch
            p_dark = td_path / "dark_bg_herb.png"
            Image.fromarray(arr_dark_bg, mode="L").convert("RGB").save(p_dark)
            qc_dark = evaluate_image_qc(p_dark)
            self.assertTrue(qc_dark.passed, f"Expected pass on dark-bg sharp herb, got {qc_dark.flags}")

            # 2. Sharp herb on pure white lightbox -> should PASS (not OVEREXPOSED/BLURRY)
            arr_white_bg = np.full((300, 300), 255, dtype=np.uint8)
            arr_white_bg[90:210, 90:210] = rng.integers(40, 140, size=(120, 120), dtype=np.uint8)
            p_white = td_path / "white_bg_herb.png"
            Image.fromarray(arr_white_bg, mode="L").convert("RGB").save(p_white)
            qc_white = evaluate_image_qc(p_white)
            self.assertTrue(qc_white.passed, f"Expected pass on white-bg sharp herb, got {qc_white.flags}")

            # 3. Genuinely underexposed pitch-dark image -> should FAIL with UNDEREXPOSED
            arr_under = np.full((300, 300), 4, dtype=np.uint8)
            p_under = td_path / "underexposed.png"
            Image.fromarray(arr_under, mode="L").convert("RGB").save(p_under)
            qc_under = evaluate_image_qc(p_under)
            self.assertFalse(qc_under.passed)
            self.assertIn("UNDEREXPOSED", qc_under.flags)

            # 4. Genuinely blurry low-contrast image -> should FAIL with BLURRY
            y = np.linspace(80, 160, 300, dtype=np.float32)[:, None]
            arr_blur = np.broadcast_to(y, (300, 300)).astype(np.uint8)
            p_blur = td_path / "blurry.png"
            Image.fromarray(arr_blur, mode="L").convert("RGB").save(p_blur)
            qc_blur = evaluate_image_qc(p_blur)
            self.assertFalse(qc_blur.passed)
            self.assertIn("BLURRY", qc_blur.flags)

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
