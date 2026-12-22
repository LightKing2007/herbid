"""Unit tests for L4 temperature calibration and threshold fitting."""

from __future__ import annotations

import unittest

import numpy as np

from herbid.decision.calibration import TemperatureScaler, calibrate_operating_thresholds


class TestPhase1Modules(unittest.TestCase):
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
