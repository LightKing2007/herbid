"""Contract validation (VLM zero-guess, concurrency) and 5-group evaluation metric tests."""

from __future__ import annotations

import unittest

from herbid.eval.metrics import (
    active_id_summary,
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    hierarchical_consistency,
    macro_f1,
    mcnemar_vlm_gate,
    ood_auroc,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.schemas.contracts import ConcurrencyToken, validate_vlm_output


class TestContracts(unittest.TestCase):
    def test_valid_vlm_output_passes(self) -> None:
        payload = {
            "schema_version": "1.0",
            "selected_herb_id": "H001",
            "visual_traits": {
                "part_category": "根及根茎类",
                "shape": "细长条状",
                "cut_type": "段",
                "surface_color": ["灰黄色", "灰棕色"],
                "surface_texture": ["纵向细纹"],
                "special_structures": ["大量细长根须"],
                "extra_tags": ["根须细密弯曲"],
                "rhizome_structure": "unknown",
            },
            "conditional_traits": {
                "cross_section_visible": True,
                "cross_section_color": "黄白色",
                "cross_section_pattern": "unknown",
                "scale_calibrated": False,
                "diameter_mm": None,
                "length_mm": None,
            },
            "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
        }
        res = validate_vlm_output(payload, allowed_candidate_ids=["H001", "H023"])
        self.assertTrue(res.valid, res.errors)
        self.assertFalse(res.non_visual_violation)

    def test_vlm_non_visual_guess_is_rejected(self) -> None:
        payload = {
            "selected_herb_id": "H001",
            "visual_traits": {"part_category": "根及根茎类"},
            "non_visual_traits": {"odor": "辛香浓烈"},
        }
        res = validate_vlm_output(payload, allowed_candidate_ids=["H001"])
        self.assertFalse(res.valid)
        self.assertTrue(res.non_visual_violation)

    def test_vlm_out_of_candidate_or_verbal_conf_rejected(self) -> None:
        payload = {
            "selected_herb_id": "H999",
            "vlm_confidence": 0.95,
            "visual_traits": {"part_category": "根及根茎类"},
        }
        res = validate_vlm_output(payload, allowed_candidate_ids=["H001", "H002"])
        self.assertFalse(res.valid)
        self.assertGreaterEqual(len(res.errors), 2)

    def test_concurrency_token_guard(self) -> None:
        tok = ConcurrencyToken(event_id="evt_1", view_version=3, deadline_ms=5000)
        self.assertTrue(tok.can_commit("evt_1", 3, 4500))
        self.assertFalse(tok.can_commit("evt_2", 3, 4500))
        self.assertFalse(tok.can_commit("evt_1", 4, 4500))
        self.assertFalse(tok.can_commit("evt_1", 3, 5001))


class TestMetrics(unittest.TestCase):
    def test_five_metric_groups(self) -> None:
        self.assertAlmostEqual(topk_accuracy(["a", "b"], [["a", "c"], ["c", "b"]], k=1), 0.5)
        self.assertAlmostEqual(topk_accuracy(["a", "b"], [["a", "c"], ["c", "b"]], k=2), 1.0)
        self.assertAlmostEqual(macro_f1(["a", "b", "a"], ["a", "b", "b"]), 2 / 3, places=4)
        self.assertAlmostEqual(
            hierarchical_consistency(["根", "花"], ["细辛", "金银花"], {"细辛": "根", "金银花": "花"}),
            1.0,
        )
        self.assertAlmostEqual(expected_calibration_error([0.9, 0.9], [True, True]), 0.1, places=4)
        self.assertAlmostEqual(brier_score([1.0, 0.0], [True, False]), 0.0)
        self.assertAlmostEqual(risk_coverage_aurc([0.9, 0.8, 0.2], [True, True, False]), 1 / 9, places=4)
        self.assertAlmostEqual(ood_auroc([0.1, 0.2], [0.8, 0.9]), 1.0)

        far = far_with_upper_bound([True] * 800)
        self.assertEqual(far["errors"], 0)
        self.assertLess(far["far_upper_95ci"], 0.005)

        gate_pass = mcnemar_vlm_gate([False] * 10 + [True] * 2, [True] * 10 + [True, False])
        self.assertTrue(gate_pass["gate_passed"])
        self.assertEqual(gate_pass["net_gain"], 9)

        gate_fail = mcnemar_vlm_gate([False] * 2 + [True] * 5, [True] * 2 + [False] * 5)
        self.assertFalse(gate_fail["gate_passed"])

        act = active_id_summary([False, True, False, True], [True, True, True, True], [1, 0, 2, 0])
        self.assertAlmostEqual(act["delta_acc"], 0.5)
        self.assertAlmostEqual(act["avg_turns"], 0.75)


if __name__ == "__main__":
    unittest.main()
