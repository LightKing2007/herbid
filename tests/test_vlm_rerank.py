"""Unit tests for local Ollama VLM client and A4 McNemar (b - c) rerank evaluation."""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict, Optional, Sequence
from pathlib import Path

from herbid.vlm.client import BaseVLMClient, VLMCallResult
from herbid.vlm.eval_rerank import evaluate_vlm_rerank_cases
from herbid.schemas.contracts import validate_vlm_output


class _ScriptedVLMClient(BaseVLMClient):
    """Returns scripted responses per call to test b-c accounting and fallback handling."""

    def __init__(self, scripted: Sequence[Dict[str, Any]]) -> None:
        self._scripted = list(scripted)
        self._idx = 0

    def analyze(
        self,
        image_path: Optional[Path],
        candidate_descriptions: Sequence[Dict[str, str]],
        timeout_ms: int = 15000,
        reference_images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> VLMCallResult:
        payload = self._scripted[self._idx]
        self._idx += 1
        allowed = [c["herb_id"] for c in candidate_descriptions]
        val = validate_vlm_output(payload, allowed_candidate_ids=allowed)
        return VLMCallResult(
            ok=val.valid,
            payload=payload,
            validation=val,
            latency_ms=420.0,
            fallback_reason=None if val.valid else "CONTRACT_VIOLATION",
        )


class TestA4VLMRerankGate(unittest.TestCase):
    def test_mcnemar_b_minus_c_and_contract_tracking(self) -> None:
        # 8 cases: vision wrong on 7, right on 1; VLM fixes 7 (b=7) and breaks 0 (c=0) -> passes gate (p < 0.05)
        cases = []
        scripted = []
        for i in range(7):
            cases.append(
                {
                    "rel_path": f"img_{i}.jpg",
                    "y_true": "Lycii Fructus",
                    "vision_top1": "Crataegi Fructus",
                    "top5_names": ["Crataegi Fructus", "Lycii Fructus"],
                    "top5_probs": [0.52, 0.48],
                }
            )
            scripted.append(
                {
                    "schema_version": "1.0",
                    "selected_herb_id": "Lycii Fructus",
                    "visual_traits": {"part_category": "果实种子类"},
                    "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
                }
            )
        # 1 case where VLM illegally guesses odor -> falls back to vision_top1 (which was right!)
        cases.append(
            {
                "rel_path": "img_7.jpg",
                "y_true": "Forsythiae Fructus",
                "vision_top1": "Forsythiae Fructus",
                "top5_names": ["Forsythiae Fructus", "Gardeniae Fructus"],
                "top5_probs": [0.55, 0.45],
            }
        )
        scripted.append(
            {
                "schema_version": "1.0",
                "selected_herb_id": "Gardeniae Fructus",
                "visual_traits": {"part_category": "果实种子类"},
                "non_visual_traits": {"odor": "芳香浓烈"},
            }
        )

        report = evaluate_vlm_rerank_cases(cases, _ScriptedVLMClient(scripted))
        self.assertEqual(report["n_escalated"], 8)
        self.assertEqual(report["mcnemar_gate"]["b_fixed"], 7)
        self.assertEqual(report["mcnemar_gate"]["c_broken"], 0)
        self.assertTrue(report["mcnemar_gate"]["gate_passed"])
        self.assertAlmostEqual(report["schema_pass_rate"], 7 / 8, places=4)
        self.assertAlmostEqual(report["non_visual_guess_rate"], 1 / 8, places=4)


if __name__ == "__main__":
    unittest.main()
