"""Phase 2 integration tests: L3 standardized SQLite KB, L2/V pure-trait VLM guard, L4 R0 triage & fusion."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from herbid.decision.fusion import R0FusionEngine, VisionCandidate
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.schemas.contracts import DecisionState
from herbid.vlm.client import MockVLMClient


class TestPhase2FusionAndTriage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.kb_path = Path(self._tmp.name) / "test_kb.sqlite3"
        self.kb = PharmacopoeiaKB(self.kb_path)
        self.stats = self.kb.seed_all()

    def tearDown(self) -> None:
        self.kb.close()
        self._tmp.cleanup()

    def test_kb_standardized_codes_and_pure_visual_schema(self) -> None:
        self.assertGreaterEqual(self.stats["total_herbs"], 380)
        self.assertGreaterEqual(self.stats["total_confusable_pairs"], 60)

        # Verify zero latin_name and zero non-visual columns/traits
        herb_cols = {r["name"] for r in self.kb.conn.execute("PRAGMA table_info(herbs)").fetchall()}
        self.assertNotIn("latin_name", herb_cols)
        self.assertNotIn("requires_non_visual", herb_cols)

        bad_nv = self.kb.conn.execute(
            "SELECT COUNT(*) FROM herb_traits WHERE trait_key IN ('odor', 'taste', 'texture_feel')"
        ).fetchone()[0]
        self.assertEqual(bad_nv, 0)

        # Verify unified internal coding standard: HB-XX-X-XXX and PAIR-H/N-XXX
        for row in self.kb.conn.execute("SELECT herb_id FROM herbs").fetchall():
            self.assertRegex(row["herb_id"], r"^HB-(0[1-9]|10)-[0-3]-\d{3}$")
        for row in self.kb.conn.execute("SELECT pair_id FROM confusable_pairs").fetchall():
            self.assertRegex(row["pair_id"], r"^PAIR-[HN]-\d{3}$")

        xixin = self.kb.get_herb_by_name("细辛")
        chaihu = self.kb.get_herb_by_name("柴胡")
        fuzi = self.kb.get_herb_by_name("附子")
        self.assertIsNotNone(xixin)
        self.assertIsNotNone(chaihu)
        self.assertIsNotNone(fuzi)
        self.assertTrue(self.kb.has_confusable_pair([xixin.herb_id, chaihu.herb_id]))
        self.assertEqual(fuzi.risk_level, "TOXIC")

    def test_fast_path_skips_vlm_for_confident_non_confusable_herb(self) -> None:
        gouqi = self.kb.get_herb_by_name("枸杞子")
        chaihu = self.kb.get_herb_by_name("柴胡")
        assert gouqi and chaihu
        engine = R0FusionEngine(kb=self.kb, vlm_client=MockVLMClient(), high_conf_min=0.75, margin_min=0.30, ood_dist_max=0.25)
        cands = [
            VisionCandidate(herb_id=gouqi.herb_id, name_zh=gouqi.name_zh, vision_prob=0.95, retrieval_sim=0.96, min_cosine_dist=0.08),
            VisionCandidate(herb_id=chaihu.herb_id, name_zh=chaihu.name_zh, vision_prob=0.03, retrieval_sim=0.02, min_cosine_dist=0.40),
        ]
        res = engine.decide(cands)
        self.assertFalse(res.vlm_called)
        self.assertEqual(res.route, "FAST_PATH_VISION")
        self.assertEqual(res.decision_state, DecisionState.AUTO_SUGGEST)

    def test_slow_path_confusable_pair_triggers_pure_trait_vlm_and_reranks(self) -> None:
        xixin = self.kb.get_herb_by_name("细辛")
        chaihu = self.kb.get_herb_by_name("柴胡")
        assert xixin and chaihu
        xixin_traits = {
            "schema_version": "1.0",
            "visual_traits": {
                "part_category": "根及根茎类",
                "shape": "细长条状",
                "surface_color": ["灰黄色"],
                "surface_texture": ["纵向细纹"],
                "special_structures": ["大量细长根须"],
            },
            "conditional_traits": {"cross_section_visible": False, "scale_calibrated": False, "diameter_mm": None, "length_mm": None},
            "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
        }
        engine = R0FusionEngine(
            kb=self.kb,
            vlm_client=MockVLMClient(preset_payload=xixin_traits),
            high_conf_min=0.75,
            margin_min=0.20,
            ood_dist_max=0.38,
        )
        cands = [
            VisionCandidate(herb_id=chaihu.herb_id, name_zh=chaihu.name_zh, vision_prob=0.52, retrieval_sim=0.52, min_cosine_dist=0.18),
            VisionCandidate(herb_id=xixin.herb_id, name_zh=xixin.name_zh, vision_prob=0.48, retrieval_sim=0.48, min_cosine_dist=0.18),
        ]
        res = engine.decide(cands)
        self.assertTrue(res.vlm_called)
        self.assertEqual(res.route, "SLOW_PATH_VLM_DECISION")
        self.assertEqual(res.candidates[0].herb_id, xixin.herb_id)

    def test_toxic_herb_is_always_hard_blocked(self) -> None:
        fuzi = self.kb.get_herb_by_name("附子")
        assert fuzi
        engine = R0FusionEngine(kb=self.kb, vlm_client=None)
        cands = [
            VisionCandidate(herb_id=fuzi.herb_id, name_zh=fuzi.name_zh, vision_prob=0.99, retrieval_sim=0.98, min_cosine_dist=0.05),
        ]
        res = engine.decide(cands)
        self.assertEqual(res.decision_state, DecisionState.REJECT_TO_PHARMACIST)
        self.assertIn("TOXIC_HARD_BLOCK", res.reason)

    def test_fatal_visual_trait_conflict_triggers_reject(self) -> None:
        shanzha = self.kb.get_herb_by_name("山楂")
        assert shanzha
        wrong_traits = {
            "visual_traits": {
                "part_category": "果实种子类",
                "shape": "颗粒/籽粒状",  # 山楂 fatal conflict: expected 圆形切片/斜切片
                "surface_color": ["紫黑色"],
            },
            "conditional_traits": {"cross_section_visible": False, "scale_calibrated": False},
        }
        engine = R0FusionEngine(kb=self.kb, vlm_client=None)
        cands = [
            VisionCandidate(herb_id=shanzha.herb_id, name_zh=shanzha.name_zh, vision_prob=0.92, retrieval_sim=0.90, min_cosine_dist=0.10),
        ]
        res = engine.decide(cands, force_vlm=True, pre_extracted_traits=wrong_traits)
        self.assertEqual(res.decision_state, DecisionState.REJECT_TO_PHARMACIST)
        self.assertIn("FATAL_TRAIT_CONFLICT", res.reason)

    def test_vlm_timeout_falls_back_gracefully(self) -> None:
        xixin = self.kb.get_herb_by_name("细辛")
        chaihu = self.kb.get_herb_by_name("柴胡")
        assert xixin and chaihu
        engine = R0FusionEngine(kb=self.kb, vlm_client=MockVLMClient(simulate_timeout=True), ood_dist_max=0.38)
        cands = [
            VisionCandidate(herb_id=xixin.herb_id, name_zh=xixin.name_zh, vision_prob=0.55, retrieval_sim=0.58, min_cosine_dist=0.20),
            VisionCandidate(herb_id=chaihu.herb_id, name_zh=chaihu.name_zh, vision_prob=0.45, retrieval_sim=0.50, min_cosine_dist=0.24),
        ]
        res = engine.decide(cands)
        self.assertTrue(res.vlm_called)
        self.assertEqual(res.vlm_fallback_reason, "VLM_TIMEOUT_CIRCUIT_BREAKER")
        self.assertEqual(res.decision_state, DecisionState.REJECT_TO_PHARMACIST)


if __name__ == "__main__":
    unittest.main()
