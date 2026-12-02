"""Tests for pure-trait VLM observer, NB-TCM 20-class KB traits, and nonlinear GBDT/MLP L4 Decision Models."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from herbid.decision.eval_pipeline import evaluate_r0_vs_r1
from herbid.decision.trainable import CandidateFeatures, TrainableDecisionModel
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.vlm.client import MockVLMClient


class TestPureTraitVLMAndTrainableL4(unittest.TestCase):
    def test_pure_trait_vlm_no_herb_name_and_zero_non_visual_guess(self) -> None:
        res = MockVLMClient().extract_traits(image_path=None)
        self.assertTrue(res.ok, res.fallback_reason)
        self.assertIsNotNone(res.payload)
        self.assertNotIn("selected_herb_id", res.payload)
        self.assertIsNone(res.payload["non_visual_traits"]["odor"])

    def test_kb_seeds_all_20_nbtcm_herbs_with_visual_traits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kb = PharmacopoeiaKB(Path(td) / "kb.sqlite3")
            kb.seed_core40()
            stats = kb.seed_nbtcm20()
            self.assertGreaterEqual(stats["total_traits"], 1800)

            shanzha = kb.get_herb_by_latin_or_name("Crataegi Fructus")
            self.assertIsNotNone(shanzha)
            self.assertRegex(shanzha.herb_id, r"^HB-02-[0-3]-\d{3}$")
            ev_match = kb.score_candidate_evidence(
                shanzha.herb_id,
                visual_traits={"part_category": "果实种子类", "shape": "圆形切片", "cut_type": "薄片", "surface_color": ["红棕色"]},
            )
            ev_wrong = kb.score_candidate_evidence(
                shanzha.herb_id,
                visual_traits={"part_category": "果实种子类", "shape": "颗粒/籽粒状", "surface_color": ["紫黑色"]},
            )
            self.assertGreater(ev_match.visual_match_score, ev_wrong.visual_match_score)
            self.assertGreaterEqual(len(ev_wrong.fatal_conflicts), 1)
            kb.close()

    def test_trainable_l4_decision_model_learns_trait_signal_and_beats_vision_tie(self) -> None:
        def make_groups(n: int):
            groups, ys = [], []
            for i in range(n):
                if i % 2 == 0:
                    groups.append(
                        [
                            CandidateFeatures("NB01", "A", 0.48, 0.49, 0.03, 0.12, 0.95, 0.95, 0, True),
                            CandidateFeatures("NB02", "B", 0.52, 0.51, 0.00, 0.12, 0.25, 0.25, 1, True),
                        ]
                    )
                    ys.append("A")
                else:
                    groups.append(
                        [
                            CandidateFeatures("NB01", "A", 0.90, 0.92, 0.00, 0.08, 0.95, 0.95, 0, False),
                            CandidateFeatures("NB02", "B", 0.10, 0.08, 0.82, 0.08, 0.20, 0.20, 1, False),
                        ]
                    )
                    ys.append("A")
            return groups, ys

        val_g, val_y = make_groups(40)
        test_g, test_y = make_groups(20)
        report = evaluate_r0_vs_r1(val_g, val_y, test_g, test_y)

        self.assertAlmostEqual(report["A3_pure_vision"]["top1_acc"], 0.5)
        self.assertEqual(report["A5_r1_residual_rank_decision_model"]["top1_acc"], 1.0)
        self.assertEqual(report["A5_r1_gbdt_decision_model"]["top1_acc"], 1.0)
        self.assertEqual(report["A5_r1_mlp_decision_model"]["top1_acc"], 1.0)
        self.assertTrue(report["A5_r1_residual_rank_decision_model"]["mcnemar_vs_A3"]["gate_passed"])

        with tempfile.TemporaryDirectory() as td:
            for mtype in ("residual_rank", "gbdt", "mlp"):
                m = TrainableDecisionModel(model_type=mtype)
                m.fit(val_g, val_y)
                p = Path(td) / f"l4_{mtype}.pkl"
                m.save(p)
                m2 = TrainableDecisionModel.load(p)
                ranked, state, _ = m2.score_group(test_g[1])
                self.assertEqual(ranked[0]["name"], "A")
                self.assertIn(state, {"AUTO_SUGGEST", "REJECT_TO_PHARMACIST"})

    def test_residual_rank_respects_monotonicity_bounds(self) -> None:
        m = TrainableDecisionModel(model_type="residual_rank", domain_shift_aug=False)
        # Clean web val where vision alone is 100% right and traits are noisy
        groups = [
            [
                CandidateFeatures("NB01", "A", 0.95, 0.95, 0.0, 0.05, 0.5, 0.4, 1, False),
                CandidateFeatures("NB02", "B", 0.05, 0.05, 0.90, 0.05, 1.0, 1.0, 0, False),
            ]
            for _ in range(12)
        ]
        info = m.fit(groups, ["A"] * 12)
        w = info["residual_weights"]
        self.assertGreaterEqual(w["vlm_trait_match"], 0.0)
        self.assertGreaterEqual(w["kb_consistency"], 0.0)
        self.assertLessEqual(w["soft_conflict_count"], 0.0)
        self.assertLessEqual(w["fatal_conflict_count"], 0.0)

    def test_kb_seeds_all_100_chm100_herbs_with_valid_vocab(self) -> None:
        from herbid.config import load_traits_vocab
        from herbid.knowledge.chm100_traits import CHM100_META, CHM100_VISUAL_TRAITS

        vocab = load_traits_vocab()["visual_traits"]
        self.assertEqual(len(CHM100_META), 100)
        self.assertEqual(len(CHM100_VISUAL_TRAITS), 100)
        for name_zh, rules in CHM100_VISUAL_TRAITS.items():
            self.assertGreaterEqual(len(rules), 3, f"{name_zh} has too few visual rules")
            for trait_key, vals, _w, _is_vis, _fatal in rules:
                self.assertIn(trait_key, vocab, f"{name_zh}: unknown trait_key {trait_key}")
                allowed = set(vocab[trait_key]["values"])
                for v in vals:
                    self.assertIn(v, allowed, f"{name_zh}.{trait_key}: invalid enum {v!r}")

        with tempfile.TemporaryDirectory() as td:
            kb = PharmacopoeiaKB(Path(td) / "kb100.sqlite3")
            stats = kb.seed_chm100()
            self.assertGreaterEqual(stats["total_traits"], 1800)
            self.assertGreaterEqual(stats["total_confusable_pairs"], 60)
            # Check a CHM-100 confusable pair: 葛根 vs 粉葛
            gegen = kb.get_herb_by_name("葛根")
            fenge = kb.get_herb_by_name("粉葛")
            self.assertIsNotNone(gegen)
            self.assertIsNotNone(fenge)
            self.assertTrue(kb.has_confusable_pair([gegen.herb_id, fenge.herb_id]))
            kb.close()

    def test_kb_seed_all_covers_all_four_datasets_and_valid_vocab(self) -> None:
        import csv
        from herbid.config import PROJECT_ROOT, load_traits_vocab
        from herbid.knowledge.pharmacopoeia_all import PHARMACOPOEIA_EXTENDED_HERBS
        from herbid.knowledge.pharmacopoeia_chp600 import PHARMACOPOEIA_CHP600_ADDITIONS

        tv = load_traits_vocab()
        vis_vocab = {**tv["visual_traits"], **tv["conditional_traits"]}
        for src_dict in (PHARMACOPOEIA_EXTENDED_HERBS, PHARMACOPOEIA_CHP600_ADDITIONS):
            for name_zh, (part_zh, risk, _proc, traits) in src_dict.items():
                self.assertIn(part_zh, set(tv["visual_traits"]["part_category"]["values"]), name_zh)
                self.assertIn(risk, {"NORMAL", "HIGH", "TOXIC"}, name_zh)
                for k, vals in traits.items():
                    self.assertIn(k, vis_vocab, f"{name_zh}: unknown trait {k}")
                    allowed = set(vis_vocab[k]["values"])
                    for v in vals:
                        self.assertIn(v, allowed, f"{name_zh}.{k}: invalid enum {v!r}")

        with tempfile.TemporaryDirectory() as td:
            kb = PharmacopoeiaKB(Path(td) / "kb_all.sqlite3")
            stats = kb.seed_all()
            self.assertGreaterEqual(stats["total_herbs"], 580)
            self.assertGreaterEqual(stats["total_traits"], 2800)
            self.assertGreaterEqual(stats["total_confusable_pairs"], 100)
            self.assertGreaterEqual(stats["toxic_herbs"], 40)

            # Verify 100% coverage of all 4 local datasets
            for rel, col in [
                ("data/chm315/splits.csv", "class"),
                ("data/chm100/class_map.csv", "name_zh"),
                ("data/zenodo_decoction/splits.csv", "class"),
                ("data/nbtcm/splits.csv", "class"),
            ]:
                p = PROJECT_ROOT / rel
                if p.is_file():
                    with p.open(encoding="utf-8-sig") as f:
                        names = {r[col].strip() for r in csv.DictReader(f) if r.get(col)}
                    missing = [n for n in sorted(names) if kb.get_herb_by_latin_or_name(n) is None]
                    self.assertEqual(missing, [], f"Missing from KB for {rel}: {missing}")

            # Verify toxic herbs are hard-flagged TOXIC
            for toxic_name in ("附子", "黑顺片", "制川乌", "制草乌", "半夏", "姜半夏", "制天南星", "巴豆", "雷公藤"):
                info = kb.get_herb_by_name(toxic_name)
                self.assertIsNotNone(info, toxic_name)
                self.assertEqual(info.risk_level, "TOXIC", toxic_name)
            kb.close()


if __name__ == "__main__":
    unittest.main()
