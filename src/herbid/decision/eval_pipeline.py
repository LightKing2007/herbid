"""End-to-end Hierarchical Triage Evaluation: A3 (Vision) -> A4 (R0) -> A5 (R1 ResidualRank/GBDT/MLP).

Implements the true hospital-triage two-stage routing:
- Stage 1 (Fast Path): Vision high-confidence, wide-margin, in-distribution, non-confusable,
  non-toxic samples auto-accept immediately (`vlm_called=False`), preserving A3's speed & 0% FAR.
- Stage 2 (Slow Path): Only ambiguous or confusable samples invoke the pure-trait VLM observer,
  query the L3 pharmacopoeia KB, and pass to the L4 Decision Model (R0 or R1).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from herbid.config import PROJECT_ROOT, load_datasets_config
from herbid.data.splits import load_splits
from herbid.decision.trainable import CandidateFeatures, TrainableDecisionModel, _r0_prior
from herbid.eval.metrics import (
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    macro_f1,
    mcnemar_vlm_gate,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier
from herbid.vlm.client import BaseVLMClient, OpenAICompatibleVLMClient


def _extract_or_load_traits(
    cache_path: Path,
    rel_paths: Sequence[str],
    root_dir: Path,
    vlm_client: Optional[BaseVLMClient],
    timeout_ms: int = 30000,
) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    if vlm_client is None:
        return cache

    updated = False
    missing = [p for p in rel_paths if p not in cache]
    if missing:
        print(f"[vlm_traits] cached={len(rel_paths) - len(missing)}, remaining={len(missing)}", flush=True)
    for idx, rel in enumerate(missing, start=1):
        res = vlm_client.extract_traits(root_dir / rel, timeout_ms=timeout_ms)
        cache[rel] = {
            "ok": res.ok,
            "payload": res.payload,
            "latency_ms": res.latency_ms,
            "fallback_reason": res.fallback_reason,
        }
        updated = True
        if idx % 10 == 0 or idx == len(missing):
            ok_cnt = sum(1 for p in missing[:idx] if cache[p]["ok"])
            print(f"[vlm_traits] {idx}/{len(missing)} extracted | schema_ok={ok_cnt}/{idx}", flush=True)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache


def _build_candidate_groups(
    records: Sequence[Any],
    root_dir: Path,
    ident: SingleImageHerbIdentifier,
    kb: PharmacopoeiaKB,
    traits_cache: Dict[str, Dict[str, Any]],
) -> Tuple[List[List[CandidateFeatures]], List[str]]:
    groups: List[List[CandidateFeatures]] = []
    y_trues: List[str] = []

    for rec in records:
        pred = ident.predict(root_dir / rec.path, run_qc=False, top_k=5)
        cands = pred.candidates
        top1_v = cands[0]["fused_prob"]
        cand_ids = []
        cand_infos = []
        for c in cands:
            h = kb.get_herb_by_latin_or_name(c["name"])
            cand_ids.append(h.herb_id if h else c["name"])
            cand_infos.append(h)
        is_conf = kb.has_confusable_pair(cand_ids[:3])

        cached = traits_cache.get(rec.path)
        vis_traits = (
            cached["payload"].get("visual_traits")
            if (cached and cached.get("ok") and cached.get("payload"))
            else None
        )
        cond_traits = (
            cached["payload"].get("conditional_traits")
            if (cached and cached.get("ok") and cached.get("payload"))
            else None
        )

        group: List[CandidateFeatures] = []
        for c, hid, info in zip(cands, cand_ids, cand_infos):
            ev = (
                kb.score_candidate_evidence(hid, visual_traits=vis_traits, conditional_traits=cond_traits)
                if vis_traits
                else None
            )
            group.append(
                CandidateFeatures(
                    herb_id=hid,
                    name=c["name"],
                    vision_prob=float(c["classifier_prob"]),
                    retrieval_prob=float(c["retrieval_prob"]),
                    vision_gap_to_best=float(top1_v - c["fused_prob"]),
                    min_cosine_dist=float(pred.min_cosine_dist),
                    vlm_trait_match=ev.visual_match_score if ev else 0.5,
                    kb_consistency=ev.knowledge_match_score if ev else 0.5,
                    trait_conflict_count=len(ev.conflicts) if ev else 0,
                    is_confusable_pair=is_conf,
                    fatal_conflict_count=len(ev.fatal_conflicts) if ev else 0,
                    risk_level=info.risk_level if info else "NORMAL",
                )
            )
        groups.append(group)
        y_trues.append(rec.label)
    return groups, y_trues


def _vision_blend(cf: CandidateFeatures) -> float:
    return 0.45 * cf.vision_prob + 0.55 * cf.retrieval_prob


def _is_fast_path_accept(
    group: Sequence[CandidateFeatures],
    fast_thresholds: Optional[Dict[str, float]],
) -> Tuple[bool, List[CandidateFeatures], float]:
    """Hospital-triage Stage 1 gate: confident, wide-margin, in-dist, non-confusable, non-toxic."""
    scored = sorted(group, key=_vision_blend, reverse=True)
    top1 = scored[0]
    top1_v = _vision_blend(top1)
    top2_v = _vision_blend(scored[1]) if len(scored) > 1 else 0.0
    margin = top1_v - top2_v

    if fast_thresholds is None:
        return False, scored, top1_v

    ok = (
        top1.risk_level != "TOXIC"
        and not top1.is_confusable_pair
        and top1_v >= fast_thresholds["l4_high_conf_min"]
        and margin >= fast_thresholds["l4_margin_min"]
        and top1.min_cosine_dist <= fast_thresholds["l4_ood_distance_max"]
    )
    return ok, scored, top1_v


def evaluate_r0_vs_r1(
    val_groups: Sequence[Sequence[CandidateFeatures]],
    val_y: Sequence[str],
    test_groups: Sequence[Sequence[CandidateFeatures]],
    test_y: Sequence[str],
    fast_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compare A3 (Pure Vision) vs A4 (Hierarchical R0) vs A5 (Hierarchical R1: ResidualRank/GBDT/MLP)."""
    a3_topk, a3_pred, a3_conf, a3_auto_ok = [], [], [], []
    for g, yt in zip(test_groups, test_y):
        fast_ok, scored, top1_v = _is_fast_path_accept(g, fast_thresholds)
        a3_topk.append([c.name for c in scored[:5]])
        a3_pred.append(scored[0].name)
        a3_conf.append(top1_v)
        if fast_ok:
            a3_auto_ok.append(scored[0].name == yt)

    # A4: Hierarchical R0 (Fast Path Vision -> Slow Path Pure-Trait VLM + KB + R0)
    a4_topk, a4_pred, a4_conf = [], [], []
    a4_fast_ok_list: List[bool] = []
    a4_slow_ok_list: List[bool] = []
    a4_vlm_triggered = 0
    a4_case_rows: List[Dict[str, Any]] = []

    for idx, (g, yt) in enumerate(zip(test_groups, test_y)):
        fast_ok, vis_scored, top1_v = _is_fast_path_accept(g, fast_thresholds)
        if fast_ok:
            pred_name = vis_scored[0].name
            a4_topk.append([c.name for c in vis_scored[:5]])
            a4_pred.append(pred_name)
            a4_conf.append(top1_v)
            a4_fast_ok_list.append(pred_name == yt)
            a4_case_rows.append(
                {
                    "idx": idx,
                    "y_true": yt,
                    "a3_pred": a3_pred[idx],
                    "a4_pred": pred_name,
                    "route": "FAST_PATH_VISION",
                    "outcome": "SAME",
                    "a4_score": round(top1_v, 4),
                    "a4_margin": round(top1_v - (_vision_blend(vis_scored[1]) if len(vis_scored) > 1 else 0.0), 4),
                    "vlm_trait_match": -1.0,
                    "conflicts": 0,
                    "fatal_conflicts": 0,
                    "auto_accept": 1,
                }
            )
            continue

        a4_vlm_triggered += 1
        scored = sorted(g, key=_r0_prior, reverse=True)
        top1_s = _r0_prior(scored[0])
        top2_s = _r0_prior(scored[1]) if len(scored) > 1 else 0.0
        a4_topk.append([c.name for c in scored[:5]])
        a4_pred.append(scored[0].name)
        a4_conf.append(top1_s)

        # Conservative slow-path auto-accept: zero fatal conflicts, high R0 score & wide margin
        is_slow_auto = (
            scored[0].risk_level != "TOXIC"
            and scored[0].fatal_conflict_count == 0
            and top1_s >= 0.80
            and (top1_s - top2_s) >= 0.45
            and scored[0].min_cosine_dist <= (fast_thresholds["l4_ood_distance_max"] if fast_thresholds else 0.20)
        )
        if is_slow_auto:
            a4_slow_ok_list.append(scored[0].name == yt)

        p3_ok = a3_pred[idx] == yt
        p4_ok = scored[0].name == yt
        outcome = "FIXED_B" if (not p3_ok and p4_ok) else ("BROKEN_C" if (p3_ok and not p4_ok) else "SAME")
        a4_case_rows.append(
            {
                "idx": idx,
                "y_true": yt,
                "a3_pred": a3_pred[idx],
                "a4_pred": scored[0].name,
                "route": "SLOW_PATH_VLM_DECISION",
                "outcome": outcome,
                "a4_score": round(top1_s, 4),
                "a4_margin": round(top1_s - top2_s, 4),
                "vlm_trait_match": round(scored[0].vlm_trait_match, 4),
                "conflicts": scored[0].trait_conflict_count,
                "fatal_conflicts": scored[0].fatal_conflict_count,
                "auto_accept": int(is_slow_auto),
            }
        )

    a3_ok = [p == y for p, y in zip(a3_pred, test_y)]
    a4_ok = [p == y for p, y in zip(a4_pred, test_y)]
    a4_all_auto = a4_fast_ok_list + a4_slow_ok_list

    def _eval_trainable(model_type: str) -> Tuple[Dict[str, Any], TrainableDecisionModel]:
        m = TrainableDecisionModel(model_type=model_type, c_reg=0.25, l2_reg=2.5, domain_shift_aug=True)
        fit_info = m.fit(val_groups, val_y, target_val_far=0.01)
        topk, pred, conf = [], [], []
        fast_auto_ok, slow_auto_ok = [], []
        vlm_triggered = 0

        for g, yt in zip(test_groups, test_y):
            fast_ok, vis_scored, top1_v = _is_fast_path_accept(g, fast_thresholds)
            if fast_ok:
                topk.append([c.name for c in vis_scored[:5]])
                pred.append(vis_scored[0].name)
                conf.append(top1_v)
                fast_auto_ok.append(vis_scored[0].name == yt)
                continue

            vlm_triggered += 1
            ranked, state, _ = m.score_group(g)
            topk.append([r["name"] for r in ranked[:5]])
            pred.append(ranked[0]["name"])
            conf.append(float(ranked[0]["decision_prob"]))
            if state == "AUTO_SUGGEST":
                slow_auto_ok.append(ranked[0]["name"] == yt)

        ok_flags = [p == y for p, y in zip(pred, test_y)]
        all_auto = fast_auto_ok + slow_auto_ok
        n_total = max(1, len(test_y))
        return (
            {
                "top1_acc": round(topk_accuracy(test_y, topk, k=1), 4),
                "top5_acc": round(topk_accuracy(test_y, topk, k=5), 4),
                "macro_f1": round(macro_f1(test_y, pred), 4),
                "ece": round(expected_calibration_error(conf, ok_flags), 4),
                "brier": round(brier_score(conf, ok_flags), 4),
                "aurc": round(risk_coverage_aurc(conf, ok_flags), 4),
                "vlm_trigger_rate": round(vlm_triggered / n_total, 4),
                "fast_path_coverage": round(len(fast_auto_ok) / n_total, 4),
                "slow_path_auto_coverage": round(len(slow_auto_ok) / n_total, 4),
                "auto_coverage": round(len(all_auto) / n_total, 4),
                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(all_auto).items()},
                "mcnemar_vs_A3": mcnemar_vlm_gate(a3_ok, ok_flags),
                "learned_model": fit_info,
            },
            m,
        )

    resrank_res, resrank_model = _eval_trainable("residual_rank")
    gbdt_res, gbdt_model = _eval_trainable("gbdt")
    mlp_res, mlp_model = _eval_trainable("mlp")
    n_total = max(1, len(test_y))

    return {
        "A3_pure_vision": {
            "top1_acc": round(topk_accuracy(test_y, a3_topk, k=1), 4),
            "top5_acc": round(topk_accuracy(test_y, a3_topk, k=5), 4),
            "macro_f1": round(macro_f1(test_y, a3_pred), 4),
            "aurc": round(risk_coverage_aurc(a3_conf, a3_ok), 4),
            "auto_coverage": round(len(a3_auto_ok) / n_total, 4),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(a3_auto_ok).items()},
        },
        "A4_r0_vlm_traits_fusion": {
            "top1_acc": round(topk_accuracy(test_y, a4_topk, k=1), 4),
            "top5_acc": round(topk_accuracy(test_y, a4_topk, k=5), 4),
            "macro_f1": round(macro_f1(test_y, a4_pred), 4),
            "aurc": round(risk_coverage_aurc(a4_conf, a4_ok), 4),
            "vlm_trigger_rate": round(a4_vlm_triggered / n_total, 4),
            "fast_path_coverage": round(len(a4_fast_ok_list) / n_total, 4),
            "slow_path_auto_coverage": round(len(a4_slow_ok_list) / n_total, 4),
            "auto_coverage": round(len(a4_all_auto) / n_total, 4),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(a4_all_auto).items()},
            "mcnemar_vs_A3": mcnemar_vlm_gate(a3_ok, a4_ok),
        },
        "A5_r1_residual_rank_decision_model": resrank_res,
        "A5_r1_gbdt_decision_model": gbdt_res,
        "A5_r1_mlp_decision_model": mlp_res,
        "_a4_case_rows": a4_case_rows,
        "_models": {"residual_rank": resrank_model, "gbdt": gbdt_model, "mlp": mlp_model},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="HerbID Hierarchical A3 -> A4(R0) -> A5(R1) Evaluation Pipeline")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR / "nbtcm_dinov2_single_image.pkl"))
    ap.add_argument("--dataset", choices=["nbtcm", "chm100", "zenodo56", "chm315", "custom10", "unified_all"], default="nbtcm")
    ap.add_argument("--base-url", default=os.environ.get("HERBID_VLM_BASE_URL", ""))
    ap.add_argument("--model", default=os.environ.get("HERBID_VLM_MODEL", "qwen3.8:27b"))
    ap.add_argument("--api-key", default=os.environ.get("HERBID_VLM_API_KEY", "ollama"))
    ap.add_argument("--max-val", type=int, default=100, help="Val samples used to extract traits & train R1")
    ap.add_argument("--max-test", type=int, default=400, help="Test samples evaluated (0 = all)")
    ap.add_argument("--timeout-ms", type=int, default=45000)
    ap.add_argument(
        "--all-test-vlm",
        action="store_true",
        help="Extract VLM traits for all test images instead of only slow-path images",
    )
    args = ap.parse_args()

    meta = load_datasets_config()[args.dataset]
    root_dir = PROJECT_ROOT / meta["root_dir"]
    records = load_splits(
        PROJECT_ROOT / meta["splits_csv"],
        path_col=meta["path_col"],
        label_col=meta["label_col"],
        split_col=meta["split_col"],
        group_col=meta.get("group_col"),
        part_col=meta.get("part_col"),
        domain_col=meta.get("domain_col"),
    )
    import random

    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    random.Random(42).shuffle(val_recs)
    random.Random(42).shuffle(test_recs)
    if args.max_val > 0:
        val_recs = val_recs[: args.max_val]
    if args.max_test > 0:
        test_recs = test_recs[: args.max_test]

    ident = SingleImageHerbIdentifier(Path(args.bundle))
    kb = PharmacopoeiaKB()
    kb.seed_all()

    # Pre-screen test images with vision Fast Path so Ollama VLM only runs on slow-path images!
    vlm_client = OpenAICompatibleVLMClient(args.base_url, args.api_key, args.model) if args.base_url else None
    safe_model = args.model.replace(":", "_").replace("/", "_")
    cache_path = PROJECT_ROOT / "experiments" / f"vlm_traits_cache_{args.dataset}_{safe_model}.json"

    if args.all_test_vlm or vlm_client is None:
        target_vlm_paths = [r.path for r in val_recs] + [r.path for r in test_recs]
    else:
        pre_groups, _ = _build_candidate_groups(test_recs, root_dir, ident, kb, traits_cache={})
        slow_test_paths = [
            rec.path
            for rec, grp in zip(test_recs, pre_groups)
            if not _is_fast_path_accept(grp, ident.thresholds)[0]
        ]
        print(
            f"[triage/{args.dataset}] Fast-path skipped VLM on {len(test_recs) - len(slow_test_paths)}/{len(test_recs)} "
            f"test images; Slow-path VLM needed on {len(slow_test_paths)} test + {len(val_recs)} val images.",
            flush=True,
        )
        target_vlm_paths = [r.path for r in val_recs] + slow_test_paths

    traits_cache = _extract_or_load_traits(cache_path, target_vlm_paths, root_dir, vlm_client, timeout_ms=args.timeout_ms)

    val_groups, val_y = _build_candidate_groups(val_recs, root_dir, ident, kb, traits_cache)
    test_groups, test_y = _build_candidate_groups(test_recs, root_dir, ident, kb, traits_cache)
    kb.close()

    report = evaluate_r0_vs_r1(val_groups, val_y, test_groups, test_y, fast_thresholds=ident.thresholds)
    case_rows = report.pop("_a4_case_rows", [])
    trained_models = report.pop("_models", {})
    for mname, mobj in trained_models.items():
        mobj.save(DEFAULT_BUNDLE_DIR / f"{args.dataset}_l4_decision_{mname}.pkl")
    for row, rec in zip(case_rows, test_recs):
        row["path"] = rec.path

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_A5_decision_model_{args.dataset}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if case_rows:
        with (exp_dir / "a4_cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "idx",
                    "path",
                    "y_true",
                    "a3_pred",
                    "a4_pred",
                    "route",
                    "outcome",
                    "a4_score",
                    "a4_margin",
                    "vlm_trait_match",
                    "conflicts",
                    "fatal_conflicts",
                    "auto_accept",
                ],
            )
            w.writeheader()
            w.writerows(case_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
