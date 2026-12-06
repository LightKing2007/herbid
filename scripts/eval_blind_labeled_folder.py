"""Evaluate HerbID visual + triage pipeline on a labeled blind-test folder (class_name/*.png).

Checks:
1. Class coverage in model bundle & KB (identifies in-distribution vs OOD classes automatically).
2. L0 QC pass/reject stats.
3. Raw Vision Top-1 / Top-5 (all images) and Per-Class breakdown.
4. Full Triage (L0 -> L1/L2 -> L4 R0 without VLM): Auto-Suggest Coverage, Auto-Accept Accuracy, FAR,
   OOD Reject rate, Slow-Path rate, and cosine-distance distribution.
5. Saves metrics.json, predictions.csv (UTF-8-BOM), and error_analysis.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from herbid.decision.fusion import R0FusionEngine, VisionCandidate
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.preprocess.qc import evaluate_image_qc
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier


def _resolve_label(name: str, bundle_classes: set[str], kb: PharmacopoeiaKB) -> Tuple[str, bool, Optional[str]]:
    """Map folder class name to bundle class name if present (exact or via KB canonical name)."""
    if name in bundle_classes:
        return name, True, name
    h = kb.get_herb_by_latin_or_name(name)
    if h is not None:
        if h.name_zh in bundle_classes:
            return h.name_zh, True, h.herb_id
        # Also check aliases if any bundle class maps to same herb_id
        for bc in bundle_classes:
            hb = kb.get_herb_by_latin_or_name(bc)
            if hb is not None and hb.herb_id == h.herb_id:
                return bc, True, h.herb_id
        return h.name_zh, False, h.herb_id
    return name, False, None


def evaluate_folder(bundle_path: Path, folder: Path, out_dir: Path) -> Dict[str, Any]:
    ident = SingleImageHerbIdentifier(bundle_path)
    kb = PharmacopoeiaKB()
    if kb.conn.execute("SELECT COUNT(*) FROM herbs").fetchone()[0] == 0:
        kb.seed_all()

    bundle_classes = set(ident.labels)
    engine = R0FusionEngine(
        kb=kb,
        vlm_client=None,
        high_conf_min=0.80,
        margin_min=0.45,
        fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
        fast_path_margin_min=ident.thresholds["l4_margin_min"],
        ood_dist_max=ident.thresholds["l4_ood_distance_max"],
    )

    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    class_dirs = sorted([d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")])

    class_meta: Dict[str, Dict[str, Any]] = {}
    samples: List[Tuple[str, Path]] = []
    for d in class_dirs:
        cname = d.name
        mapped, in_bundle, hid = _resolve_label(cname, bundle_classes, kb)
        imgs = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")])
        class_meta[cname] = {
            "folder_name": cname,
            "mapped_bundle_class": mapped if in_bundle else None,
            "in_bundle": in_bundle,
            "kb_herb_id": hid,
            "n_images": len(imgs),
        }
        for p in imgs:
            samples.append((cname, p))

    rows: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    per_class_stats: Dict[str, Dict[str, Any]] = {}
    for cname in class_meta:
        per_class_stats[cname] = {
            "in_bundle": class_meta[cname]["in_bundle"],
            "mapped_class": class_meta[cname]["mapped_bundle_class"],
            "n": 0,
            "qc_pass": 0,
            "top1_correct": 0,
            "top5_correct": 0,
            "auto_suggest": 0,
            "auto_correct": 0,
            "auto_error": 0,
            "ood_reject": 0,
            "slow_path": 0,
            "min_dists": [],
            "top1_probs": [],
            "pred_counter": Counter(),
        }

    latencies: List[float] = []
    for idx, (cname, p) in enumerate(samples, start=1):
        meta = class_meta[cname]
        in_bundle = meta["in_bundle"]
        gt_label = meta["mapped_bundle_class"] or cname

        qc = evaluate_image_qc(p)
        vpred = ident.predict(p, run_qc=False, top_k=5)
        latencies.append(vpred.latency_ms)

        cands = vpred.candidates
        top1_name = cands[0]["name"] if cands else ""
        top1_prob = float(cands[0]["fused_prob"]) if cands else 0.0
        top2_prob = float(cands[1]["fused_prob"]) if len(cands) > 1 else 0.0
        margin = top1_prob - top2_prob
        top5_names = [c["name"] for c in cands[:5]]

        top1_ok = bool(in_bundle and top1_name == gt_label)
        top5_ok = bool(in_bundle and gt_label in top5_names)

        # Run L4 R0 triage (without VLM)
        vcands = []
        for c in cands:
            h = kb.get_herb_by_latin_or_name(c["name"])
            vcands.append(
                VisionCandidate(
                    herb_id=h.herb_id if h else c["name"],
                    name_zh=h.name_zh if h else c["name"],
                    vision_prob=float(c["classifier_prob"]),
                    retrieval_sim=float(c["retrieval_prob"]),
                    min_cosine_dist=float(vpred.min_cosine_dist),
                    fused_vision_prob=float(c["fused_prob"]),
                )
            )
        dec = engine.decide(vcands, image_path=p)
        final_state = "RETAKE_IMAGE" if not qc.passed else dec.decision_state.value
        final_route = "L0_QC_REJECT" if not qc.passed else dec.route
        final_reason = f"L0_QC: {','.join(qc.flags)}" if not qc.passed else dec.reason

        st = per_class_stats[cname]
        st["n"] += 1
        if qc.passed:
            st["qc_pass"] += 1
        if top1_ok:
            st["top1_correct"] += 1
        if top5_ok:
            st["top5_correct"] += 1
        if final_state == "AUTO_SUGGEST":
            st["auto_suggest"] += 1
            if top1_ok:
                st["auto_correct"] += 1
            else:
                st["auto_error"] += 1
        if final_route == "OOD_REJECT":
            st["ood_reject"] += 1
        if final_route == "SLOW_PATH_VLM_DECISION":
            st["slow_path"] += 1
        st["min_dists"].append(float(vpred.min_cosine_dist))
        st["top1_probs"].append(top1_prob)
        st["pred_counter"][top1_name] += 1

        row = {
            "true_class": cname,
            "in_bundle": int(in_bundle),
            "filename": p.name,
            "qc_passed": int(qc.passed),
            "qc_blur": round(qc.blur_score, 2),
            "qc_flags": ",".join(qc.flags),
            "top1_pred": top1_name,
            "top1_correct": int(top1_ok),
            "top5_correct": int(top5_ok),
            "top1_fused_prob": round(top1_prob, 4),
            "top1_cls_prob": round(float(cands[0]["classifier_prob"]), 4) if cands else 0.0,
            "top1_ret_prob": round(float(cands[0]["retrieval_prob"]), 4) if cands else 0.0,
            "margin": round(margin, 4),
            "min_cosine_dist": round(float(vpred.min_cosine_dist), 4),
            "route": final_route,
            "decision_state": final_state,
            "reason": final_reason,
            "top5_candidates": " | ".join(f"{c['name']}({c['fused_prob']:.3f})" for c in cands[:5]),
            "latency_ms": round(vpred.latency_ms, 2),
        }
        rows.append(row)
        if not top1_ok:
            error_rows.append(row)

    kb.close()

    # Aggregate overall & ID/OOD splits
    id_classes = [c for c, m in class_meta.items() if m["in_bundle"]]
    ood_classes = [c for c, m in class_meta.items() if not m["in_bundle"]]

    def _agg(cnames: List[str]) -> Dict[str, Any]:
        n = sum(per_class_stats[c]["n"] for c in cnames)
        if n == 0:
            return {"n": 0}
        qc_pass = sum(per_class_stats[c]["qc_pass"] for c in cnames)
        t1 = sum(per_class_stats[c]["top1_correct"] for c in cnames)
        t5 = sum(per_class_stats[c]["top5_correct"] for c in cnames)
        auto = sum(per_class_stats[c]["auto_suggest"] for c in cnames)
        auto_ok = sum(per_class_stats[c]["auto_correct"] for c in cnames)
        auto_err = sum(per_class_stats[c]["auto_error"] for c in cnames)
        ood_rej = sum(per_class_stats[c]["ood_reject"] for c in cnames)
        slow = sum(per_class_stats[c]["slow_path"] for c in cnames)
        dists = [d for c in cnames for d in per_class_stats[c]["min_dists"]]
        return {
            "n": n,
            "qc_pass_rate": round(qc_pass / n, 4),
            "top1_acc": round(t1 / n, 4),
            "top5_acc": round(t5 / n, 4),
            "auto_coverage": round(auto / n, 4),
            "n_auto": auto,
            "auto_correct": auto_ok,
            "auto_errors": auto_err,
            "far_on_auto": round(auto_err / auto, 4) if auto > 0 else 0.0,
            "far_over_all": round(auto_err / n, 4),
            "ood_reject_rate": round(ood_rej / n, 4),
            "slow_path_rate": round(slow / n, 4),
            "mean_min_cosine_dist": round(float(np.mean(dists)), 4),
            "median_min_cosine_dist": round(float(np.median(dists)), 4),
        }

    per_class_summary = {}
    for c, st in per_class_stats.items():
        n = st["n"]
        per_class_summary[c] = {
            "in_bundle": st["in_bundle"],
            "mapped_class": st["mapped_class"],
            "n": n,
            "qc_pass_rate": round(st["qc_pass"] / n, 4) if n else 0.0,
            "top1_acc": round(st["top1_correct"] / n, 4) if n else 0.0,
            "top5_acc": round(st["top5_correct"] / n, 4) if n else 0.0,
            "auto_suggest": st["auto_suggest"],
            "auto_errors": st["auto_error"],
            "ood_reject": st["ood_reject"],
            "slow_path": st["slow_path"],
            "mean_min_cosine_dist": round(float(np.mean(st["min_dists"])), 4) if st["min_dists"] else 0.0,
            "mean_top1_prob": round(float(np.mean(st["top1_probs"])), 4) if st["top1_probs"] else 0.0,
            "top_predictions": st["pred_counter"].most_common(4),
        }

    summary = {
        "bundle": str(bundle_path),
        "backbone": ident.backbone_name,
        "thresholds": ident.thresholds,
        "folder": str(folder),
        "total_images": len(samples),
        "id_classes": id_classes,
        "ood_classes": ood_classes,
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "overall": _agg(list(class_meta.keys())),
        "in_distribution_only": _agg(id_classes),
        "ood_only": _agg(ood_classes),
        "per_class": per_class_summary,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)

    with (out_dir / "error_analysis.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(error_rows[0].keys()) if error_rows else list(rows[0].keys()))
        w.writeheader()
        w.writerows(error_rows)

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate HerbID bundle on a labeled blind-test folder")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR / "v5_1_dinov3_320_r16_lora_wise70_dinov2_single_image.pkl"))
    ap.add_argument("--folder", default="data/benchmarks/selfie_6cls")
    ap.add_argument("--out-dir", default="experiments/20261203_blind_selfie_v4")
    args = ap.parse_args()

    summary = evaluate_folder(Path(args.bundle), Path(args.folder), Path(args.out_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
