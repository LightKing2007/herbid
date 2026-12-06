"""Batch hierarchical inference on an unlabeled blind-test folder (e.g. data/图片/公开测试).

Runs the full HerbID pipeline:
  L0 QC -> L1/L2 DINOv2+Retrieval -> Fast-Path Triage -> On-demand Pure-Trait VLM -> L3 KB -> L4 R0 Decision
Exports a clean UTF-8-BOM CSV table directly readable in Excel/Numbers.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from herbid.decision.fusion import R0FusionEngine, VisionCandidate
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier
from herbid.vlm.client import OpenAICompatibleVLMClient


def main() -> None:
    ap = argparse.ArgumentParser(description="Run HerbID hierarchical inference on a blind image folder")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR / "v5_1_dinov3_320_r16_lora_wise70_dinov2_single_image.pkl"))
    ap.add_argument("--folder", default="data/图片/公开测试")
    ap.add_argument("--out-csv", default="experiments/custom10_blind_predictions.csv")
    ap.add_argument("--base-url", default=os.environ.get("HERBID_VLM_BASE_URL", ""))
    ap.add_argument("--model", default=os.environ.get("HERBID_VLM_MODEL", "qwen3.8:27b"))
    ap.add_argument("--api-key", default=os.environ.get("HERBID_VLM_API_KEY", "ollama"))
    ap.add_argument("--no-qc", action="store_true", help="Skip L0 QC blur/exposure reject")
    args = ap.parse_args()

    ident = SingleImageHerbIdentifier(Path(args.bundle))
    kb = PharmacopoeiaKB()
    kb.seed_all()
    vlm = OpenAICompatibleVLMClient(args.base_url, args.api_key, args.model) if args.base_url else None
    engine = R0FusionEngine(
        kb=kb,
        vlm_client=vlm,
        high_conf_min=0.80,
        margin_min=0.45,
        fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
        fast_path_margin_min=ident.thresholds["l4_margin_min"],
        ood_dist_max=ident.thresholds["l4_ood_distance_max"],
    )

    folder = Path(args.folder)
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    img_paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."))

    rows = []
    fast_cnt, slow_cnt, auto_cnt = 0, 0, 0
    for idx, p in enumerate(img_paths, start=1):
        vpred = ident.predict(p, run_qc=not args.no_qc, top_k=5)
        if vpred.decision_state == "RETAKE_IMAGE":
            rows.append({
                "文件名": p.name, "路由通道": "L0_QC_REJECT", "最终状态": "RETAKE_IMAGE",
                "首选饮片": "", "内部编码": "", "综合得分": 0.0, "Top3候选": "",
                "触发VLM": 0, "性状冲突": "", "裁决原因": vpred.reason,
            })
            continue

        vcands = []
        for c in vpred.candidates:
            h = kb.get_herb_by_latin_or_name(c["name"])
            hid = h.herb_id if h else c["name"]
            vcands.append(
                VisionCandidate(
                    herb_id=hid,
                    name_zh=c["name"],
                    vision_prob=float(c["classifier_prob"]),
                    retrieval_sim=float(c["retrieval_prob"]),
                    min_cosine_dist=float(vpred.min_cosine_dist),
                )
            )
        dec = engine.decide(vcands, image_path=p)
        if dec.route == "FAST_PATH_VISION":
            fast_cnt += 1
        elif dec.vlm_called:
            slow_cnt += 1
        if dec.decision_state.value == "AUTO_SUGGEST":
            auto_cnt += 1

        top1 = dec.candidates[0] if dec.candidates else None
        top3_str = " | ".join(f"{c.name_zh}({c.fused_score:.2f})" for c in dec.candidates[:3])
        rows.append({
            "文件名": p.name,
            "路由通道": dec.route,
            "最终状态": dec.decision_state.value,
            "首选饮片": top1.name_zh if top1 else "",
            "内部编码": top1.herb_id if top1 else "",
            "综合得分": top1.fused_score if top1 else 0.0,
            "Top3候选": top3_str,
            "触发VLM": int(dec.vlm_called),
            "性状冲突": "; ".join(top1.conflicts) if top1 else "",
            "裁决原因": dec.reason,
        })
        if idx % 20 == 0 or idx == len(img_paths):
            print(f"[blind] {idx}/{len(img_paths)} done | fast={fast_cnt} slow_vlm={slow_cnt} auto={auto_cnt}", flush=True)

    kb.close()
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} predictions -> {out_path}")


if __name__ == "__main__":
    main()
