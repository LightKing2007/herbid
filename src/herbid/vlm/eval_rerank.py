"""A4 Ablation & McNemar (b - c) Gate Runner: on-demand local VLM reranking over uncertain images."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from herbid.config import PROJECT_ROOT, load_datasets_config
from herbid.data.splits import load_splits
from herbid.eval.metrics import mcnemar_vlm_gate
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier
from herbid.vlm.client import BaseVLMClient, OpenAICompatibleVLMClient

# Friendly Chinese names for NB-TCM-CHM 20 Latin labels so Qwen-VL leverages Chinese TCM knowledge
LATIN_TO_ZH: Dict[str, str] = {
    "Alpiniae Katsumadai Semen": "草豆蔻",
    "Amomi Fructus": "砂仁",
    "Amomi Fructus Rotundus": "豆蔻(白蔻)",
    "Armeniacae Semen Amarum": "苦杏仁",
    "Chaenomelis Fructus": "木瓜",
    "Corni Fructus": "山茱萸",
    "Crataegi Fructus": "山楂",
    "Foeniculi Fructus": "小茴香",
    "Forsythiae Fructus": "连翘",
    "Gardeniae Fructus": "栀子",
    "Kochiae Fructus": "地肤子",
    "Lycii Fructus": "枸杞子",
    "Mume Fructus": "乌梅",
    "Persicae Semen": "桃仁",
    "Psoraleae Fructus": "补骨脂",
    "Rosae Laevigatae Frucyus": "金樱子",
    "Rubi Fructus": "覆盆子",
    "Schisandrae Chinensis Fructus": "五味子",
    "Toosendan Fructus": "川楝子",
    "Trichosanthis Pericarpoium": "瓜蒌皮",
}


def evaluate_vlm_rerank_cases(
    cases: Sequence[Dict[str, Any]],
    vlm_client: BaseVLMClient,
    timeout_ms: int = 15000,
    override_margin_max: float = 0.25,
) -> Dict[str, Any]:
    """Run visual-reference VLM + L4 margin-gated fusion over escalated cases (no blind VLM override)."""
    prev_correct: List[bool] = []
    vlm_correct: List[bool] = []
    latencies: List[float] = []
    schema_ok = 0
    non_visual_violations = 0
    conflict_flagged = 0
    detailed_rows: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        y_true = case["y_true"]
        vision_top1 = case["vision_top1"]
        cand_names: List[str] = case["top5_names"]
        cand_probs: List[float] = case["top5_probs"]
        vision_margin = (cand_probs[0] - cand_probs[1]) if len(cand_probs) > 1 else 1.0
        cand_descs = [
            {
                "herb_id": name,
                "name_zh": LATIN_TO_ZH.get(name, name),
                "hint": f"(视觉初判得分 {prob:.2f})",
            }
            for name, prob in zip(cand_names, cand_probs)
        ]

        res = vlm_client.analyze(
            image_path=case.get("image_path"),
            candidate_descriptions=cand_descs,
            timeout_ms=timeout_ms,
            reference_images=case.get("reference_images"),
        )
        latencies.append(res.latency_ms)

        if res.validation and res.validation.non_visual_violation:
            non_visual_violations += 1

        if res.ok and res.payload is not None:
            schema_ok += 1
            sel = res.payload.get("selected_herb_id")
            if not sel or sel == "NONE" or sel == vision_top1:
                final_pred = vision_top1
                status = "OK_AGREE" if sel == vision_top1 else "OK_NONE"
            elif vision_margin <= override_margin_max:
                # L4 decision rule: only allow VLM to flip when top1 vs top2 are genuinely close
                final_pred = sel
                status = "OK_FLIP_LOW_MARGIN"
            else:
                # High vision margin + VLM disagrees -> keep vision top1 and flag conflict for pharmacist
                final_pred = vision_top1
                conflict_flagged += 1
                status = "CONFLICT_GUARDED"
        else:
            final_pred = vision_top1
            status = res.fallback_reason or "FALLBACK"

        p_ok = vision_top1 == y_true
        v_ok = final_pred == y_true
        prev_correct.append(p_ok)
        vlm_correct.append(v_ok)

        outcome = "FIXED_B" if (not p_ok and v_ok) else ("BROKEN_C" if (p_ok and not v_ok) else "SAME")
        detailed_rows.append(
            {
                "path": case.get("rel_path", ""),
                "y_true": y_true,
                "vision_top1": vision_top1,
                "vlm_pred": final_pred,
                "outcome": outcome,
                "status": status,
                "latency_ms": res.latency_ms,
            }
        )
        if idx % 10 == 0 or idx == len(cases):
            b_so_far = sum(1 for r in detailed_rows if r["outcome"] == "FIXED_B")
            c_so_far = sum(1 for r in detailed_rows if r["outcome"] == "BROKEN_C")
            print(
                f"[A4_vlm] {idx}/{len(cases)} done | fixed(b)={b_so_far} broken(c)={c_so_far} "
                f"net={b_so_far - c_so_far} avg_ms={sum(latencies)/len(latencies):.0f}",
                flush=True,
            )

    n = len(cases)
    gate = mcnemar_vlm_gate(prev_correct, vlm_correct, alpha=0.05)
    return {
        "n_escalated": n,
        "escalated_acc_before": round(sum(prev_correct) / max(1, n), 4),
        "escalated_acc_after": round(sum(vlm_correct) / max(1, n), 4),
        "mcnemar_gate": gate,
        "schema_pass_rate": round(schema_ok / max(1, n), 4),
        "non_visual_guess_rate": round(non_visual_violations / max(1, n), 4),
        "avg_vlm_latency_ms": round(sum(latencies) / max(1, n), 1),
        "rows": detailed_rows,
    }


def run_a4_on_bundle(
    bundle_path: Path,
    base_url: str,
    model_name: str = "qwen2.5vl:7b",
    api_key: str = "ollama",
    dataset_name: str = "nbtcm",
    max_escalate: Optional[int] = None,
    timeout_ms: int = 15000,
) -> Dict[str, Any]:
    """Run single-image identifier on test split, then escalate non-auto images to local VLM."""
    meta = load_datasets_config()[dataset_name]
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
    test_recs = [r for r in records if r.split == "test"]
    ident = SingleImageHerbIdentifier(bundle_path)

    auto_total = 0
    auto_correct = 0
    escalated_cases: List[Dict[str, Any]] = []

    for rec in test_recs:
        img_path = root_dir / rec.path
        pred = ident.predict(img_path, run_qc=False, top_k=5)
        top1 = pred.candidates[0]["name"]
        if pred.decision_state == "AUTO_SUGGEST":
            auto_total += 1
            if top1 == rec.label:
                auto_correct += 1
        else:
            # Attach nearest train-only reference photo for Top-1 and Top-2 candidates
            ref_imgs: List[Dict[str, Any]] = []
            for cname in [c["name"] for c in pred.candidates[:2]]:
                matched = [r for r in pred.nearest_references if r["label"] == cname]
                if matched:
                    ref_rel = matched[0]["rel_path"]
                else:
                    # Fallback: first train image of that class from bundle (strictly train split)
                    c_idx = ident.labels.index(cname)
                    pos_list = [i for i, y in enumerate(ident.train_y) if int(y) == c_idx]
                    ref_rel = ident.train_paths[pos_list[0]] if pos_list else None
                if ref_rel:
                    ref_imgs.append(
                        {
                            "label": LATIN_TO_ZH.get(cname, cname),
                            "path": ident.dataset_root / ref_rel,
                        }
                    )
            escalated_cases.append(
                {
                    "rel_path": rec.path,
                    "image_path": img_path,
                    "y_true": rec.label,
                    "vision_top1": top1,
                    "top5_names": [c["name"] for c in pred.candidates],
                    "top5_probs": [c["fused_prob"] for c in pred.candidates],
                    "reference_images": ref_imgs,
                }
            )

    print(
        f"[A4_vlm/{dataset_name}] test={len(test_recs)} | auto_accept={auto_total} (acc={auto_correct/max(1,auto_total):.4f}) "
        f"| escalated={len(escalated_cases)}",
        flush=True,
    )

    if max_escalate is not None and max_escalate > 0:
        import random

        rng = random.Random(42)
        rng.shuffle(escalated_cases)
        escalated_cases = escalated_cases[:max_escalate]

    client = OpenAICompatibleVLMClient(base_url=base_url, api_key=api_key, model=model_name)
    vlm_report = evaluate_vlm_rerank_cases(escalated_cases, client, timeout_ms=timeout_ms)

    eval_total = auto_total + vlm_report["n_escalated"]
    esc_before_ok = round(vlm_report["escalated_acc_before"] * vlm_report["n_escalated"])
    esc_after_ok = round(vlm_report["escalated_acc_after"] * vlm_report["n_escalated"])

    summary = {
        "dataset": dataset_name,
        "vlm_model": model_name,
        "total_evaluated": eval_total,
        "auto_accepted": auto_total,
        "auto_correct": auto_correct,
        "overall_top1_before_vlm": round((auto_correct + esc_before_ok) / max(1, eval_total), 4),
        "overall_top1_after_vlm": round((auto_correct + esc_after_ok) / max(1, eval_total), 4),
        **{k: v for k, v in vlm_report.items() if k != "rows"},
    }

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_A4_vlm_rerank_{dataset_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (exp_dir / "vlm_cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "y_true", "vision_top1", "vlm_pred", "outcome", "status", "latency_ms"])
        w.writeheader()
        w.writerows(vlm_report["rows"])

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="HerbID A4 Local Free VLM Rerank & McNemar (b - c) Evaluation")
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE_DIR / "nbtcm_dinov2_single_image.pkl"))
    ap.add_argument("--dataset", choices=["nbtcm", "chm100", "zenodo56", "chm315"], default="nbtcm")
    ap.add_argument("--base-url", default=os.environ.get("HERBID_VLM_BASE_URL", ""), required=False)
    ap.add_argument("--model", default=os.environ.get("HERBID_VLM_MODEL", "qwen2.5vl:7b"))
    ap.add_argument("--api-key", default=os.environ.get("HERBID_VLM_API_KEY", "ollama"))
    ap.add_argument("--max-escalate", type=int, default=None, help="Limit escalated images for quick smoke test")
    ap.add_argument("--timeout-ms", type=int, default=15000)
    args = ap.parse_args()

    if not args.base_url:
        raise ValueError("Please pass --base-url (or set HERBID_VLM_BASE_URL) pointing to your local Ollama /v1 endpoint.")

    res = run_a4_on_bundle(
        bundle_path=Path(args.bundle),
        base_url=args.base_url,
        model_name=args.model,
        api_key=args.api_key,
        dataset_name=args.dataset,
        max_escalate=args.max_escalate,
        timeout_ms=args.timeout_ms,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
