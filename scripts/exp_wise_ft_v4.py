"""Zero-training WiSE-FT weight-space interpolation & V3-V4 ensemble experiment on selfie (160) + NB-TCM (400) + unified_all test (18,556).

Tests:
1. Backbone Weight-Space Interpolation (WiSE-FT, 0ms extra latency):
   W(lambda) = (1 - lambda) * W_base + lambda * W_lora_merged, lambda in {0.50, 0.65, 0.80, 1.00}
   evaluated directly with V4 head + V4 retrieval index (no re-encoding of 144k train set).
2. V3 <-> V4 Probability Ensemble (for reference & full unified_all 18,556 test check):
   p(lambda) = (1 - lambda) * p_v3 + lambda * p_v4, lambda in {0.0, 0.50, 0.65, 0.80, 1.00}.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from herbid.config import PROJECT_ROOT, load_datasets_config
from herbid.data.splits import load_splits
from herbid.decision.calibration import TemperatureScaler, calibrate_fused_probs
from herbid.eval.metrics import expected_calibration_error, far_with_upper_bound, macro_f1, topk_accuracy
from herbid.vision.lora import apply_backbone_patch
from herbid.vision.models import DINOv2FeatureBackbone, select_device
from herbid.vision.single_image import (
    _BundleUnpickler,
    _eval_transform,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)


def _load_selfie_samples(folder: Path) -> Tuple[List[Path], List[str]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    paths: List[Path] = []
    labels: List[str] = []
    for d in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for img_p in sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in exts and not p.name.startswith(".")):
            paths.append(img_p)
            labels.append(d.name)
    return paths, labels


def _load_nbtcm_test_samples() -> Tuple[List[Path], List[str]]:
    import csv
    with (PROJECT_ROOT / "data/unified_all/splits.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["source_dataset"] == "nbtcm" and r["split"] == "test"]
    return [PROJECT_ROOT / r["path"] for r in rows], [r["class"] for r in rows]


@torch.no_grad()
def _encode_paths_dual_view(
    paths: Sequence[Path],
    model: DINOv2FeatureBackbone,
    img_size: int,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    tf = _eval_transform(img_size)
    use_amp = device.type in {"mps", "cuda"}
    embs: List[np.ndarray] = []
    buf: List[torch.Tensor] = []

    def flush() -> None:
        if not buf:
            return
        xb = torch.stack(buf, dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            raw = model(xb).float().cpu().numpy()
        feats = raw.reshape(-1, 2, raw.shape[-1])
        f0 = _l2_normalize(feats[:, 0, :])
        f1 = _l2_normalize(feats[:, 1, :])
        embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1).astype(np.float32))
        buf.clear()

    for p in paths:
        with Image.open(p) as im:
            full_im, zoom_im = _make_dual_views(im, img_size)
            buf.append(tf(full_im))
            buf.append(tf(zoom_im))
        if len(buf) >= batch_size * 2:
            flush()
    flush()
    return np.concatenate(embs, axis=0)


def _predict_from_bundle(embs: np.ndarray, bundle: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    labels = bundle["labels"]
    clf = bundle["clf"]
    scaler = TemperatureScaler(temperature=float(bundle["temperature"]))
    clf_probs = scaler.predict_proba(clf.decision_function(embs))
    train_emb = _l2_normalize(np.asarray(bundle["train_embeds_norm"], dtype=np.float32))
    train_y = np.asarray(bundle["train_y"], dtype=np.int64)
    ret_probs, min_dists, _ = _knn_class_probs(
        embs,
        train_emb,
        train_y,
        num_classes=len(labels),
        k=int(bundle.get("knn_k", 7)),
        tau=float(bundle.get("knn_tau", 0.04)),
    )
    alpha = float(bundle["alpha_retrieval"])
    post_t = float(bundle.get("post_fusion_temp", 1.0))
    fused = calibrate_fused_probs((1.0 - alpha) * clf_probs + alpha * ret_probs, temperature=post_t)
    return fused, min_dists


def _metrics_for_probs(
    probs: np.ndarray,
    y_true_names: Sequence[str],
    labels: Sequence[str],
    min_dists: np.ndarray | None = None,
    per_class: bool = False,
) -> Dict[str, Any]:
    order = np.argsort(-probs, axis=1)
    top5 = [[labels[int(j)] for j in row[:5]] for row in order]
    preds = [row[0] for row in top5]
    top1_p = [float(probs[i, int(order[i, 0])]) for i in range(len(y_true_names))]
    correct = [p == t for p, t in zip(preds, y_true_names)]

    out: Dict[str, Any] = {
        "n": len(y_true_names),
        "top1_acc": round(topk_accuracy(y_true_names, top5, k=1), 4),
        "top5_acc": round(topk_accuracy(y_true_names, top5, k=5), 4),
        "macro_f1": round(macro_f1(y_true_names, preds), 4),
        "ece": round(expected_calibration_error(top1_p, correct), 4),
    }
    if min_dists is not None:
        out["mean_min_dist"] = round(float(np.mean(min_dists)), 4)
    if per_class:
        pc: Dict[str, float] = {}
        for c in sorted(set(y_true_names)):
            flags = [ok for ok, t in zip(correct, y_true_names) if t == c]
            pc[c] = round(float(np.mean(flags)), 4)
        out["per_class_top1"] = pc
    return out


def main() -> None:
    t0 = time.perf_counter()
    device = select_device()
    print(f"[WiSE-FT] device={device}", flush=True)

    with open("models/unified_all_base_dinov2_single_image.pkl", "rb") as f:
        b_v3 = _BundleUnpickler(f).load()
    with open("models/unified_all_base_lora_dinov2_single_image.pkl", "rb") as f:
        b_v4 = _BundleUnpickler(f).load()

    assert b_v3["labels"] == b_v4["labels"], "V3 and V4 label order must match!"
    labels: List[str] = list(b_v4["labels"])
    patch_sd: Dict[str, torch.Tensor] = b_v4["backbone_patch_state_dict"]
    backbone_name = str(b_v4["backbone_name"])
    img_size = int(b_v4["img_size"])

    selfie_paths, selfie_labels = _load_selfie_samples(Path("data/自拍药材数据集"))
    nbtcm_paths, nbtcm_labels = _load_nbtcm_test_samples()
    print(f"[WiSE-FT] Loaded selfie={len(selfie_paths)}, nbtcm_test={len(nbtcm_paths)}", flush=True)

    # Load base pretrained DINOv2-Base once and snapshot its original weights for patched keys
    model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=True).to(device)
    model.eval()
    base_orig_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if k in patch_sd}

    # First encode with pure V3 (lambda=0.0)
    selfie_emb_v3 = _encode_paths_dual_view(selfie_paths, model, img_size, device)
    nbtcm_emb_v3 = _encode_paths_dual_view(nbtcm_paths, model, img_size, device)
    selfie_p_v3, selfie_d_v3 = _predict_from_bundle(selfie_emb_v3, b_v3)
    nbtcm_p_v3, nbtcm_d_v3 = _predict_from_bundle(nbtcm_emb_v3, b_v3)

    # Part A: Backbone Weight-Space Interpolation W(lam) = (1-lam)*W_base + lam*W_lora -> scored by V4 head+index
    wise_backbone_results: List[Dict[str, Any]] = []
    selfie_p_v4 = None
    nbtcm_p_v4 = None
    for lam in [0.50, 0.65, 0.80, 1.00]:
        interp_sd = {
            k: ((1.0 - lam) * base_orig_sd[k] + lam * patch_sd[k].float()).to(torch.float16)
            for k in patch_sd
        }
        apply_backbone_patch(model, interp_sd)
        model.eval()
        s_emb = _encode_paths_dual_view(selfie_paths, model, img_size, device)
        n_emb = _encode_paths_dual_view(nbtcm_paths, model, img_size, device)
        s_p, s_d = _predict_from_bundle(s_emb, b_v4)
        n_p, n_d = _predict_from_bundle(n_emb, b_v4)
        if lam == 1.0:
            selfie_p_v4, nbtcm_p_v4 = s_p, n_p
        res = {
            "lambda": lam,
            "selfie": _metrics_for_probs(s_p, selfie_labels, labels, s_d, per_class=True),
            "nbtcm_test": _metrics_for_probs(n_p, nbtcm_labels, labels, n_d, per_class=False),
        }
        wise_backbone_results.append(res)
        print(
            f"[Backbone WiSE-FT lam={lam:.2f}] selfie Top-1={res['selfie']['top1_acc']:.4f} Top-5={res['selfie']['top5_acc']:.4f} | nbtcm Top-1={res['nbtcm_test']['top1_acc']:.4f} Top-5={res['nbtcm_test']['top5_acc']:.4f}",
            flush=True,
        )

    # Part B: V3 <-> V4 Output-Space Ensemble on selfie (160), nbtcm (400), AND full unified_all test (18,556)
    z3 = np.load("models/unified_all_dinov2_base_feats.npz")
    z4 = np.load("models/unified_all_base_lora_feats.npz")
    te_emb_v3 = _l2_normalize(z3["test_emb"].astype(np.float32))
    te_emb_v4 = _l2_normalize(z4["test_emb"].astype(np.float32))
    te_y = z4["test_y"].astype(np.int64)
    te_y_names = [labels[int(i)] for i in te_y]
    te_p_v3, _ = _predict_from_bundle(te_emb_v3, b_v3)
    te_p_v4, _ = _predict_from_bundle(te_emb_v4, b_v4)

    ensemble_results: List[Dict[str, Any]] = []
    assert selfie_p_v4 is not None and nbtcm_p_v4 is not None
    for lam in [0.00, 0.50, 0.65, 0.80, 1.00]:
        s_ens = (1.0 - lam) * selfie_p_v3 + lam * selfie_p_v4
        n_ens = (1.0 - lam) * nbtcm_p_v3 + lam * nbtcm_p_v4
        t_ens = (1.0 - lam) * te_p_v3 + lam * te_p_v4
        res = {
            "lambda_v4_weight": lam,
            "selfie": _metrics_for_probs(s_ens, selfie_labels, labels, per_class=True),
            "nbtcm_test": _metrics_for_probs(n_ens, nbtcm_labels, labels, per_class=False),
            "unified_all_test": _metrics_for_probs(t_ens, te_y_names, labels, per_class=False),
        }
        ensemble_results.append(res)
        print(
            f"[V3<->V4 Ensemble lam={lam:.2f}] selfie Top-1={res['selfie']['top1_acc']:.4f} | nbtcm Top-1={res['nbtcm_test']['top1_acc']:.4f} | unified_all Top-1={res['unified_all_test']['top1_acc']:.4f}",
            flush=True,
        )

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "v3_baseline": {
            "selfie": _metrics_for_probs(selfie_p_v3, selfie_labels, labels, selfie_d_v3, per_class=True),
            "nbtcm_test": _metrics_for_probs(nbtcm_p_v3, nbtcm_labels, labels, nbtcm_d_v3, per_class=False),
        },
        "backbone_wise_ft_zero_reencode": wise_backbone_results,
        "v3_v4_probability_ensemble": ensemble_results,
    }

    out_dir = Path("experiments/20261203_wise_ft_v4")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wise_ft_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'wise_ft_report.json'} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
