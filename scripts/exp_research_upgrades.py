"""Controlled ablation study for 3 architectural & efficiency upgrades on HerbID V5.2:

1. Exp-A (Zero-Param Attention-Guided Foreground Dual-View):
   Uses DINOv3's own 20x20 spatial patch tokens from the full-view pass (border-contrast
   foreground saliency) to crop the actual herb bounding box instead of fixed center-65%,
   evaluated on `selfie_6cls` (160 real phone blind test) & `herb62/test` (155).
2. Exp-B (Sub-Center Residual Cosine Head, K=3 vs K=1):
   Tests multi-prototype (K=3 sub-centers per class) ResidualMLPCosineHead on 439 classes
   against K=1 baseline on `v5_val` (3,008), `herb62/test` (155), and `selfie_6cls` (160).
3. Exp-C (Prototype-Compressed k-NN Bank):
   Compresses the 61,178-vector k-NN bank via per-class K-Means medoids (max 15 / 25 / 40
   representatives per class) and benchmarks bundle size, k-NN latency speedup, and accuracy
   retention across all 3 evaluation sets.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.cluster import MiniBatchKMeans

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from herbid.decision.calibration import PostFusionCalibrator, TemperatureScaler
from herbid.vision.bundle_io import load_bundle
from herbid.vision.lora import apply_backbone_patch
from herbid.vision.models import VisionFeatureBackbone, select_device
from herbid.vision.single_image import _eval_transform, _knn_class_probs, _l2_normalize, _make_dual_views

V52_BUNDLE = PROJECT_ROOT / "models" / "herbid_v5.2_dinov3b_320_439cls"
PRETRAINED = PROJECT_ROOT / "models" / "pretrained" / "vit_base_patch16_dinov3" / "model.safetensors"
HERB62_CACHE = PROJECT_ROOT / "experiments" / "20261221_v5_2_herb62_merged" / "herb62_dual320_embeddings.npz"
SELFIE_DIR = PROJECT_ROOT / "data" / "benchmarks" / "selfie_6cls"
HERB62_ROOT = PROJECT_ROOT / "data" / "herb62"
OUT_DIR = PROJECT_ROOT / "experiments" / "20261221_research_upgrades_ablation"


def _macro_f1_subset(y_true: np.ndarray, y_pred: np.ndarray, cls_ids: Sequence[int]) -> float:
    f1s = []
    for c in cls_ids:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        n = int(np.sum(y_true == c))
        m = int(np.sum(y_pred == c))
        f1s.append((2.0 * tp / (m + n)) if (m + n) > 0 else 0.0)
    return float(statistics.mean(f1s))


def _load_selfie_samples(label_to_idx: Dict[str, int]) -> List[Tuple[Path, str, int]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    out = []
    for d in sorted(SELFIE_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in exts and not p.name.startswith("."):
                out.append((p, d.name, label_to_idx[d.name]))
    return out


def _load_herb62_test(label_to_idx: Dict[str, int]) -> List[Tuple[Path, str, int]]:
    out = []
    with (HERB62_ROOT / "split.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                out.append((HERB62_ROOT / r["path"], r["class_name"], label_to_idx[r["class_name"]]))
    return out


def _patch_saliency_bbox(patch_tokens: np.ndarray, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """Compute herb foreground crop bbox directly from DINOv3's 20x20 spatial patch tokens.

    Uses border-ring cosine contrast (background sits along outer border) with a mild
    Gaussian center prior and clamped scale [0.40, 0.80] for stability.
    """
    n_tok, dim = patch_tokens.shape
    grid = int(round(math.sqrt(n_tok)))
    if grid * grid != n_tok:
        cw, ch = int(img_w * 0.65), int(img_h * 0.65)
        return (img_w - cw) // 2, (img_h - ch) // 2, (img_w + cw) // 2, (img_h + ch) // 2

    pts = _l2_normalize(patch_tokens).reshape(grid, grid, dim)
    border_mask = np.zeros((grid, grid), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    bg_vec = _l2_normalize(pts[border_mask].mean(axis=0))

    # Cosine dissimilarity to border background
    sal = np.clip(1.0 - np.tensordot(pts, bg_vec, axes=([2], [0])), 0.0, 2.0)

    # Mild Gaussian center prior to suppress corner artifacts
    yy, xx = np.mgrid[0:grid, 0:grid]
    c_mid = (grid - 1) / 2.0
    dist2 = ((yy - c_mid) ** 2 + (xx - c_mid) ** 2) / (2.0 * (0.45 * grid) ** 2)
    sal = sal * (0.75 + 0.25 * np.exp(-dist2))

    # Note: _eval_transform does Resize(short_side=int(320*1.14)) + CenterCrop(320),
    # so the 20x20 grid maps to the central square (side = min(W,H) / 1.14) of the original image.
    thr = float(np.quantile(sal, 0.72))
    fg_mask = sal >= thr
    ys, xs = np.where(fg_mask)
    if len(xs) < 4:
        cw, ch = int(img_w * 0.65), int(img_h * 0.65)
        return (img_w - cw) // 2, (img_h - ch) // 2, (img_w + cw) // 2, (img_h + ch) // 2

    # Map normalized patch coordinates back into the center-cropped square in original pixel coords
    short_side = min(img_w, img_h)
    eff_side = short_side / 1.14
    off_x = (img_w - eff_side) / 2.0
    off_y = (img_h - eff_side) / 2.0

    # Weighted bounding box with 12% margin
    x0_g, x1_g = float(xs.min()) / grid, float(xs.max() + 1) / grid
    y0_g, y1_g = float(ys.min()) / grid, float(ys.max() + 1) / grid
    cx = off_x + 0.5 * (x0_g + x1_g) * eff_side
    cy = off_y + 0.5 * (y0_g + y1_g) * eff_side
    bw = (x1_g - x0_g) * eff_side * 1.25
    bh = (y1_g - y0_g) * eff_side * 1.25
    side = max(bw, bh)
    side = float(np.clip(side, 0.42 * short_side, 0.80 * short_side))

    left = int(round(np.clip(cx - side / 2.0, 0, max(0, img_w - side))))
    top = int(round(np.clip(cy - side / 2.0, 0, max(0, img_h - side))))
    right = int(round(min(img_w, left + side)))
    bottom = int(round(min(img_h, top + side)))
    return left, top, max(left + 1, right), max(top + 1, bottom)


@torch.no_grad()
def _encode_dataset_variants(
    samples: List[Tuple[Path, str, int]],
    model: VisionFeatureBackbone,
    img_size: int,
    device: torch.device,
    tag: str,
) -> Dict[str, np.ndarray]:
    """Encode Full-only, Fixed Center-65% Dual-View, Attention-FG Dual-View, and 3-View."""
    tf = _eval_transform(img_size)
    n_prefix = int(getattr(model.backbone, "num_prefix_tokens", 5))
    f_full_list, f_ctr_list, f_fg_list = [], [], []
    t0 = time.perf_counter()

    for idx, (p, _, _) in enumerate(samples, start=1):
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            _, ctr_im = _make_dual_views(rgb, img_size)

            # Pass 1: Full view -> extract BOTH global feature AND 20x20 spatial patch tokens FOR FREE
            x_full = tf(rgb).unsqueeze(0).to(device)
            ff = model.backbone.forward_features(x_full)
            vec_full = _l2_normalize(model.backbone.forward_head(ff).float().cpu().numpy()[0])
            patch_toks = ff[0, n_prefix:, :].float().cpu().numpy()

            # Compute foreground bbox directly from DINOv3 patch saliency
            bbox = _patch_saliency_bbox(patch_toks, w, h)
            fg_im = rgb.crop(bbox)

            # Pass 2: Batch center-crop and attention-fg-crop together
            x_crops = torch.stack([tf(ctr_im), tf(fg_im)], dim=0).to(device)
            crop_vecs = model(x_crops).float().cpu().numpy()
            vec_ctr = _l2_normalize(crop_vecs[0])
            vec_fg = _l2_normalize(crop_vecs[1])

            f_full_list.append(vec_full)
            f_ctr_list.append(vec_ctr)
            f_fg_list.append(vec_fg)

        if idx % 50 == 0 or idx == len(samples):
            print(f"  [Exp-A/{tag}] {idx}/{len(samples)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    f_full = np.stack(f_full_list, axis=0)
    f_ctr = np.stack(f_ctr_list, axis=0)
    f_fg = np.stack(f_fg_list, axis=0)
    return {
        "full_only": f_full,
        "fixed_center65_dual": _l2_normalize(0.65 * f_full + 0.35 * f_ctr),
        "attn_fg_dual": _l2_normalize(0.65 * f_full + 0.35 * f_fg),
        "tri_view_full_ctr_fg": _l2_normalize(0.50 * f_full + 0.25 * f_ctr + 0.25 * f_fg),
    }


def _eval_v52_probs(
    embs: np.ndarray,
    y_true: np.ndarray,
    bundle: Dict[str, Any],
    bank_emb: np.ndarray,
    bank_y: np.ndarray,
    subset_cls: Sequence[int] | None = None,
) -> Dict[str, float]:
    n_cls = len(bundle["labels"])
    logits = bundle["clf"].decision_function(embs)
    clf_p = TemperatureScaler(temperature=float(bundle["temperature"])).predict_proba(logits)
    t0 = time.perf_counter()
    ret_p, _, _ = _knn_class_probs(embs, bank_emb, bank_y, n_cls, k=int(bundle["knn_k"]), tau=float(bundle["knn_tau"]))
    knn_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(embs))
    post = PostFusionCalibrator(alpha_retrieval=float(bundle["alpha_retrieval"]), post_temp=float(bundle["post_fusion_temp"]))
    fused = post.transform(clf_p, ret_p)
    order = np.argsort(-fused, axis=1)
    top1 = float(np.mean(order[:, 0] == y_true))
    top5 = float(np.mean(np.any(order[:, :5] == y_true[:, None], axis=1)))
    res = {"top1": round(top1, 4), "top5": round(top5, 4), "knn_ms_per_img": round(knn_ms, 3)}
    if subset_cls is not None:
        res["macro_f1"] = round(_macro_f1_subset(y_true, order[:, 0], subset_cls), 4)
    return res


def _run_exp_b_subcenter(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    v5_val_emb: np.ndarray,
    v5_val_y: np.ndarray,
    h62_val_emb: np.ndarray,
    h62_val_y: np.ndarray,
    h62_te_emb: np.ndarray,
    h62_te_y: np.ndarray,
    selfie_emb: np.ndarray,
    selfie_y: np.ndarray,
    h62_cls_ids: List[int],
    num_classes: int,
    device: torch.device,
    k_sub: int = 3,
    epochs: int = 30,
) -> Dict[str, Any]:
    """Train Sub-Center ResidualMLPCosineHead (K sub-centers/class with max-cosine)."""
    torch.manual_seed(42)
    np.random.seed(42)
    dim = train_emb.shape[1]

    # Fast per-class K-Means initialization for K sub-centers
    init_w = np.zeros((num_classes, k_sub, dim), dtype=np.float32)
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    for c in range(num_classes):
        pts = train_emb[train_y == c]
        if len(pts) == 0:
            continue
        if len(pts) < k_sub * 3:
            mean_v = _l2_normalize(pts.mean(axis=0))
            for k in range(k_sub):
                jitter = np.random.normal(0, 0.02, size=(dim,)).astype(np.float32) if k > 0 else 0.0
                init_w[c, k] = _l2_normalize(mean_v + jitter)
        else:
            km = MiniBatchKMeans(n_clusters=k_sub, random_state=42, n_init=3, batch_size=min(256, len(pts))).fit(pts)
            init_w[c] = _l2_normalize(km.cluster_centers_.astype(np.float32))

    ln = torch.nn.LayerNorm(dim).to(device)
    fc1 = torch.nn.Linear(dim, 1536).to(device)
    drop = torch.nn.Dropout(0.30)
    fc2 = torch.nn.Linear(1536, dim).to(device)
    torch.nn.init.zeros_(fc2.bias)
    torch.nn.init.normal_(fc2.weight, std=1e-3)
    cls_weight = torch.nn.Parameter(torch.from_numpy(init_w.reshape(num_classes * k_sub, dim)).to(device))
    log_scale = torch.nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32, device=device))

    params = list(ln.parameters()) + list(fc1.parameters()) + list(fc2.parameters()) + [cls_weight, log_scale]
    opt = torch.optim.AdamW(params, lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.03)
    priors = np.clip(counts / max(float(counts.sum()), 1.0), 1e-8, 1.0)
    log_prior = torch.from_numpy((0.35 * np.log(priors)).astype(np.float32)).to(device)

    x_tr = torch.from_numpy(_l2_normalize(train_emb))
    y_tr = torch.from_numpy(train_y)
    x_v5 = torch.from_numpy(_l2_normalize(v5_val_emb)).to(device)
    x_h62_va = torch.from_numpy(_l2_normalize(h62_val_emb)).to(device)
    x_h62_te = torch.from_numpy(_l2_normalize(h62_te_emb)).to(device)
    x_sel = torch.from_numpy(_l2_normalize(selfie_emb)).to(device)
    n_tr = len(train_emb)

    def _forward(xb: torch.Tensor, training: bool) -> torch.Tensor:
        h = torch.nn.functional.gelu(fc1(ln(xb)))
        if training:
            h = drop(h)
        adapted = torch.nn.functional.normalize(xb + 0.5 * fc2(h), dim=1)
        w_norm = torch.nn.functional.normalize(cls_weight, dim=1)
        sims = (adapted @ w_norm.T).view(xb.shape[0], num_classes, k_sub)
        max_sim = sims.amax(dim=-1)
        scale = torch.clamp(log_scale.exp(), 4.0, 40.0)
        return scale * max_sim

    best_obj = -1.0
    best_ep = 0
    best_sd: Dict[str, Any] = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        ln.train(); fc1.train(); fc2.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, 1024):
            idx = perm[start : start + 1024]
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(_forward(xb, True) + log_prior, yb)
            loss.backward()
            opt.step()
        sched.step()

        ln.eval(); fc1.eval(); fc2.eval()
        with torch.no_grad():
            v5_p = _forward(x_v5, False).argmax(dim=1).cpu().numpy()
            h62_p = _forward(x_h62_va, False).argmax(dim=1).cpu().numpy()
            v5_t1 = float(np.mean(v5_p == v5_val_y))
            h62_f1 = _macro_f1_subset(h62_val_y, h62_p, h62_cls_ids)
            obj = 0.5 * v5_t1 + 0.5 * h62_f1
            if obj > best_obj:
                best_obj = obj
                best_ep = ep
                best_sd = {
                    "ln": {k: v.detach().cpu().clone() for k, v in ln.state_dict().items()},
                    "fc1": {k: v.detach().cpu().clone() for k, v in fc1.state_dict().items()},
                    "fc2": {k: v.detach().cpu().clone() for k, v in fc2.state_dict().items()},
                    "cls": cls_weight.detach().cpu().clone(),
                    "ls": log_scale.detach().cpu().clone(),
                }

    # Restore best checkpoint & evaluate
    ln.load_state_dict(best_sd["ln"])
    fc1.load_state_dict(best_sd["fc1"])
    fc2.load_state_dict(best_sd["fc2"])
    cls_weight.data.copy_(best_sd["cls"].to(device))
    log_scale.data.copy_(best_sd["ls"].to(device))
    ln.eval(); fc1.eval(); fc2.eval()
    with torch.no_grad():
        v5_logits = _forward(x_v5, False).cpu().numpy()
        h62_te_logits = _forward(x_h62_te, False).cpu().numpy()
        sel_logits = _forward(x_sel, False).cpu().numpy()

    return {
        "k_sub": k_sub,
        "best_epoch": best_ep,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "head_params": sum(p.numel() for p in params),
        "v5_val_head_top1": round(float(np.mean(v5_logits.argmax(axis=1) == v5_val_y)), 4),
        "herb62_test_head_top1": round(float(np.mean(h62_te_logits.argmax(axis=1) == h62_te_y)), 4),
        "herb62_test_head_f1": round(_macro_f1_subset(h62_te_y, h62_te_logits.argmax(axis=1), h62_cls_ids), 4),
        "selfie_head_top1": round(float(np.mean(sel_logits.argmax(axis=1) == selfie_y)), 4),
    }


def _compress_knn_bank(bank_emb: np.ndarray, bank_y: np.ndarray, max_per_class: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select up to `max_per_class` medoid real training samples per class via K-Means."""
    keep_idxs: List[int] = []
    for c in np.unique(bank_y):
        idxs = np.where(bank_y == c)[0]
        if len(idxs) <= max_per_class:
            keep_idxs.extend(idxs.tolist())
            continue
        pts = bank_emb[idxs]
        km = MiniBatchKMeans(n_clusters=max_per_class, random_state=42, n_init=3, batch_size=min(256, len(pts))).fit(pts)
        centers = _l2_normalize(km.cluster_centers_.astype(np.float32))
        sims = centers @ pts.T  # [K, N_c]
        chosen_local = set()
        for k in range(max_per_class):
            order = np.argsort(-sims[k])
            for cand in order:
                if int(cand) not in chosen_local:
                    chosen_local.add(int(cand))
                    break
        keep_idxs.extend(idxs[sorted(chosen_local)].tolist())
    keep_arr = np.array(sorted(keep_idxs), dtype=np.int64)
    return bank_emb[keep_arr], bank_y[keep_arr], keep_arr


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    b = load_bundle(V52_BUNDLE)

    labels: List[str] = b["labels"]
    l2i = {c: i for i, c in enumerate(labels)}
    bank_emb = _l2_normalize(b["train_embeds_norm"].astype(np.float32))
    bank_y = b["train_y"].astype(np.int64)

    selfie_samples = _load_selfie_samples(l2i)
    h62_te_samples = _load_herb62_test(l2i)
    selfie_y = np.array([s[2] for s in selfie_samples], dtype=np.int64)
    h62_te_y = np.array([s[2] for s in h62_te_samples], dtype=np.int64)
    h62_cls_ids = sorted(set(h62_te_y.tolist()))

    # ------------------------------------------------------------------
    # Exp-A: Attention-Guided Foreground Dual-View (zero extra params)
    # ------------------------------------------------------------------
    print("[Exp-A] Loading V5.2 DINOv3-Base@320px backbone...", flush=True)
    model = VisionFeatureBackbone(b["backbone_name"], pretrained=True, local_weights_path=PRETRAINED)
    apply_backbone_patch(model, b["backbone_patch_state_dict"])
    model = model.to(device).eval()

    sel_variants = _encode_dataset_variants(selfie_samples, model, int(b["img_size"]), device, "selfie_6cls")
    h62_variants = _encode_dataset_variants(h62_te_samples, model, int(b["img_size"]), device, "herb62_test")
    del model

    exp_a: Dict[str, Any] = {"selfie_6cls": {}, "herb62_test": {}}
    for vname, emb in sel_variants.items():
        exp_a["selfie_6cls"][vname] = _eval_v52_probs(emb, selfie_y, b, bank_emb, bank_y)
    for vname, emb in h62_variants.items():
        exp_a["herb62_test"][vname] = _eval_v52_probs(emb, h62_te_y, b, bank_emb, bank_y, subset_cls=h62_cls_ids)
    print("[Exp-A DONE]", json.dumps(exp_a, ensure_ascii=False, indent=2), flush=True)

    # ------------------------------------------------------------------
    # Exp-B: Sub-Center Cosine Head (K=3 vs K=1 baseline)
    # ------------------------------------------------------------------
    print("[Exp-B] Comparing K=1 vs K=3 Sub-Center ResidualMLPCosineHead...", flush=True)
    z = np.load(HERB62_CACHE, allow_pickle=True)
    h62_tr_emb = z["tr_emb"].astype(np.float32)
    h62_tr_y = np.array([l2i[c] for c in z["tr_names"].tolist()], dtype=np.int64)
    h62_va_emb = z["va_emb"].astype(np.float32)
    h62_va_y = np.array([l2i[c] for c in z["va_names"].tolist()], dtype=np.int64)

    # Reconstruct exact same stratified 5% V5 holdout (seed=42)
    n_v5 = len(bank_y) - len(h62_tr_y)
    v5_emb = bank_emb[:n_v5]
    v5_y = bank_y[:n_v5]
    rng = np.random.default_rng(42)
    tr_i, va_i = [], []
    for c in np.unique(v5_y):
        idxs = np.where(v5_y == c)[0].copy()
        rng.shuffle(idxs)
        nv = max(1, int(round(len(idxs) * 0.05)))
        va_i.extend(idxs[:nv].tolist())
        tr_i.extend(idxs[nv:].tolist())
    v5_tr_emb, v5_tr_y = v5_emb[tr_i], v5_y[tr_i]
    v5_va_emb, v5_va_y = v5_emb[va_i], v5_y[va_i]

    s3_tr_emb = np.concatenate([v5_tr_emb] + [h62_tr_emb] * 4, axis=0)
    s3_tr_y = np.concatenate([v5_tr_y] + [h62_tr_y] * 4, axis=0)

    # K=1 baseline (saved V5.2 head)
    k1_v5 = float(np.mean(b["clf"].decision_function(v5_va_emb).argmax(axis=1) == v5_va_y))
    k1_h62_l = b["clf"].decision_function(h62_variants["fixed_center65_dual"])
    k1_h62 = float(np.mean(k1_h62_l.argmax(axis=1) == h62_te_y))
    k1_h62_f1 = _macro_f1_subset(h62_te_y, k1_h62_l.argmax(axis=1), h62_cls_ids)
    k1_sel = float(np.mean(b["clf"].decision_function(sel_variants["fixed_center65_dual"]).argmax(axis=1) == selfie_y))

    k3_res = _run_exp_b_subcenter(
        s3_tr_emb, s3_tr_y, v5_va_emb, v5_va_y, h62_va_emb, h62_va_y,
        h62_variants["fixed_center65_dual"], h62_te_y,
        sel_variants["fixed_center65_dual"], selfie_y,
        h62_cls_ids, len(labels), device, k_sub=3, epochs=30,
    )
    exp_b = {
        "k1_baseline": {
            "k_sub": 1,
            "v5_val_head_top1": round(k1_v5, 4),
            "herb62_test_head_top1": round(k1_h62, 4),
            "herb62_test_head_f1": round(k1_h62_f1, 4),
            "selfie_head_top1": round(k1_sel, 4),
        },
        "k3_subcenter": k3_res,
    }
    print("[Exp-B DONE]", json.dumps(exp_b, ensure_ascii=False, indent=2), flush=True)

    # ------------------------------------------------------------------
    # Exp-C: Prototype-Compressed k-NN Reference Bank
    # ------------------------------------------------------------------
    print("[Exp-C] Benchmarking Prototype-Compressed k-NN Banks...", flush=True)
    exp_c: Dict[str, Any] = {}
    # Note: for v5_va_emb we exclude v5_va_emb indices from bank to avoid self-match leakage!
    cal_bank_emb = np.concatenate([v5_tr_emb, h62_tr_emb], axis=0)
    cal_bank_y = np.concatenate([v5_tr_y, h62_tr_y], axis=0)

    for cap in (None, 40, 25, 15):
        key = "full_61178" if cap is None else f"medoid_max{cap}"
        if cap is None:
            sub_emb, sub_y = bank_emb, bank_y
            sub_cal_emb, sub_cal_y = cal_bank_emb, cal_bank_y
        else:
            sub_emb, sub_y, _ = _compress_knn_bank(bank_emb, bank_y, cap)
            sub_cal_emb, sub_cal_y, _ = _compress_knn_bank(cal_bank_emb, cal_bank_y, cap)
        bank_fp16_mb = round(sub_emb.shape[0] * sub_emb.shape[1] * 2 / 1e6, 2)
        exp_c[key] = {
            "bank_vectors": int(len(sub_y)),
            "bank_fp16_mb": bank_fp16_mb,
            "v5_val": _eval_v52_probs(v5_va_emb, v5_va_y, b, sub_cal_emb, sub_cal_y),
            "herb62_test": _eval_v52_probs(h62_variants["fixed_center65_dual"], h62_te_y, b, sub_emb, sub_y, subset_cls=h62_cls_ids),
            "selfie_6cls": _eval_v52_probs(sel_variants["fixed_center65_dual"], selfie_y, b, sub_emb, sub_y),
        }
    print("[Exp-C DONE]", json.dumps(exp_c, ensure_ascii=False, indent=2), flush=True)

    report = {"exp_a_attention_crop": exp_a, "exp_b_subcenter": exp_b, "exp_c_knn_compression": exp_c}
    (OUT_DIR / "ablation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ALL ABLATIONS SAVED] -> {OUT_DIR / 'ablation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
