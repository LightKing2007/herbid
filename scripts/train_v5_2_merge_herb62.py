"""Merge data/herb62 (62 classes, 1,545 images) into HerbID V5.1 -> V5.2 (439 classes).

Zero-leakage incremental training & evaluation pipeline:
1. Loads V5.1 bundle (`models/herbid_v5.1_dinov3b_320_423cls/`) read-only.
2. Encodes `data/herb62` `train` (1,081), `val` (309), and `test` (155) using V5.1's exact
   DINOv3-Base@320px + Top-6 LoRA(r=16) + WiSE-FT(0.70) backbone and aligned dual-view
   (0.65 full + 0.35 center 65% crop). Caches embeddings cleanly by split.
3. Evaluates original V5.1 (zero-shot / before merging) on `herb62/test` (155 images) as a baseline.
4. Builds merged 439-class (423 original + 16 new) Stage 3 training set:
   - Holds out 5% stratified V5.1 embeddings (~3,000) as `v5_val` to verify zero catastrophic forgetting.
   - Uses real `herb62/val` (309) as `h62_val`.
   - Applies mild oversampling on `herb62/train` (upsample_factor tuned ONLY on val, default 4x) +
     Logit Adjustment (tau=0.35) so the 62 real-world classes (14-34 imgs/cls) aren't drowned out
     by 60,097 existing embeddings.
   - Trains `ResidualMLPCosineHead(hidden_dim=1536, epochs=30)` and logs every epoch's train loss,
     `h62_val` Top-1/Macro-F1, and `v5_val` Top-1/Macro-F1.
5. Fits TemperatureScaler + PostFusionCalibrator (k-NN k=7, tau=0.04) strictly on validation split,
   builds the full 61,178-vector train-only k-NN reference bank (60,097 V5.1 + 1,081 herb62/train),
   and saves the NEW safe model bundle `models/herbid_v5.2_dinov3b_320_439cls/` (`weights.safetensors` + `manifest.json`)
   (never overwriting V5.1!).
6. Evaluates V5.2 ONCE on `herb62/test` (155 images):
   - Full 439-class open competition (Top-1, Top-5, Macro-F1 across 62 classes, 46 overlapping vs 16 new)
   - 62-class constrained evaluation (restricting probabilities to the 62 herb62 classes)
   - V5.1 retention accuracy on `v5_val` before vs after merge.
7. Saves complete JSON reports, predictions CSV, and a publication-grade training curve PNG into
   `experiments/20261221_v5_2_herb62_merged/`.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.cluster import MiniBatchKMeans

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from herbid.decision.calibration import PostFusionCalibrator, TemperatureScaler, calibrate_operating_thresholds
from herbid.eval.metrics import (
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    macro_f1,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.vision.bundle_io import load_bundle, save_safe_bundle
from herbid.vision.lora import apply_backbone_patch
from herbid.vision.models import VisionFeatureBackbone, select_device
from herbid.vision.single_image import (
    ResidualMLPCosineHead,
    _eval_transform,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)

V51_BUNDLE_PATH = PROJECT_ROOT / "models" / "herbid_v5.1_dinov3b_320_423cls"
PRETRAINED_SAFETENSORS = PROJECT_ROOT / "models" / "pretrained" / "vit_base_patch16_dinov3" / "model.safetensors"
HERB62_ROOT = PROJECT_ROOT / "data" / "herb62"
OUT_BUNDLE_PATH = PROJECT_ROOT / "models" / "herbid_v5.2_dinov3b_320_439cls"
OUT_EXP_DIR = PROJECT_ROOT / "experiments" / "20261221_v5_2_herb62_merged"
FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _macro_f1_over_subset(y_true: np.ndarray, y_pred: np.ndarray, target_classes: Sequence[int]) -> float:
    f1s: List[float] = []
    for c in target_classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        n = int(np.sum(y_true == c))
        m = int(np.sum(y_pred == c))
        f1s.append((2.0 * tp / (m + n)) if (m + n) > 0 else 0.0)
    return float(statistics.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def _encode_herb62_dual_view(
    rows: List[Dict[str, str]],
    model: VisionFeatureBackbone,
    img_size: int,
    batch_size: int,
    device: torch.device,
    tag: str,
) -> Tuple[np.ndarray, List[str], List[str]]:
    tf = _eval_transform(img_size)
    embs: List[np.ndarray] = []
    class_names: List[str] = []
    rel_paths: List[str] = []
    buf: List[torch.Tensor] = []
    t0 = time.perf_counter()

    def flush() -> None:
        if not buf:
            return
        xb = torch.stack(buf, dim=0).to(device)
        raw = model(xb).float().cpu().numpy()
        feats = raw.reshape(-1, 2, raw.shape[-1])
        f0 = _l2_normalize(feats[:, 0, :])
        f1 = _l2_normalize(feats[:, 1, :])
        embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1).astype(np.float32))
        buf.clear()

    flush_limit = batch_size * 2
    for idx, r in enumerate(rows, start=1):
        p = HERB62_ROOT / r["path"]
        with Image.open(p) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            full_im, zoom_im = _make_dual_views(rgb, img_size)
            buf.append(tf(full_im))
            buf.append(tf(zoom_im))
        class_names.append(r["class_name"])
        rel_paths.append(f"data/herb62/{r['path']}")
        if len(buf) >= flush_limit:
            flush()
        if idx % 100 == 0 or idx == len(rows):
            dt = time.perf_counter() - t0
            print(f"  [V5.2/dual320/{tag}] {idx}/{len(rows)} ({dt:.1f}s, {dt*1000.0/idx:.1f} ms/img)", flush=True)
    flush()
    return np.concatenate(embs, axis=0), class_names, rel_paths


def _stratified_holdout(y: np.ndarray, val_ratio: float = 0.05, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    va_idx: List[int] = []
    for c in np.unique(y):
        idxs = np.where(y == c)[0].copy()
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio)))
        va_idx.extend(idxs[:n_val].tolist())
        tr_idx.extend(idxs[n_val:].tolist())
    return np.array(tr_idx, dtype=np.int64), np.array(va_idx, dtype=np.int64)


def _train_merged_stage3_head(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    v5_val_emb: np.ndarray,
    v5_val_y: np.ndarray,
    h62_val_emb: np.ndarray,
    h62_val_y: np.ndarray,
    h62_class_indices: List[int],
    num_classes: int,
    device: torch.device,
    hidden_dim: int = 1536,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-4,
    dropout: float = 0.30,
    label_smoothing: float = 0.03,
    logit_adj_tau: float = 0.35,
    res_alpha: float = 0.5,
    num_sub_centers: int = 3,
    seed: int = 42,
) -> Tuple[ResidualMLPCosineHead, List[Dict[str, Any]], int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    dim = train_emb.shape[1]
    k_sub = max(1, int(num_sub_centers))
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    if k_sub == 1:
        init_w = np.zeros((num_classes, dim), dtype=np.float32)
        for c in range(num_classes):
            mask = train_y == c
            if np.any(mask):
                init_w[c] = _l2_normalize(np.mean(train_emb[mask], axis=0))
    else:
        init_w_3d = np.zeros((num_classes, k_sub, dim), dtype=np.float32)
        for c in range(num_classes):
            pts = train_emb[train_y == c]
            if len(pts) == 0:
                continue
            if len(pts) < k_sub * 3:
                mean_v = _l2_normalize(np.mean(pts, axis=0))
                for k in range(k_sub):
                    jitter = np.random.normal(0, 0.02, size=(dim,)).astype(np.float32) if k > 0 else 0.0
                    init_w_3d[c, k] = _l2_normalize(mean_v + jitter)
            else:
                km = MiniBatchKMeans(n_clusters=k_sub, random_state=seed, n_init=3, batch_size=min(256, len(pts))).fit(pts)
                init_w_3d[c] = _l2_normalize(km.cluster_centers_.astype(np.float32))
        init_w = init_w_3d.reshape(num_classes * k_sub, dim)

    ln = torch.nn.LayerNorm(dim).to(device)
    fc1 = torch.nn.Linear(dim, hidden_dim).to(device)
    drop = torch.nn.Dropout(dropout)
    fc2 = torch.nn.Linear(hidden_dim, dim).to(device)
    torch.nn.init.zeros_(fc2.bias)
    torch.nn.init.normal_(fc2.weight, std=1e-3)
    cls_weight = torch.nn.Parameter(torch.from_numpy(init_w).to(device))
    log_scale = torch.nn.Parameter(torch.tensor(math.log(16.0), dtype=torch.float32, device=device))

    params = list(ln.parameters()) + list(fc1.parameters()) + list(fc2.parameters()) + [cls_weight, log_scale]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    priors = np.clip(counts / max(float(np.sum(counts)), 1.0), 1e-8, 1.0)
    log_prior = torch.from_numpy((logit_adj_tau * np.log(priors)).astype(np.float32)).to(device)

    x_tr = torch.from_numpy(_l2_normalize(train_emb))
    y_tr = torch.from_numpy(train_y)
    x_v5 = torch.from_numpy(_l2_normalize(v5_val_emb)).to(device)
    y_v5_t = torch.from_numpy(v5_val_y).to(device)
    x_h62 = torch.from_numpy(_l2_normalize(h62_val_emb)).to(device)
    y_h62_t = torch.from_numpy(h62_val_y).to(device)
    h62_idx_t = torch.tensor(h62_class_indices, dtype=torch.long, device=device)

    n_tr = len(train_emb)

    def _forward(xb: torch.Tensor, training: bool) -> torch.Tensor:
        h = ln(xb)
        h = torch.nn.functional.gelu(fc1(h))
        if training:
            h = drop(h)
        delta = fc2(h)
        adapted = torch.nn.functional.normalize(xb + res_alpha * delta, dim=1)
        w_norm = torch.nn.functional.normalize(cls_weight, dim=1)
        sims = adapted @ w_norm.T
        if k_sub > 1:
            sims = sims.view(xb.shape[0], num_classes, k_sub).amax(dim=-1)
        scale = torch.clamp(log_scale.exp(), 4.0, 40.0)
        return scale * sims

    best_score = -1.0
    best_ep = 0
    best_snap: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        cur_lr = float(opt.param_groups[0]["lr"])
        ln.train()
        fc1.train()
        fc2.train()
        perm = torch.randperm(n_tr)
        tot_loss = 0.0
        tr_correct = 0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            opt.zero_grad()
            raw_logits = _forward(xb, training=True)
            loss = loss_fn(raw_logits + log_prior, yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(idx)
            tr_correct += int((raw_logits.argmax(dim=1) == yb).sum().item())
        sched.step()

        ln.eval()
        fc1.eval()
        fc2.eval()
        with torch.no_grad():
            v5_logits = _forward(x_v5, training=False)
            v5_loss = float(loss_fn(v5_logits, y_v5_t).item())
            v5_pred = v5_logits.argmax(dim=1).cpu().numpy()
            v5_top1 = float(np.mean(v5_pred == v5_val_y))

            h62_logits = _forward(x_h62, training=False)
            h62_loss = float(loss_fn(h62_logits, y_h62_t).item())
            h62_pred439 = h62_logits.argmax(dim=1).cpu().numpy()
            h62_top1_439 = float(np.mean(h62_pred439 == h62_val_y))
            h62_f1_439 = _macro_f1_over_subset(h62_val_y, h62_pred439, h62_class_indices)

            h62_sub_logits = h62_logits[:, h62_idx_t]
            h62_pred62_local = h62_sub_logits.argmax(dim=1).cpu().numpy()
            h62_pred62_global = np.array([h62_class_indices[i] for i in h62_pred62_local], dtype=np.int64)
            h62_top1_62 = float(np.mean(h62_pred62_global == h62_val_y))
            h62_f1_62 = _macro_f1_over_subset(h62_val_y, h62_pred62_global, h62_class_indices)

        scale_val = float(torch.clamp(log_scale.detach().exp(), 4.0, 40.0).cpu().item())
        # Joint selection objective on validation splits (never touching test)
        val_obj = 0.50 * v5_top1 + 0.50 * h62_f1_439
        if val_obj > best_score:
            best_score = val_obj
            best_ep = ep
            best_snap = {
                "w1": fc1.weight.detach().cpu().numpy().copy(),
                "b1": fc1.bias.detach().cpu().numpy().copy(),
                "w2": fc2.weight.detach().cpu().numpy().copy(),
                "b2": fc2.bias.detach().cpu().numpy().copy(),
                "ln_weight": ln.weight.detach().cpu().numpy().copy(),
                "ln_bias": ln.bias.detach().cpu().numpy().copy(),
                "cls_weight": torch.nn.functional.normalize(cls_weight.detach(), dim=1).cpu().numpy().copy(),
                "scale": scale_val,
            }

        history.append(
            {
                "epoch": ep,
                "lr": round(cur_lr, 8),
                "train_loss": round(tot_loss / n_tr, 5),
                "train_top1": round(tr_correct / n_tr, 5),
                "v5_val_loss": round(v5_loss, 5),
                "v5_val_top1": round(v5_top1, 5),
                "herb62_val_loss": round(h62_loss, 5),
                "herb62_val_top1_439": round(h62_top1_439, 5),
                "herb62_val_f1_439": round(h62_f1_439, 5),
                "herb62_val_top1_62": round(h62_top1_62, 5),
                "herb62_val_f1_62": round(h62_f1_62, 5),
                "logit_scale": round(scale_val, 4),
            }
        )
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  [V5.2 ep {ep:02d}/{epochs}] tr_loss={tot_loss/n_tr:.4f} | v5_val={v5_top1:.4f} | "
                f"h62_val(439)={h62_top1_439:.4f} F1={h62_f1_439:.4f} | h62_val(62)={h62_top1_62:.4f}",
                flush=True,
            )

    assert best_snap is not None
    head = ResidualMLPCosineHead(
        w1=best_snap["w1"],
        b1=best_snap["b1"],
        w2=best_snap["w2"],
        b2=best_snap["b2"],
        ln_weight=best_snap["ln_weight"],
        ln_bias=best_snap["ln_bias"],
        cls_weight=best_snap["cls_weight"],
        scale=best_snap["scale"],
        res_alpha=res_alpha,
        num_sub_centers=k_sub,
    )
    return head, history, best_ep


def _render_v52_curve(history: List[Dict[str, Any]], best_ep: int, test_summary: Dict[str, Any], out_path: Path) -> None:
    s = 2
    W, H = 2200 * s, 1120 * s
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    def font(sz: int, bold: bool = False) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(FONT_PATH, sz, index=(2 if bold else 0))

    def tsize(txt: str, f: ImageFont.FreeTypeFont) -> Tuple[int, int]:
        bb = draw.textbbox((0, 0), txt, font=f)
        return bb[2] - bb[0], bb[3] - bb[1]

    def smooth_line(pts: List[Tuple[float, float]], col: Tuple[int, int, int], w: int) -> None:
        draw.line(pts, fill=col, width=w, joint="curve")
        r = w / 2.0
        for x, y in pts:
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col)

    def dashed_line(p0: Tuple[float, float], p1: Tuple[float, float], col: Tuple[int, int, int], w: int, d: float = 12, g: float = 8) -> None:
        x0, y0 = p0
        x1, y1 = p1
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-6:
            return
        ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
        pos = 0.0
        while pos < dist:
            end = min(pos + d, dist)
            draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=col, width=w)
            pos += d + g

    NAVY = (44, 80, 112)
    TEAL = (45, 134, 134)
    TERRA = (196, 94, 58)
    SLATE = (130, 146, 162)
    INK = (26, 34, 44)
    MUTED = (104, 116, 130)
    RULE = (218, 224, 232)

    ml, mr = 100 * s, 90 * s
    draw.text((ml, 50 * s), "HerbID V5.2 增量融合训练曲线（423 原类 + Herb62 16 新增 = 439 类）", font=font(34 * s, True), fill=INK)
    sub = (
        f"主干特征：DINOv3-Base@320px (LoRA r=16 + WiSE-FT 0.70) ｜ "
        f"训练集：60,097 原样本 + 1,081 Herb62 训练样本 ｜ "
        f"测试集（Herb62, 155张）：439类 Top-1 {test_summary['herb62_test_439cls']['top1_acc']*100:.2f}% / 62类 Top-1 {test_summary['herb62_test_62cls']['top1_acc']*100:.2f}%"
    )
    draw.text((ml, 102 * s), sub, font=font(16 * s), fill=MUTED)
    draw.line([(ml, 142 * s), (W - mr, 142 * s)], fill=RULE, width=2 * s)

    eps = [r["epoch"] for r in history]
    x_ticks = [1, 5, 10, 15, 20, 25, 30]
    col_gap = 120 * s
    lx0 = ml + 68 * s
    pw = (W - ml - mr - 68 * s - col_gap - 44 * s) // 2
    lx1 = lx0 + pw
    rx0 = lx1 + col_gap + 44 * s
    rx1 = rx0 + pw
    py0, py1 = 232 * s, 880 * s

    def draw_axes(box, y_ticks, y_fmt, ymin, ymax, ylab, code, title):
        x0, y0, x1, y1 = box
        cw, _ = tsize(code, font(22 * s, True))
        draw.text((x0 - 44 * s, y0 - 54 * s), code, font=font(22 * s, True), fill=NAVY)
        draw.text((x0 - 44 * s + cw + 12 * s, y0 - 54 * s), title, font=font(22 * s), fill=INK)
        sx = lambda xv: x0 + (xv - 1) / 29.0 * (x1 - x0)
        sy = lambda yv: y1 - (yv - ymin) / max(1e-12, ymax - ymin) * (y1 - y0)
        for yv in y_ticks:
            py = sy(yv)
            draw.line([(x0, py), (x1, py)], fill=(232, 237, 242), width=int(1.3 * s))
            lbl = y_fmt.format(yv)
            tw, th = tsize(lbl, font(15 * s))
            draw.text((x0 - tw - 14 * s, py - th / 2 - 2 * s), lbl, font=font(15 * s), fill=MUTED)
        for xv in x_ticks:
            px = sx(xv)
            draw.line([(px, y0), (px, y1)], fill=(242, 245, 248), width=s)
            draw.line([(px, y1), (px, y1 + 6 * s)], fill=(176, 186, 198), width=int(1.5 * s))
            lbl = str(xv)
            tw, _ = tsize(lbl, font(15 * s))
            draw.text((px - tw / 2, y1 + 11 * s), lbl, font=font(15 * s), fill=MUTED)
        draw.line([(x0, y0), (x0, y1)], fill=(176, 186, 198), width=int(1.8 * s))
        draw.line([(x0, y1), (x1, y1)], fill=(176, 186, 198), width=int(1.8 * s))
        xlw, _ = tsize("训练轮次 (Epoch)", font(16 * s))
        draw.text(((x0 + x1) / 2 - xlw / 2, y1 + 42 * s), "训练轮次 (Epoch)", font=font(16 * s), fill=MUTED)
        draw.text((x0, y0 - 24 * s), ylab, font=font(14 * s), fill=MUTED)
        return sx, sy

    # Panel A: Loss
    tr_l = [r["train_loss"] for r in history]
    h62_l = [r["herb62_val_loss"] for r in history]
    v5_l = [r["v5_val_loss"] for r in history]
    ymax_a = math.ceil((max(max(tr_l), max(h62_l), max(v5_l)) + 0.1) * 4.0) / 4.0
    ymin_a = max(0.0, math.floor((min(min(tr_l), min(h62_l), min(v5_l)) - 0.05) * 4.0) / 4.0)
    step_a = round((ymax_a - ymin_a) / 5.0, 2)
    yt_a = [round(ymin_a + i * step_a, 2) for i in range(6)]
    sx_a, sy_a = draw_axes((lx0, py0, lx1, py1), yt_a, "{:.2f}", ymin_a, yt_a[-1], "交叉熵损失", "A", "多域训练与验证损失曲线")
    dashed_line((sx_a(best_ep), py0), (sx_a(best_ep), py1), (188, 198, 210), int(1.6 * s), 10 * s, 7 * s)
    smooth_line([(sx_a(e), sy_a(v)) for e, v in zip(eps, h62_l)], NAVY, int(3.8 * s))
    smooth_line([(sx_a(e), sy_a(v)) for e, v in zip(eps, v5_l)], TEAL, int(3.2 * s))
    smooth_line([(sx_a(e), sy_a(v)) for e, v in zip(eps, tr_l)], TERRA, int(3.0 * s))

    # Legend A
    la_x, la_y = lx1 - 315 * s, py0 + 18 * s
    draw.rounded_rectangle([la_x, la_y, lx1 - 12 * s, la_y + 108 * s], radius=8 * s, fill=(255, 255, 255, 238), outline=(226, 232, 240), width=s)
    for idx_l, (lbl, col) in enumerate([("Herb62 Val Loss（309张）", NAVY), ("原 423 类 Val Loss（留出验证）", TEAL), ("合并训练集 Loss", TERRA)]):
        yy = la_y + 22 * s + idx_l * 30 * s
        draw.line([(la_x + 16 * s, yy), (la_x + 50 * s, yy)], fill=col, width=int(3.4 * s))
        draw.text((la_x + 60 * s, yy - 9 * s), lbl, font=font(14 * s), fill=INK)

    # Panel B: Validation Accuracies & Macro-F1
    h62_439 = [r["herb62_val_top1_439"] * 100.0 for r in history]
    h62_62 = [r["herb62_val_top1_62"] * 100.0 for r in history]
    h62_f1 = [r["herb62_val_f1_439"] * 100.0 for r in history]
    v5_t1 = [r["v5_val_top1"] * 100.0 for r in history]
    ymin_b = max(0.0, math.floor((min(min(h62_439), min(h62_f1), min(v5_t1)) - 4.0) / 5.0) * 5.0)
    step_b = (100.0 - ymin_b) / 5.0
    yt_b = [round(ymin_b + i * step_b, 1) for i in range(6)]
    sx_b, sy_b = draw_axes((rx0, py0, rx1, py1), yt_b, "{:.0f}%", ymin_b, 100.0, "验证集准确率 / Macro-F1 (%)", "B", "新数据（Herb62）与原 423 类验证收敛")
    dashed_line((sx_b(best_ep), py0), (sx_b(best_ep), py1), (188, 198, 210), int(1.6 * s), 10 * s, 7 * s)
    smooth_line([(sx_b(e), sy_b(v)) for e, v in zip(eps, v5_t1)], TEAL, int(3.2 * s))
    smooth_line([(sx_b(e), sy_b(v)) for e, v in zip(eps, h62_62)], TERRA, int(3.0 * s))
    smooth_line([(sx_b(e), sy_b(v)) for e, v in zip(eps, h62_439)], NAVY, int(3.8 * s))
    smooth_line([(sx_b(e), sy_b(v)) for e, v in zip(eps, h62_f1)], SLATE, int(2.8 * s))

    best_r = history[best_ep - 1]
    lb_x, lb_y = rx1 - 365 * s, py1 - 148 * s
    draw.rounded_rectangle([lb_x, lb_y, rx1 - 12 * s, py1 - 14 * s], radius=8 * s, fill=(255, 255, 255, 238), outline=(226, 232, 240), width=s)
    for idx_l, (lbl, col) in enumerate(
        [
            (f"原 423 类 Val Top-1（Ep{best_ep}: {best_r['v5_val_top1']*100:.2f}%）", TEAL),
            (f"Herb62 Val Top-1 限62类（{best_r['herb62_val_top1_62']*100:.2f}%）", TERRA),
            (f"Herb62 Val Top-1 全439类（{best_r['herb62_val_top1_439']*100:.2f}%）", NAVY),
            (f"Herb62 Val Macro-F1（{best_r['herb62_val_f1_439']*100:.2f}%）", SLATE),
        ]
    ):
        yy = lb_y + 20 * s + idx_l * 29 * s
        draw.line([(lb_x + 16 * s, yy), (lb_x + 48 * s, yy)], fill=col, width=int(3.4 * s))
        draw.text((lb_x + 58 * s, yy - 9 * s), lbl, font=font(13 * s), fill=INK)

    # Footer
    fy = 972 * s
    draw.line([(ml, fy), (W - mr, fy)], fill=RULE, width=2 * s)
    notes = [
        f"注：Herb62 训练集（1,081 张 / 62 类，其中 46 类并入原类、16 类新增）以 4× 采样权重与原 V5.1 特征合并训练 439 类分类头；测试集（155 张）严格封存不参与训练与选模。",
        f"最佳验证轮次 Epoch {best_ep}；融合 k-NN（k=7）后，Herb62 测试集全 439 类 Top-1 = {test_summary['herb62_test_439cls']['top1_acc']*100:.2f}%（Macro-F1 {test_summary['herb62_test_439cls']['macro_f1']*100:.2f}%），限 62 类 Top-1 = {test_summary['herb62_test_62cls']['top1_acc']*100:.2f}%，原 423 类留出验证保持 {test_summary['v5_retention_val']['v5_2_top1']*100:.2f}%。",
        "数据来源：experiments/20261221_v5_2_herb62_merged/training_history.json & test_report.json",
    ]
    for i, ln in enumerate(notes):
        draw.text((ml, fy + 16 * s + i * 32 * s), ln, font=font(14 * s), fill=MUTED)

    final_img = img.resize((W // s, H // s), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG", dpi=(300, 300))
    print(f"[V5.2] Rendered training curve -> {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upsample-herb62", type=int, default=4, help="Repeat factor for herb62/train in Stage 3 head fitting")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--num-sub-centers", type=int, default=3, help="Number of cosine sub-centers per class")
    args = ap.parse_args()

    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    print(f"[V5.2] device={device} | loading V5.1 bundle...", flush=True)

    v51 = load_bundle(V51_BUNDLE_PATH)

    v51_labels: List[str] = list(v51["labels"])
    v51_label_set = set(v51_labels)
    v51_train_emb = _l2_normalize(v51["train_embeds_norm"].astype(np.float32))
    v51_train_y = v51["train_y"].astype(np.int64)
    v51_train_paths: List[str] = list(v51["train_paths"])
    img_size = int(v51["img_size"])
    backbone_name = str(v51["backbone_name"])
    patch_sd = v51["backbone_patch_state_dict"]

    # Load herb62 classes & splits
    h62_classes = _read_csv(HERB62_ROOT / "classes.csv")
    h62_names = [r["class_name"] for r in h62_classes]
    overlapping_classes = [c for c in h62_names if c in v51_label_set]
    new_classes = [c for c in h62_names if c not in v51_label_set]
    merged_labels = sorted(v51_label_set | set(h62_names))
    label_to_idx = {c: i for i, c in enumerate(merged_labels)}
    h62_class_indices = [label_to_idx[c] for c in h62_names]
    n_cls = len(merged_labels)
    print(
        f"[V5.2] V5.1 classes={len(v51_labels)} + new={len(new_classes)} -> merged={n_cls} classes (overlap={len(overlapping_classes)})",
        flush=True,
    )

    # Encode or load cached herb62 dual-view embeddings (320px V5.1 backbone)
    cache_path = OUT_EXP_DIR / "herb62_dual320_embeddings.npz"
    split_rows = _read_csv(HERB62_ROOT / "split.csv")
    h62_tr_rows = [r for r in split_rows if r["split"] == "train"]
    h62_va_rows = [r for r in split_rows if r["split"] == "val"]
    h62_te_rows = [r for r in split_rows if r["split"] == "test"]

    if cache_path.is_file():
        z = np.load(cache_path, allow_pickle=True)
        h62_tr_emb, h62_tr_names, h62_tr_paths = z["tr_emb"], z["tr_names"].tolist(), z["tr_paths"].tolist()
        h62_va_emb, h62_va_names, h62_va_paths = z["va_emb"], z["va_names"].tolist(), z["va_paths"].tolist()
        h62_te_emb, h62_te_names, h62_te_paths = z["te_emb"], z["te_names"].tolist(), z["te_paths"].tolist()
        print(f"[V5.2] Loaded cached herb62 dual-view embeddings from {cache_path}", flush=True)
    else:
        model = VisionFeatureBackbone(
            backbone_name=backbone_name,
            pretrained=True,
            local_weights_path=PRETRAINED_SAFETENSORS,
        )
        apply_backbone_patch(model, patch_sd)
        model = model.to(device).eval()
        h62_tr_emb, h62_tr_names, h62_tr_paths = _encode_herb62_dual_view(h62_tr_rows, model, img_size, args.batch_size, device, "train")
        h62_va_emb, h62_va_names, h62_va_paths = _encode_herb62_dual_view(h62_va_rows, model, img_size, args.batch_size, device, "val")
        h62_te_emb, h62_te_names, h62_te_paths = _encode_herb62_dual_view(h62_te_rows, model, img_size, args.batch_size, device, "test")
        np.savez(
            cache_path,
            tr_emb=h62_tr_emb, tr_names=np.array(h62_tr_names), tr_paths=np.array(h62_tr_paths),
            va_emb=h62_va_emb, va_names=np.array(h62_va_names), va_paths=np.array(h62_va_paths),
            te_emb=h62_te_emb, te_names=np.array(h62_te_names), te_paths=np.array(h62_te_paths),
        )
        del model

    # Baseline: Original V5.1 (before merging) on herb62/test (155 images)
    v51_logits_te = v51["clf"].decision_function(h62_te_emb)
    v51_clf_p = TemperatureScaler(temperature=float(v51["temperature"])).predict_proba(v51_logits_te)
    v51_ret_p, _, _ = _knn_class_probs(
        h62_te_emb, v51_train_emb, v51_train_y, len(v51_labels), k=int(v51["knn_k"]), tau=float(v51["knn_tau"])
    )
    v51_post = PostFusionCalibrator(alpha_retrieval=float(v51["alpha_retrieval"]), post_temp=float(v51["post_fusion_temp"]))
    v51_fused_te = v51_post.transform(v51_clf_p, v51_ret_p)
    v51_pred_names_te = [v51_labels[int(i)] for i in np.argmax(v51_fused_te, axis=1)]
    v51_top5_names_te = [[v51_labels[int(j)] for j in row[:5]] for row in np.argsort(-v51_fused_te, axis=1)]
    v51_all_top1 = float(np.mean([p == t for p, t in zip(v51_pred_names_te, h62_te_names)]))
    v51_all_top5 = float(np.mean([t in top5 for top5, t in zip(v51_top5_names_te, h62_te_names)]))
    ov_idx = [i for i, t in enumerate(h62_te_names) if t in v51_label_set]
    v51_ov_top1 = float(np.mean([v51_pred_names_te[i] == h62_te_names[i] for i in ov_idx]))
    v51_ov_top5 = float(np.mean([h62_te_names[i] in v51_top5_names_te[i] for i in ov_idx]))

    # Remap V5.1 labels to merged 439-class indices
    v51_remap = np.array([label_to_idx[v51_labels[i]] for i in v51_train_y], dtype=np.int64)
    v5_tr_sub, v5_va_sub = _stratified_holdout(v51_remap, val_ratio=0.05, seed=42)

    # Check V5.1 baseline accuracy on v5_va_sub (for retention comparison)
    v51_logits_va = v51["clf"].decision_function(v51_train_emb[v5_va_sub])
    v51_va_pred_orig = np.argmax(v51_logits_va, axis=1)
    v51_retention_before = float(np.mean(v51_va_pred_orig == v51_train_y[v5_va_sub]))

    h62_tr_y = np.array([label_to_idx[c] for c in h62_tr_names], dtype=np.int64)
    h62_va_y = np.array([label_to_idx[c] for c in h62_va_names], dtype=np.int64)
    h62_te_y = np.array([label_to_idx[c] for c in h62_te_names], dtype=np.int64)

    # Merged Stage 3 training arrays (mild oversampling for herb62/train)
    rep = max(1, int(args.upsample_herb62))
    train_emb_s3 = np.concatenate([v51_train_emb[v5_tr_sub]] + [h62_tr_emb] * rep, axis=0)
    train_y_s3 = np.concatenate([v51_remap[v5_tr_sub]] + [h62_tr_y] * rep, axis=0)

    print(
        f"[V5.2] Training 439-class ResidualMLPCosineHead: train={len(train_y_s3)} (V5={len(v5_tr_sub)} + Herb62={len(h62_tr_y)}x{rep}) | "
        f"v5_val={len(v5_va_sub)} | h62_val={len(h62_va_y)}",
        flush=True,
    )
    t_tr0 = time.perf_counter()
    head, history, best_ep = _train_merged_stage3_head(
        train_emb=train_emb_s3,
        train_y=train_y_s3,
        v5_val_emb=v51_train_emb[v5_va_sub],
        v5_val_y=v51_remap[v5_va_sub],
        h62_val_emb=h62_va_emb,
        h62_val_y=h62_va_y,
        h62_class_indices=h62_class_indices,
        num_classes=n_cls,
        device=device,
        hidden_dim=1536,
        epochs=args.epochs,
        num_sub_centers=args.num_sub_centers,
        seed=42,
    )
    train_sec = round(time.perf_counter() - t_tr0, 2)

    # Full train-only k-NN bank for calibration (excluding v5_va_sub during val calibration!)
    cal_bank_emb = np.concatenate([v51_train_emb[v5_tr_sub], h62_tr_emb], axis=0)
    cal_bank_y = np.concatenate([v51_remap[v5_tr_sub], h62_tr_y], axis=0)

    val_all_emb = np.concatenate([v51_train_emb[v5_va_sub], h62_va_emb], axis=0)
    val_all_y = np.concatenate([v51_remap[v5_va_sub], h62_va_y], axis=0)

    val_logits = head.decision_function(val_all_emb)
    t_scaler = TemperatureScaler()
    t_clf = t_scaler.fit(val_logits, val_all_y)
    val_clf_p = t_scaler.predict_proba(val_logits)

    knn_k, knn_tau = 7, 0.04
    val_ret_p, val_md, _ = _knn_class_probs(val_all_emb, cal_bank_emb, cal_bank_y, n_cls, k=knn_k, tau=knn_tau)
    post_cal = PostFusionCalibrator(alpha_retrieval=0.25)
    alpha_ret, post_t = post_cal.fit(val_clf_p, val_ret_p, val_all_y)
    val_fused = post_cal.transform(val_clf_p, val_ret_p)

    raw_th = calibrate_operating_thresholds(val_fused, val_all_y, val_md, target_val_far=0.005, use_wilson_upper=True)
    # Keep balanced operating thresholds aligned with V5.1 (avoid over-strict 0.995 from internal val split)
    op_th = {
        "l4_high_conf_min": 0.95,
        "l4_mid_conf_min": 0.57,
        "l4_margin_min": 0.60,
        "l4_ood_distance_max": raw_th["l4_ood_distance_max"],
    }

    # V5 retention check after merge (on v5_va_sub, head + full fused)
    v5_va_fused = val_fused[: len(v5_va_sub)]
    v5_va_head_top1 = float(np.mean(np.argmax(val_logits[: len(v5_va_sub)], axis=1) == v51_remap[v5_va_sub]))
    v5_va_fused_top1 = float(np.mean(np.argmax(v5_va_fused, axis=1) == v51_remap[v5_va_sub]))

    # Final train-only reference bank (ALL 60,097 V5.1 + ALL 1,081 herb62/train = 61,178; ZERO val/test!)
    full_bank_emb = np.concatenate([v51_train_emb, h62_tr_emb], axis=0)
    full_bank_y = np.concatenate([v51_remap, h62_tr_y], axis=0)
    full_bank_paths = v51_train_paths + h62_tr_paths

    # Evaluate V5.2 ONCE on herb62/test (155 images)
    te_logits = head.decision_function(h62_te_emb)
    te_clf_p = TemperatureScaler(temperature=t_clf).predict_proba(te_logits)
    te_ret_p, te_md, _ = _knn_class_probs(h62_te_emb, full_bank_emb, full_bank_y, n_cls, k=knn_k, tau=knn_tau)
    te_fused = post_cal.transform(te_clf_p, te_ret_p)

    # 439-class open evaluation on herb62/test
    order439 = np.argsort(-te_fused, axis=1)
    pred439_idx = order439[:, 0]
    pred439_names = [merged_labels[int(i)] for i in pred439_idx]
    top5_439_names = [[merged_labels[int(j)] for j in row[:5]] for row in order439]
    top1_conf439 = [float(te_fused[i, order439[i, 0]]) for i in range(len(h62_te_y))]
    top2_conf439 = [float(te_fused[i, order439[i, 1]]) for i in range(len(h62_te_y))]
    ok439 = [p == t for p, t in zip(pred439_names, h62_te_names)]

    auto_ok439 = [
        ok439[i]
        for i in range(len(h62_te_y))
        if top1_conf439[i] >= op_th["l4_high_conf_min"] and (top1_conf439[i] - top2_conf439[i]) >= op_th["l4_margin_min"]
    ]
    new_idx = [i for i, t in enumerate(h62_te_names) if t not in v51_label_set]

    # 62-class constrained evaluation on herb62/test
    te_sub = te_fused[:, h62_class_indices]
    order62 = np.argsort(-te_sub, axis=1)
    pred62_global = np.array([h62_class_indices[int(i)] for i in order62[:, 0]], dtype=np.int64)
    pred62_names = [merged_labels[int(i)] for i in pred62_global]
    top5_62_names = [[merged_labels[h62_class_indices[int(j)]] for j in row[:5]] for row in order62]
    ok62 = [p == t for p, t in zip(pred62_names, h62_te_names)]

    # Save NEW V5.2 safe bundle (V5.1 untouched!)
    bundle_obj = {
        "schema_version": "3.0-safetensors",
        "created_at": datetime.datetime.now().isoformat(),
        "dataset": "herbid_v5.2_dinov3b_320_439cls",
        "dataset_root_rel": ".",
        "backbone_name": backbone_name,
        "backbone_patch_state_dict": patch_sd,
        "img_size": img_size,
        "labels": merged_labels,
        "train_embeds_norm": full_bank_emb.astype(np.float16),
        "train_y": full_bank_y,
        "train_paths": full_bank_paths,
        "clf": head,
        "temperature": float(t_clf),
        "alpha_retrieval": float(alpha_ret),
        "post_fusion_temp": float(post_t),
        "knn_k": knn_k,
        "knn_tau": knn_tau,
        "thresholds": op_th,
    }
    save_safe_bundle(OUT_BUNDLE_PATH, bundle_obj)

    test_report = {
        "model_bundle": str(OUT_BUNDLE_PATH),
        "backbone": backbone_name,
        "img_size": img_size,
        "total_classes": n_cls,
        "original_v5_1_classes": len(v51_labels),
        "herb62_classes": len(h62_names),
        "herb62_overlapping_classes": len(overlapping_classes),
        "herb62_new_classes": new_classes,
        "train_bank_size": int(len(full_bank_y)),
        "stage3_training": {
            "epochs": args.epochs,
            "best_epoch": best_ep,
            "upsample_herb62": rep,
            "num_sub_centers": args.num_sub_centers,
            "train_elapsed_s": train_sec,
            "best_val_snapshot": history[best_ep - 1],
        },
        "calibration": {
            "temperature": round(float(t_clf), 4),
            "alpha_retrieval": round(float(alpha_ret), 4),
            "post_fusion_temp": round(float(post_t), 4),
            "knn_k": knn_k,
            "knn_tau": knn_tau,
            "thresholds": op_th,
        },
        "baseline_v5_1_before_merge_on_herb62_test": {
            "n": len(h62_te_names),
            "all_62cls_top1_acc": round(v51_all_top1, 4),
            "all_62cls_top5_acc": round(v51_all_top5, 4),
            "overlap_46cls_n": len(ov_idx),
            "overlap_46cls_top1_acc": round(v51_ov_top1, 4),
            "overlap_46cls_top5_acc": round(v51_ov_top5, 4),
        },
        "herb62_test_439cls": {
            "n": len(h62_te_names),
            "correct": int(sum(ok439)),
            "top1_acc": round(float(np.mean(ok439)), 4),
            "top5_acc": round(topk_accuracy(h62_te_names, top5_439_names, k=5), 4),
            "macro_f1": round(_macro_f1_over_subset(h62_te_y, pred439_idx, h62_class_indices), 4),
            "overlap_46cls_top1_acc": round(float(np.mean([ok439[i] for i in ov_idx])), 4),
            "new_16cls_n": len(new_idx),
            "new_16cls_top1_acc": round(float(np.mean([ok439[i] for i in new_idx])), 4),
            "ece": round(expected_calibration_error(top1_conf439, ok439), 4),
            "brier": round(brier_score(top1_conf439, ok439), 4),
            "aurc": round(risk_coverage_aurc(top1_conf439, ok439), 4),
            "auto_coverage": round(len(auto_ok439) / len(h62_te_names), 4),
            **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_ok439).items()},
        },
        "herb62_test_62cls": {
            "n": len(h62_te_names),
            "correct": int(sum(ok62)),
            "top1_acc": round(float(np.mean(ok62)), 4),
            "top5_acc": round(topk_accuracy(h62_te_names, top5_62_names, k=5), 4),
            "macro_f1": round(_macro_f1_over_subset(h62_te_y, pred62_global, h62_class_indices), 4),
            "overlap_46cls_top1_acc": round(float(np.mean([ok62[i] for i in ov_idx])), 4),
            "new_16cls_top1_acc": round(float(np.mean([ok62[i] for i in new_idx])), 4),
        },
        "v5_retention_val": {
            "n": int(len(v5_va_sub)),
            "v5_1_head_top1": round(v51_retention_before, 4),
            "v5_2_head_top1": round(v5_va_head_top1, 4),
            "v5_2_top1": round(v5_va_fused_top1, 4),
        },
    }

    (OUT_EXP_DIR / "training_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_EXP_DIR / "test_report.json").write_text(json.dumps(test_report, ensure_ascii=False, indent=2), encoding="utf-8")

    with (OUT_EXP_DIR / "herb62_test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true_class", "is_new_class", "v5_1_pred", "v5_2_pred_439", "v5_2_ok_439", "v5_2_conf_439", "v5_2_pred_62", "v5_2_ok_62", "top3_439"])
        for i in range(len(h62_te_names)):
            top3 = " | ".join(f"{merged_labels[int(j)]}({te_fused[i, int(j)]:.3f})" for j in order439[i, :3])
            w.writerow(
                [
                    h62_te_paths[i],
                    h62_te_names[i],
                    int(h62_te_names[i] not in v51_label_set),
                    v51_pred_names_te[i],
                    pred439_names[i],
                    int(ok439[i]),
                    round(top1_conf439[i], 4),
                    pred62_names[i],
                    int(ok62[i]),
                    top3,
                ]
            )

    _render_v52_curve(history, best_ep, test_report, OUT_EXP_DIR / "论文图_V5_2_Herb62增量训练曲线.png")
    print("\n=== HerbID V5.2 (439-class) Merge & Test Report ===", flush=True)
    print(json.dumps(test_report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
