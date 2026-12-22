"""Run real V5.1 Stage 3 ResidualMLPCosineHead training and plot publication-grade curves.

Reads the cached V5.1 dual-view embeddings from
`models/herbid_v5.1_dinov3b_320_423cls/` (read-only),
performs a deterministic stratified 90%/10% train/val split across all 423 classes,
trains the exact Stage 3 `ResidualMLPCosineHead` (hidden_dim=1536, 30 epochs,
AdamW + CosineAnnealingLR + Logit Adjustment tau=0.35), saves the epoch-by-epoch
history JSON, and renders a high-resolution publication-style PNG figure.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from herbid.vision.bundle_io import load_bundle

BUNDLE_PATH = PROJECT_ROOT / "models" / "herbid_v5.1_dinov3b_320_423cls"
OUT_DIR = PROJECT_ROOT / "experiments" / "20261206_v5_1_dinov3_320_r16_lora_wise70"
HISTORY_PATH = OUT_DIR / "stage3_training_history.json"
FIG_PATH = OUT_DIR / "论文图_V5_1_Stage3训练曲线.png"

FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(2.0 * tp / denom)
    return float(np.mean(f1s)) if f1s else 0.0


def _stratified_split(y: np.ndarray, val_ratio: float = 0.10, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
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


def run_stage3_training(
    seed: int = 42,
    hidden_dim: int = 1536,
    epochs: int = 30,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-4,
    dropout: float = 0.30,
    label_smoothing: float = 0.03,
    logit_adj_tau: float = 0.35,
    res_alpha: float = 0.5,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    bundle = load_bundle(BUNDLE_PATH)

    emb_all = _l2_normalize(bundle["train_embeds_norm"].astype(np.float32))
    y_all = bundle["train_y"].astype(np.int64)
    labels = bundle["labels"]
    num_classes = len(labels)

    tr_idx, va_idx = _stratified_split(y_all, val_ratio=0.10, seed=seed)
    train_emb, train_y = emb_all[tr_idx], y_all[tr_idx]
    val_emb, val_y = emb_all[va_idx], y_all[va_idx]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(
        f"[Stage3] device={device} | total={len(y_all)} | train={len(train_y)} | val={len(val_y)} | classes={num_classes}",
        flush=True,
    )

    dim = train_emb.shape[1]
    init_w = np.zeros((num_classes, dim), dtype=np.float32)
    counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    for c in range(num_classes):
        mask = train_y == c
        if np.any(mask):
            init_w[c] = _l2_normalize(np.mean(train_emb[mask], axis=0))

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

    x_tr = torch.from_numpy(train_emb)
    y_tr = torch.from_numpy(train_y)
    x_va = torch.from_numpy(val_emb).to(device)
    y_va_t = torch.from_numpy(val_y).to(device)
    n_tr = len(train_emb)

    def _forward(xb: torch.Tensor, training: bool) -> torch.Tensor:
        h = ln(xb)
        h = torch.nn.functional.gelu(fc1(h))
        if training:
            h = drop(h)
        delta = fc2(h)
        adapted = torch.nn.functional.normalize(xb + res_alpha * delta, dim=1)
        w_norm = torch.nn.functional.normalize(cls_weight, dim=1)
        scale = torch.clamp(log_scale.exp(), 4.0, 40.0)
        return scale * (adapted @ w_norm.T)

    @torch.no_grad()
    def _eval_val() -> Tuple[float, float, float, float]:
        ln.eval()
        fc1.eval()
        fc2.eval()
        logits = _forward(x_va, training=False)
        va_loss = float(loss_fn(logits, y_va_t).item())
        top5 = torch.topk(logits, k=5, dim=1).indices.cpu().numpy()
        preds = top5[:, 0]
        va_top1 = float(np.mean(preds == val_y))
        va_top5 = float(np.mean(np.any(top5 == val_y[:, None], axis=1)))
        va_f1 = _macro_f1_np(val_y, preds, num_classes)
        return va_loss, va_top1, va_top5, va_f1

    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    # Epoch 0: prototype-initialized baseline before gradient updates
    va_loss0, va_top1_0, va_top5_0, va_f1_0 = _eval_val()
    print(
        f"[ep 00/{epochs}] init | val_loss={va_loss0:.4f} | val_top1={va_top1_0:.4f} | val_top5={va_top5_0:.4f} | val_f1={va_f1_0:.4f}",
        flush=True,
    )

    best_val_top1 = -1.0
    best_epoch = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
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
        tr_loss = tot_loss / n_tr
        tr_top1 = tr_correct / n_tr
        va_loss, va_top1, va_top5, va_f1 = _eval_val()
        scale_val = float(torch.clamp(log_scale.detach().exp(), 4.0, 40.0).cpu().item())

        if va_top1 > best_val_top1:
            best_val_top1 = va_top1
            best_epoch = ep

        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss, 5),
            "val_loss": round(va_loss, 5),
            "train_top1": round(tr_top1, 5),
            "val_top1": round(va_top1, 5),
            "val_top5": round(va_top5, 5),
            "val_macro_f1": round(va_f1, 5),
            "lr": round(cur_lr, 8),
            "logit_scale": round(scale_val, 4),
            "elapsed_s": round(time.perf_counter() - ep_t0, 2),
        }
        history.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[ep {ep:02d}/{epochs}] tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | tr_top1={tr_top1:.4f} | va_top1={va_top1:.4f} | va_f1={va_f1:.4f} | scale={scale_val:.2f} | lr={cur_lr:.2e}",
                flush=True,
            )

    total_sec = round(time.perf_counter() - t_start, 2)
    payload = {
        "experiment": "v5_1_dinov3_320_r16_lora_wise70_stage3_repro",
        "backbone": bundle["backbone_name"],
        "img_size": bundle["img_size"],
        "num_classes": num_classes,
        "total_cached_train_embeds": int(len(y_all)),
        "split": {"train": int(len(train_y)), "val": int(len(val_y)), "val_ratio": 0.10, "stratified": True, "seed": seed},
        "hyperparams": {
            "head": f"ResidualMLPCosineHead(hidden={hidden_dim})",
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "CosineAnnealingLR",
            "dropout": dropout,
            "label_smoothing": label_smoothing,
            "logit_adj_tau": logit_adj_tau,
            "res_alpha": res_alpha,
        },
        "init_epoch0": {
            "val_loss": round(va_loss0, 5),
            "val_top1": round(va_top1_0, 5),
            "val_top5": round(va_top5_0, 5),
            "val_macro_f1": round(va_f1_0, 5),
            "logit_scale": 16.0,
        },
        "best_epoch": best_epoch,
        "best_val_top1": round(best_val_top1, 5),
        "total_elapsed_s": total_sec,
        "history": history,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage3] Saved real history -> {HISTORY_PATH} (best ep={best_epoch}, val_top1={best_val_top1:.4f}, {total_sec}s)", flush=True)
    return payload


# ---------------------------------------------------------------------------
# High-DPI Supersampled Publication Figure Renderer (Pillow + Hiragino Sans GB)
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size, index=(2 if bold else 0))


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    fill: Tuple[int, int, int],
    width: int,
    dash: float = 14.0,
    gap: float = 10.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    fill: Tuple[int, int, int],
    width: int,
    dash: float = 18.0,
    gap: float = 12.0,
) -> None:
    if len(pts) < 2:
        return
    rem = 0.0
    drawing = True
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-6:
            continue
        ux, uy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
        pos = 0.0
        while pos < seg_len:
            step_len = (dash if drawing else gap) - rem
            nxt = min(pos + step_len, seg_len)
            if drawing:
                draw.line(
                    [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * nxt, y0 + uy * nxt)],
                    fill=fill,
                    width=width,
                )
            consumed = nxt - pos
            if consumed + rem >= (dash if drawing else gap) - 1e-6:
                drawing = not drawing
                rem = 0.0
            else:
                rem += consumed
            pos = nxt


def _draw_smooth_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Tuple[float, float]],
    fill: Tuple[int, int, int],
    width: int,
) -> None:
    if len(pts) < 2:
        return
    draw.line(list(pts), fill=fill, width=width, joint="curve")
    r = width / 2.0
    for x, y in pts:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> Tuple[int, int]:
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def _draw_panel_axes(
    draw: ImageDraw.ImageDraw,
    box: Tuple[int, int, int, int],
    x_ticks: Sequence[int],
    y_ticks: Sequence[float],
    y_fmt: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_label: str,
    y_label: str,
    panel_code: str,
    panel_title: str,
    s: int,
) -> Tuple[Any, Any]:
    x0, y0, x1, y1 = box
    col_ink = (28, 36, 48)
    col_muted = (102, 114, 128)
    col_grid = (232, 237, 242)
    col_axis = (176, 186, 198)

    f_code = _font(22 * s, bold=True)
    f_ptitle = _font(22 * s, bold=False)
    f_tick = _font(15 * s, bold=False)
    f_ax = _font(16 * s, bold=False)

    # Panel title above plot box
    code_w, _ = _text_size(draw, panel_code, f_code)
    draw.text((x0 - 44 * s, y0 - 54 * s), panel_code, font=f_code, fill=(44, 80, 112))
    draw.text((x0 - 44 * s + code_w + 12 * s, y0 - 54 * s), panel_title, font=f_ptitle, fill=col_ink)

    def sx(xv: float) -> float:
        return x0 + (xv - x_min) / max(1e-12, x_max - x_min) * (x1 - x0)

    def sy(yv: float) -> float:
        return y1 - (yv - y_min) / max(1e-12, y_max - y_min) * (y1 - y0)

    # Horizontal gridlines & y ticks
    for yv in y_ticks:
        py = sy(yv)
        draw.line([(x0, py), (x1, py)], fill=col_grid, width=max(1, int(1.3 * s)))
        lbl = y_fmt.format(yv)
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((x0 - tw - 14 * s, py - th / 2 - 2 * s), lbl, font=f_tick, fill=col_muted)

    # Vertical faint gridlines & x ticks
    for xv in x_ticks:
        px = sx(xv)
        draw.line([(px, y0), (px, y1)], fill=(242, 245, 248), width=max(1, int(1.0 * s)))
        draw.line([(px, y1), (px, y1 + 6 * s)], fill=col_axis, width=max(1, int(1.5 * s)))
        lbl = str(xv)
        tw, _ = _text_size(draw, lbl, f_tick)
        draw.text((px - tw / 2, y1 + 11 * s), lbl, font=f_tick, fill=col_muted)

    # Clean L-frame axes (left + bottom)
    draw.line([(x0, y0), (x0, y1)], fill=col_axis, width=max(1, int(1.8 * s)))
    draw.line([(x0, y1), (x1, y1)], fill=col_axis, width=max(1, int(1.8 * s)))

    # Axis labels
    xlw, _ = _text_size(draw, x_label, f_ax)
    draw.text(((x0 + x1) / 2 - xlw / 2, y1 + 42 * s), x_label, font=f_ax, fill=col_muted)
    draw.text((x0, y0 - 24 * s), y_label, font=_font(14 * s), fill=col_muted)

    return sx, sy


def render_training_curve_figure(payload: Dict[str, Any], out_path: Path) -> None:
    # 2x supersampling for razor-sharp anti-aliasing
    s = 2
    W, H = 2200 * s, 1420 * s
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    hist = payload["history"]
    epochs = [r["epoch"] for r in hist]
    tr_loss = [r["train_loss"] for r in hist]
    va_loss = [r["val_loss"] for r in hist]
    tr_top1 = [r["train_top1"] * 100.0 for r in hist]
    va_top1 = [r["val_top1"] * 100.0 for r in hist]
    va_top5 = [r["val_top5"] * 100.0 for r in hist]
    va_f1 = [r["val_macro_f1"] * 100.0 for r in hist]
    lrs = [r["lr"] * 1e3 for r in hist]  # in 1e-3
    scales = [r["logit_scale"] for r in hist]

    best_ep = int(payload["best_epoch"])
    best_rec = hist[best_ep - 1]

    # Palette harmonized with 论文图_视觉模型基准比较.png
    NAVY = (44, 80, 112)       # #2c5070 — primary validation curve
    TEAL = (45, 134, 134)      # #2d8686 — Val Top-5 / scale
    TERRA = (196, 94, 58)      # #c45e3a — Train curve / warm contrast
    SLATE = (130, 146, 162)    # #8292a2 — Macro-F1 / secondary
    INK = (26, 34, 44)
    MUTED = (104, 116, 130)
    RULE = (218, 224, 232)

    # Header
    margin_l = 100 * s
    margin_r = 90 * s
    draw.text((margin_l, 54 * s), "HerbID V5.1 Stage 3 分类头训练收敛曲线", font=_font(36 * s, bold=True), fill=INK)
    subtitle = (
        f"主干特征：DINOv3-Base @ 320px (Top-6 LoRA r=16, WiSE-FT λ=0.70) ｜ "
        f"分类头：ResidualMLPCosineHead (d=1536, τ=0.35) ｜ "
        f"423 类（内部 90%/10% 分层划分：{payload['split']['train']:,} 训练 / {payload['split']['val']:,} 验证）"
    )
    draw.text((margin_l, 108 * s), subtitle, font=_font(17 * s, bold=False), fill=MUTED)
    draw.line([(margin_l, 148 * s), (W - margin_r, 148 * s)], fill=RULE, width=2 * s)

    # Summary KPI strip (top-right subtle pills)
    kpi_text = (
        f"最佳验证轮次 Epoch {best_ep}  ·  "
        f"Val Top-1 {best_rec['val_top1']*100:.2f}%  ·  "
        f"Val Top-5 {best_rec['val_top5']*100:.2f}%  ·  "
        f"Val Macro-F1 {best_rec['val_macro_f1']*100:.2f}%"
    )
    kw, kh = _text_size(draw, kpi_text, _font(15 * s, bold=True))
    px1 = W - margin_r
    px0 = px1 - kw - 32 * s
    py0 = 58 * s
    py1 = py0 + kh + 20 * s
    draw.rounded_rectangle([px0, py0, px1, py1], radius=8 * s, fill=(241, 245, 249), outline=(212, 222, 234), width=s)
    draw.text((px0 + 16 * s, py0 + 9 * s), kpi_text, font=_font(15 * s, bold=True), fill=NAVY)

    # Layout boxes: Top row (2 large panels A & B), Bottom row (2 compact panels C & D)
    col_gap = 120 * s
    left_x0 = margin_l + 68 * s
    panel_w = (W - margin_l - margin_r - 68 * s - col_gap - 44 * s) // 2
    left_x1 = left_x0 + panel_w
    right_x0 = left_x1 + col_gap + 44 * s
    right_x1 = right_x0 + panel_w

    top_y0, top_y1 = 238 * s, 745 * s
    bot_y0, bot_y1 = 895 * s, 1175 * s

    x_ticks = [1, 5, 10, 15, 20, 25, 30]

    # ------------------------------------------------------------------
    # Panel A: Training & Validation Loss
    # ------------------------------------------------------------------
    loss_max_raw = max(max(tr_loss), max(va_loss))
    loss_min_raw = min(min(tr_loss), min(va_loss))
    y_top_a = math.ceil((loss_max_raw + 0.08) * 5.0) / 5.0
    y_bot_a = max(0.0, math.floor((loss_min_raw - 0.05) * 5.0) / 5.0)
    step_a = round((y_top_a - y_bot_a) / 5.0, 2)
    y_ticks_a = [round(y_bot_a + i * step_a, 2) for i in range(6)]
    y_top_a = y_ticks_a[-1]

    sx_a, sy_a = _draw_panel_axes(
        draw,
        (left_x0, top_y0, left_x1, top_y1),
        x_ticks,
        y_ticks_a,
        "{:.2f}",
        1,
        30,
        y_bot_a,
        y_top_a,
        "训练轮次 (Epoch)",
        "交叉熵损失 (Label Smoothing = 0.03)",
        "A",
        "训练与验证损失曲线",
        s,
    )

    # Best epoch vertical reference line
    bx_a = sx_a(best_ep)
    _draw_dashed_line(draw, (bx_a, top_y0), (bx_a, top_y1), (188, 198, 210), width=int(1.6 * s), dash=10 * s, gap=7 * s)

    pts_tr_loss = [(sx_a(e), sy_a(v)) for e, v in zip(epochs, tr_loss)]
    pts_va_loss = [(sx_a(e), sy_a(v)) for e, v in zip(epochs, va_loss)]

    # Subtle shaded area under Val Loss
    poly_va_loss = pts_va_loss + [(pts_va_loss[-1][0], top_y1), (pts_va_loss[0][0], top_y1)]
    draw.polygon(poly_va_loss, fill=(44, 80, 112, 16))

    _draw_dashed_polyline(draw, pts_tr_loss, TERRA, width=int(3.2 * s), dash=14 * s, gap=8 * s)
    _draw_smooth_polyline(draw, pts_va_loss, NAVY, width=int(3.8 * s))

    # Markers every 5 epochs + epoch 1 + best epoch
    mark_eps = {1, 5, 10, 15, 20, 25, 30, best_ep}
    for e, tr_v, va_v in zip(epochs, tr_loss, va_loss):
        if e in mark_eps:
            r = 5.0 * s if e != best_ep else 7.0 * s
            x, y = sx_a(e), sy_a(va_v)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=NAVY, width=int(2.6 * s))
            r2 = 4.2 * s
            xt, yt = sx_a(e), sy_a(tr_v)
            draw.ellipse([xt - r2, yt - r2, xt + r2, yt + r2], fill=TERRA)

    # Callout for best epoch on Panel A
    callout_a = f"Best Ep {best_ep}: Val {best_rec['val_loss']:.3f} / Train {best_rec['train_loss']:.3f}"
    cw, ch = _text_size(draw, callout_a, _font(14 * s, bold=True))
    cx = min(bx_a - cw / 2, left_x1 - cw - 12 * s)
    cx = max(cx, left_x0 + 12 * s)
    cy = sy_a(best_rec["val_loss"]) - 46 * s
    if cy < top_y0 + 10 * s:
        cy = sy_a(best_rec["val_loss"]) + 24 * s
    draw.rounded_rectangle(
        [cx - 10 * s, cy - 6 * s, cx + cw + 10 * s, cy + ch + 8 * s],
        radius=6 * s,
        fill=(255, 255, 255, 235),
        outline=(200, 212, 224),
        width=s,
    )
    draw.text((cx, cy), callout_a, font=_font(14 * s, bold=True), fill=NAVY)

    # Legend A (top-right inside Panel A)
    lx_a, ly_a = left_x1 - 295 * s, top_y0 + 18 * s
    draw.rounded_rectangle(
        [lx_a, ly_a, left_x1 - 12 * s, ly_a + 78 * s],
        radius=8 * s,
        fill=(255, 255, 255, 235),
        outline=(226, 232, 240),
        width=s,
    )
    draw.line([(lx_a + 16 * s, ly_a + 24 * s), (lx_a + 52 * s, ly_a + 24 * s)], fill=NAVY, width=int(3.6 * s))
    draw.text((lx_a + 64 * s, ly_a + 14 * s), "Val Loss（验证集）", font=_font(15 * s), fill=INK)
    _draw_dashed_line(draw, (lx_a + 16 * s, ly_a + 54 * s), (lx_a + 52 * s, ly_a + 54 * s), TERRA, width=int(3.2 * s), dash=9 * s, gap=5 * s)
    draw.text((lx_a + 64 * s, ly_a + 44 * s), "Train Loss（含 Logit Adj）", font=_font(15 * s), fill=INK)

    # ------------------------------------------------------------------
    # Panel B: Validation & Training Accuracy / Macro-F1
    # ------------------------------------------------------------------
    acc_min_raw = min(min(tr_top1), min(va_top1), min(va_f1))
    y_bot_b = max(0.0, math.floor((acc_min_raw - 3.0) / 5.0) * 5.0)
    y_top_b = 100.0
    n_steps_b = 5
    step_b = (y_top_b - y_bot_b) / n_steps_b
    y_ticks_b = [round(y_bot_b + i * step_b, 1) for i in range(n_steps_b + 1)]

    sx_b, sy_b = _draw_panel_axes(
        draw,
        (right_x0, top_y0, right_x1, top_y1),
        x_ticks,
        y_ticks_b,
        "{:.0f}%",
        1,
        30,
        y_bot_b,
        y_top_b,
        "训练轮次 (Epoch)",
        "准确率 / Macro-F1 (%)",
        "B",
        "分类准确率与宏平均 F1 曲线",
        s,
    )

    bx_b = sx_b(best_ep)
    _draw_dashed_line(draw, (bx_b, top_y0), (bx_b, top_y1), (188, 198, 210), width=int(1.6 * s), dash=10 * s, gap=7 * s)

    pts_va_t5 = [(sx_b(e), sy_b(v)) for e, v in zip(epochs, va_top5)]
    pts_tr_t1 = [(sx_b(e), sy_b(v)) for e, v in zip(epochs, tr_top1)]
    pts_va_t1 = [(sx_b(e), sy_b(v)) for e, v in zip(epochs, va_top1)]
    pts_va_f1 = [(sx_b(e), sy_b(v)) for e, v in zip(epochs, va_f1)]

    _draw_smooth_polyline(draw, pts_va_t5, TEAL, width=int(3.0 * s))
    _draw_dashed_polyline(draw, pts_tr_t1, TERRA, width=int(2.8 * s), dash=13 * s, gap=8 * s)
    _draw_smooth_polyline(draw, pts_va_f1, SLATE, width=int(3.0 * s))
    _draw_smooth_polyline(draw, pts_va_t1, NAVY, width=int(4.0 * s))

    for e, v1, v5, vf in zip(epochs, va_top1, va_top5, va_f1):
        if e in mark_eps:
            r = 5.0 * s if e != best_ep else 7.2 * s
            x, y = sx_b(e), sy_b(v1)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255), outline=NAVY, width=int(2.6 * s))
            if e == best_ep:
                x5, y5 = sx_b(e), sy_b(v5)
                draw.ellipse([x5 - 5.5 * s, y5 - 5.5 * s, x5 + 5.5 * s, y5 + 5.5 * s], fill=(255, 255, 255), outline=TEAL, width=int(2.2 * s))
                xf, yf = sx_b(e), sy_b(vf)
                draw.ellipse([xf - 5.5 * s, yf - 5.5 * s, xf + 5.5 * s, yf + 5.5 * s], fill=(255, 255, 255), outline=SLATE, width=int(2.2 * s))

    # Best callout on Panel B
    callout_b = f"Best Ep {best_ep}: Top-1 {best_rec['val_top1']*100:.2f}% | F1 {best_rec['val_macro_f1']*100:.2f}%"
    cwb, chb = _text_size(draw, callout_b, _font(14 * s, bold=True))
    cxb = min(bx_b - cwb / 2, right_x1 - cwb - 12 * s)
    cxb = max(cxb, right_x0 + 12 * s)
    cyb = sy_b(best_rec["val_macro_f1"] * 100.0) + 28 * s
    if cyb + chb > top_y1 - 120 * s:
        cyb = sy_b(best_rec["val_top1"] * 100.0) + 26 * s
    draw.rounded_rectangle(
        [cxb - 10 * s, cyb - 6 * s, cxb + cwb + 10 * s, cyb + chb + 8 * s],
        radius=6 * s,
        fill=(255, 255, 255, 235),
        outline=(200, 212, 224),
        width=s,
    )
    draw.text((cxb, cyb), callout_b, font=_font(14 * s, bold=True), fill=NAVY)

    # Legend B (bottom-right inside Panel B)
    lx_b, ly_b = right_x1 - 280 * s, top_y1 - 146 * s
    draw.rounded_rectangle(
        [lx_b, ly_b, right_x1 - 12 * s, top_y1 - 14 * s],
        radius=8 * s,
        fill=(255, 255, 255, 238),
        outline=(226, 232, 240),
        width=s,
    )
    legend_b_items = [
        ("Val Top-5 准确率", TEAL, False),
        ("Val Top-1 准确率（主指标）", NAVY, False),
        ("Val Macro-F1（423 类）", SLATE, False),
        ("Train Top-1 准确率", TERRA, True),
    ]
    for idx_l, (lbl, col, dashed) in enumerate(legend_b_items):
        yy = ly_b + 20 * s + idx_l * 29 * s
        if dashed:
            _draw_dashed_line(draw, (lx_b + 16 * s, yy), (lx_b + 50 * s, yy), col, width=int(3.0 * s), dash=9 * s, gap=5 * s)
        else:
            draw.line([(lx_b + 16 * s, yy), (lx_b + 50 * s, yy)], fill=col, width=int(3.4 * s))
        draw.text((lx_b + 60 * s, yy - 9 * s), lbl, font=_font(14 * s), fill=INK)

    # ------------------------------------------------------------------
    # Panel C: Cosine Annealing Learning Rate
    # ------------------------------------------------------------------
    sx_c, sy_c = _draw_panel_axes(
        draw,
        (left_x0, bot_y0, left_x1, bot_y1),
        x_ticks,
        [0.0, 0.5, 1.0, 1.5],
        "{:.1f}",
        1,
        30,
        0.0,
        1.5,
        "训练轮次 (Epoch)",
        "学习率 (× 1e-3)",
        "C",
        "余弦退火学习率调度 (CosineAnnealingLR)",
        s,
    )
    pts_lr = [(sx_c(e), sy_c(v)) for e, v in zip(epochs, lrs)]
    draw.polygon(pts_lr + [(pts_lr[-1][0], bot_y1), (pts_lr[0][0], bot_y1)], fill=(44, 80, 112, 22))
    _draw_smooth_polyline(draw, pts_lr, NAVY, width=int(3.2 * s))
    _draw_dashed_line(draw, (sx_c(best_ep), bot_y0), (sx_c(best_ep), bot_y1), (188, 198, 210), width=int(1.4 * s), dash=9 * s, gap=6 * s)
    lr_note = f"初始 LR = 1.50e-3 → 末轮 {hist[-1]['lr']:.2e}"
    lr_nw, _ = _text_size(draw, lr_note, _font(14 * s))
    draw.text(
        (left_x1 - lr_nw - 12 * s, bot_y0 + 18 * s),
        lr_note,
        font=_font(14 * s),
        fill=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel D: Learnable Cosine Scale s
    # ------------------------------------------------------------------
    sc_min = math.floor(min(scales) - 0.5)
    sc_max = math.ceil(max(scales) + 0.5)
    sc_span = max(2.0, sc_max - sc_min)
    sc_step = max(0.5, round(sc_span / 4.0, 1))
    y_ticks_d = [round(sc_min + i * sc_step, 1) for i in range(5)]
    sc_max = y_ticks_d[-1]

    sx_d, sy_d = _draw_panel_axes(
        draw,
        (right_x0, bot_y0, right_x1, bot_y1),
        x_ticks,
        y_ticks_d,
        "{:.1f}",
        1,
        30,
        sc_min,
        sc_max,
        "训练轮次 (Epoch)",
        "余弦温度尺度 s = exp(log_scale)",
        "D",
        "余弦分类头可学习尺度因子演化",
        s,
    )
    pts_sc = [(sx_d(e), sy_d(v)) for e, v in zip(epochs, scales)]
    draw.polygon(pts_sc + [(pts_sc[-1][0], bot_y1), (pts_sc[0][0], bot_y1)], fill=(45, 134, 134, 22))
    _draw_smooth_polyline(draw, pts_sc, TEAL, width=int(3.2 * s))
    _draw_dashed_line(draw, (sx_d(best_ep), bot_y0), (sx_d(best_ep), bot_y1), (188, 198, 210), width=int(1.4 * s), dash=9 * s, gap=6 * s)
    draw.text(
        (right_x0 + 18 * s, bot_y0 + 18 * s),
        f"初值 16.00 → Ep {best_ep}: {best_rec['logit_scale']:.2f} → Ep 30: {scales[-1]:.2f}",
        font=_font(14 * s),
        fill=MUTED,
    )

    # ------------------------------------------------------------------
    # Footer (Academic Provenance & Caveats)
    # ------------------------------------------------------------------
    foot_y = 1268 * s
    draw.line([(margin_l, foot_y), (W - margin_r, foot_y)], fill=RULE, width=2 * s)
    notes = [
        f"注：本图基于 HerbID V5.1 已保存的 60,097 条训练集双视角 768 维特征（seed={payload['split']['seed']}，90%/10% 类别分层划分），严格按源码 ResidualMLPCosineHead 超参数实跑复现 Stage 3 训练过程，未修改线上模型文件。",
        f"训练损失含长尾 Logit Adjustment（τ=0.35）与 Dropout（0.30）；验证损失与准确率基于无扰动前向推理计算。Epoch 0 类中心初始化验证基线：Top-1 = {payload['init_epoch0']['val_top1']*100:.2f}%，Macro-F1 = {payload['init_epoch0']['val_macro_f1']*100:.2f}%。",
        "数据来源：experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/stage3_training_history.json（独立测试集 9,068 张官方评测 Top-1 = 96.61%，Top-5 = 99.18%，Macro-F1 = 95.06%）。",
    ]
    for i, line in enumerate(notes):
        draw.text((margin_l, foot_y + 18 * s + i * 32 * s), line, font=_font(14 * s), fill=MUTED)

    # Downsample 2x -> 1x with LANCZOS for crisp anti-aliasing
    final_img = img.resize((W // s, H // s), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG", dpi=(300, 300))
    print(f"[Stage3] Rendered figure -> {out_path} ({final_img.size[0]}x{final_img.size[1]} px, 300 DPI)", flush=True)


def main() -> None:
    import sys

    if "--render-only" in sys.argv and HISTORY_PATH.is_file():
        payload = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    else:
        payload = run_stage3_training()
    render_training_curve_figure(payload, FIG_PATH)


if __name__ == "__main__":
    main()
