"""HerbID 外部主流模型严格同集 Benchmark（unified_all 379 类 / 18,556 零泄漏测试集）。

在完全相同的数据划分、防泄漏分组、评估指标与临床校准流程下，对比：
  - ResNet50 (CNN 经典基线)
  - ConvNeXt-Base (现代纯卷积 SOTA)
  - Swin-Base (层次化视觉 Transformer SOTA)
  - HerbID V3 (DINOv2-Base 768d 冻结主干)
  - HerbID V4 (DINOv2-Base 768d + Top-4 LoRA)

支持两种公平协议：
  1. --mode probe (默认，约 15~20 分钟/全三模型 MPS)：冻结预训练主干 + 同款 ResMLP1024 + k-NN + 二次校准，
     与 HerbID V3 同协议严格对照，且自动缓存特征支持断点续跑。
  2. --mode finetune (可选，--epochs 4)：端到端全参数微调 + 温度校准，与 HerbID V4 (LoRA) 对照。

运行方式（在本地 Mac 终端执行以启用 Apple MPS GPU 与权重下载）：
  PYTHONPATH=src .venv/bin/python scripts/benchmark_external_models.py --mode probe
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from herbid.config import PROJECT_ROOT, assert_dataset_allowed
from herbid.data.splits import SplitRecord, load_splits, validate_splits_no_leakage
from herbid.decision.calibration import (
    PostFusionCalibrator,
    TemperatureScaler,
    calibrate_operating_thresholds,
)
from herbid.eval.metrics import (
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    macro_f1,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.vision.models import select_device
from herbid.vision.single_image import (
    DEFAULT_BUNDLE_DIR,
    _fit_torch_residual_mlp_cosine_head,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "resnet50": {
        "timm_name": "resnet50",
        "display_name": "ResNet-50 (CNN)",
        "img_size": 224,
        "batch_size": 64,
    },
    "convnext_base": {
        "timm_name": "convnext_base",
        "display_name": "ConvNeXt-Base (现代CNN)",
        "img_size": 224,
        "batch_size": 48,
    },
    "swin_base": {
        "timm_name": "swin_base_patch4_window7_224",
        "display_name": "Swin-Base (分层ViT)",
        "img_size": 224,
        "batch_size": 48,
    },
    "efficientnet_b4": {
        "timm_name": "efficientnet_b4",
        "display_name": "EfficientNet-B4",
        "img_size": 224,
        "batch_size": 64,
    },
}


class SimpleHerbDataset(Dataset):
    def __init__(self, recs: Sequence[SplitRecord], root_dir: Path, label_to_idx: Dict[str, int], tf: Any) -> None:
        self.paths = [root_dir / r.path for r in recs]
        self.ys = [label_to_idx[r.label] for r in recs]
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB")), self.ys[idx]


def _build_eval_transform(model: nn.Module, img_size: int = 224) -> transforms.Compose:
    cfg = timm.data.resolve_model_data_config(model)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std = cfg.get("std", (0.229, 0.224, 0.225))
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def _build_train_transform(model: nn.Module, img_size: int = 224) -> transforms.Compose:
    cfg = timm.data.resolve_model_data_config(model)
    mean = cfg.get("mean", (0.485, 0.456, 0.406))
    std = cfg.get("std", (0.229, 0.224, 0.225))
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.68, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


@torch.no_grad()
def _extract_features(
    recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    model: nn.Module,
    tf: transforms.Compose,
    img_size: int,
    batch_size: int,
    device: torch.device,
    dual_view: bool,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    embs: List[np.ndarray] = []
    ys: List[int] = []
    buf: List[torch.Tensor] = []
    t0 = time.perf_counter()
    use_amp = device.type in {"mps", "cuda"}

    def flush() -> None:
        if not buf:
            return
        xb = torch.stack(buf, dim=0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            raw = model(xb).float().cpu().numpy()
        if dual_view:
            feats = raw.reshape(-1, 2, raw.shape[-1])
            f0 = _l2_normalize(feats[:, 0, :])
            f1 = _l2_normalize(feats[:, 1, :])
            embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1).astype(np.float16))
        else:
            embs.append(_l2_normalize(raw).astype(np.float16))
        buf.clear()

    flush_limit = batch_size * (2 if dual_view else 1)
    for idx, rec in enumerate(recs, start=1):
        with Image.open(root_dir / rec.path) as im:
            if dual_view:
                full_im, zoom_im = _make_dual_views(im, img_size)
                buf.append(tf(full_im))
                buf.append(tf(zoom_im))
            else:
                buf.append(tf(im.convert("RGB")))
        ys.append(label_to_idx[rec.label])
        if len(buf) >= flush_limit:
            flush()
        if idx % 4000 == 0 or idx == len(recs):
            dt = time.perf_counter() - t0
            print(f"  [{tag}] {idx}/{len(recs)} ({dt:.1f}s, {dt * 1000.0 / idx:.1f} ms/img)", flush=True)
    flush()
    dt = time.perf_counter() - t0
    return np.concatenate(embs, axis=0), np.array(ys, dtype=np.int64), dt * 1000.0 / max(1, len(recs))


def _evaluate_probs(
    probs: np.ndarray,
    y_idx: np.ndarray,
    min_dists: np.ndarray,
    labels: List[str],
    op_th: Dict[str, float],
    recs: Sequence[SplitRecord],
) -> Dict[str, Any]:
    y_true = [labels[i] for i in y_idx]
    order = np.argsort(-probs, axis=1)
    topk_labels = [[labels[j] for j in row[:5]] for row in order]
    y_pred = [row[0] for row in topk_labels]
    top1_conf = [float(probs[i, order[i, 0]]) for i in range(len(y_true))]
    top2_conf = [float(probs[i, order[i, 1]]) if len(labels) > 1 else 0.0 for i in range(len(y_true))]
    correct = [yp == yt for yp, yt in zip(y_pred, y_true)]

    auto_correct = [
        correct[i]
        for i in range(len(y_true))
        if top1_conf[i] >= op_th["l4_high_conf_min"]
        and (top1_conf[i] - top2_conf[i]) >= op_th["l4_margin_min"]
        and float(min_dists[i]) <= op_th["l4_ood_distance_max"]
    ]

    per_source: Dict[str, Dict[str, Any]] = {}
    if any(r.domain for r in recs):
        by_dom: Dict[str, List[bool]] = {}
        for r, ok in zip(recs, correct):
            if r.domain:
                by_dom.setdefault(r.domain, []).append(ok)
        for dom, flags in sorted(by_dom.items()):
            per_source[dom] = {"n": len(flags), "top1_acc": round(float(np.mean(flags)), 4)}

    return {
        "top1_acc": round(topk_accuracy(y_true, topk_labels, k=1), 4),
        "top5_acc": round(topk_accuracy(y_true, topk_labels, k=5), 4),
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "ece": round(expected_calibration_error(top1_conf, correct), 4),
        "brier": round(brier_score(top1_conf, correct), 4),
        "aurc": round(risk_coverage_aurc(top1_conf, correct), 4),
        "auto_coverage": round(len(auto_correct) / max(1, len(y_true)), 4),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_correct).items()},
        "thresholds": op_th,
        **({"per_source_top1": per_source} if per_source else {}),
    }


def _run_probe_model(
    key: str,
    spec: Dict[str, Any],
    train_recs: Sequence[SplitRecord],
    val_recs: Sequence[SplitRecord],
    test_recs: Sequence[SplitRecord],
    root_dir: Path,
    labels: List[str],
    label_to_idx: Dict[str, int],
    device: torch.device,
    target_val_far: float,
) -> Dict[str, Any]:
    cache_path = DEFAULT_BUNDLE_DIR / f"bench_{key}_probe_feats.npz"
    if cache_path.is_file():
        print(f"\n[{key}] 命中特征缓存：{cache_path}", flush=True)
        z = np.load(cache_path)
        train_emb = z["train_emb"].astype(np.float32)
        train_y = z["train_y"].astype(np.int64)
        val_emb = z["val_emb"].astype(np.float32)
        val_y = z["val_y"].astype(np.int64)
        test_emb = z["test_emb"].astype(np.float32)
        test_y = z["test_y"].astype(np.int64)
        test_ms = float(z["test_ms"])
        feat_dim = int(train_emb.shape[1])
    else:
        print(f"\n[{key}] 加载预训练主干 {spec['timm_name']} (device={device})...", flush=True)
        model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0).to(device)
        model.eval()
        tf = _build_eval_transform(model, spec["img_size"])
        bs = int(spec["batch_size"])
        train_emb16, train_y, _ = _extract_features(train_recs, root_dir, label_to_idx, model, tf, spec["img_size"], bs, device, False, f"{key}/train")
        val_emb16, val_y, _ = _extract_features(val_recs, root_dir, label_to_idx, model, tf, spec["img_size"], bs, device, True, f"{key}/val")
        test_emb16, test_y, test_ms = _extract_features(test_recs, root_dir, label_to_idx, model, tf, spec["img_size"], bs, device, True, f"{key}/test")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            train_emb=train_emb16,
            train_y=train_y,
            val_emb=val_emb16,
            val_y=val_y,
            test_emb=test_emb16,
            test_y=test_y,
            test_ms=np.array(test_ms),
        )
        train_emb = train_emb16.astype(np.float32)
        val_emb = val_emb16.astype(np.float32)
        test_emb = test_emb16.astype(np.float32)
        feat_dim = int(train_emb.shape[1])
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    n_cls = len(labels)
    print(f"[{key}] 特征维度={feat_dim} | 训练同款 ResMLP1024 + k-NN(k=7) + 二次校准...", flush=True)
    head = _fit_torch_residual_mlp_cosine_head(
        train_emb,
        train_y,
        val_emb,
        val_y,
        num_classes=n_cls,
        device=device,
        hidden_dim=1024,
        epochs=30,
        lr=1.5e-3,
        weight_decay=3e-4,
        dropout=0.30,
        label_smoothing=0.03,
        logit_adj_tau=0.0,
    )
    val_logits = head.decision_function(val_emb)
    scaler = TemperatureScaler()
    t_clf = scaler.fit(val_logits, val_y)
    val_clf_p = scaler.predict_proba(val_logits)
    val_ret_p, val_md, _ = _knn_class_probs(val_emb, train_emb, train_y, n_cls, k=7, tau=0.04)
    post_cal = PostFusionCalibrator(alpha_retrieval=0.10)
    alpha_ret, post_t = post_cal.fit(val_clf_p, val_ret_p, val_y)
    val_fused = post_cal.transform(val_clf_p, val_ret_p)
    op_th = calibrate_operating_thresholds(val_fused, val_y, val_md, target_val_far=target_val_far)

    test_logits = head.decision_function(test_emb)
    test_clf_p = TemperatureScaler(temperature=t_clf).predict_proba(test_logits)
    test_ret_p, test_md, _ = _knn_class_probs(test_emb, train_emb, train_y, n_cls, k=7, tau=0.04)
    test_fused = post_cal.transform(test_clf_p, test_ret_p)

    metrics = _evaluate_probs(test_fused, test_y, test_md, labels, op_th, test_recs)
    metrics.update(
        {
            "model_key": key,
            "display_name": spec["display_name"],
            "timm_name": spec["timm_name"],
            "mode": "probe",
            "feat_dim": feat_dim,
            "avg_latency_ms": round(test_ms, 2),
            "alpha_retrieval": round(float(alpha_ret), 4),
            "post_fusion_temp": round(float(post_t), 4),
        }
    )
    print(
        f"[{key}] DONE | Top-1={metrics['top1_acc']:.4f} | Top-5={metrics['top5_acc']:.4f} "
        f"| F1={metrics['macro_f1']:.4f} | ECE={metrics['ece']:.4f} | AutoCov={metrics['auto_coverage']:.4f}",
        flush=True,
    )
    return metrics


def _run_finetune_model(
    key: str,
    spec: Dict[str, Any],
    train_recs: Sequence[SplitRecord],
    val_recs: Sequence[SplitRecord],
    test_recs: Sequence[SplitRecord],
    root_dir: Path,
    labels: List[str],
    label_to_idx: Dict[str, int],
    device: torch.device,
    epochs: int,
    lr: float,
    num_workers: int,
    target_val_far: float,
) -> Dict[str, Any]:
    n_cls = len(labels)
    print(f"\n[{key}] 端到端微调 {spec['timm_name']} (epochs={epochs}, device={device})...", flush=True)
    model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=n_cls).to(device)
    train_tf = _build_train_transform(model, spec["img_size"])
    eval_tf = _build_eval_transform(model, spec["img_size"])
    bs = int(spec["batch_size"])

    train_loader = DataLoader(
        SimpleHerbDataset(train_recs, root_dir, label_to_idx, train_tf),
        batch_size=bs,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        SimpleHerbDataset(val_recs, root_dir, label_to_idx, eval_tf),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        SimpleHerbDataset(test_recs, root_dir, label_to_idx, eval_tf),
        batch_size=bs * 2,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type in {"mps", "cuda"}

    ckpt_path = DEFAULT_BUNDLE_DIR / f"bench_{key}_ft_best.pt"
    best_val = -1.0

    @torch.no_grad()
    def _collect_logits(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, float]:
        model.eval()
        all_l, all_y = [], []
        t0 = time.perf_counter()
        for xb, yb in loader:
            xb = xb.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(xb).float().cpu().numpy()
            all_l.append(out)
            all_y.append(yb.numpy())
        dt = time.perf_counter() - t0
        logits_arr = np.concatenate(all_l, axis=0)
        y_arr = np.concatenate(all_y, axis=0)
        return logits_arr, y_arr, dt * 1000.0 / max(1, len(y_arr))

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        seen = 0
        for step_idx, (xb, yb) in enumerate(train_loader, start=1):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)
            if step_idx % 400 == 0 or step_idx == len(train_loader):
                print(f"  [{key} ft ep {ep}/{epochs}] step {step_idx}/{len(train_loader)} | loss={running_loss / seen:.4f} | {time.perf_counter() - t0:.1f}s", flush=True)
        val_logits, val_y, _ = _collect_logits(val_loader)
        val_acc = float(np.mean(val_logits.argmax(1) == val_y))
        print(f"  [{key} ft ep {ep}/{epochs}] val_top1={val_acc:.4f}", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_logits, val_y, _ = _collect_logits(val_loader)
    test_logits, test_y, test_ms = _collect_logits(test_loader)

    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_y)
    val_probs = scaler.predict_proba(val_logits)
    test_probs = scaler.predict_proba(test_logits)
    zero_val_d = np.zeros(len(val_y), dtype=np.float32)
    zero_test_d = np.zeros(len(test_y), dtype=np.float32)
    op_th = calibrate_operating_thresholds(val_probs, val_y, zero_val_d, target_val_far=target_val_far)

    metrics = _evaluate_probs(test_probs, test_y, zero_test_d, labels, op_th, test_recs)
    metrics.update(
        {
            "model_key": key,
            "display_name": f"{spec['display_name']} (FT-{epochs}ep)",
            "timm_name": spec["timm_name"],
            "mode": f"finetune_{epochs}ep",
            "avg_latency_ms": round(test_ms, 2),
        }
    )
    return metrics


def _render_benchmark_chart(rows: List[Dict[str, Any]], out_png: Path, mode_label: str) -> None:
    font_cands = [
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    font_path = next((p for p in font_cands if Path(p).is_file()), None)
    if font_path is None:
        return
    F = lambda sz: ImageFont.truetype(font_path, sz)

    BG = (250, 247, 240)
    CARD = (255, 253, 248)
    BORDER = (202, 191, 172)
    INK = (36, 31, 26)
    MUTED = (112, 102, 89)
    GRID = (232, 224, 210)
    GREEN = (36, 75, 58)
    OCHRE = (182, 122, 42)
    BRICK = (148, 48, 38)
    SLATE = (92, 114, 132)

    W, H = 2200, 1280
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    d.text((48, 28), "HerbID 外部主流架构严格同集 Benchmark（unified_all 379 类 / 18,556 零泄漏测试集）", fill=INK, font=F(34))
    d.text((48, 76), f"完全同一测试集、同一防组泄漏划分与同一校准流程 | 评测模式：{mode_label}", fill=MUTED, font=F(19))

    # 上半卡：Top-1 / Top-5 / Macro-F1 / Auto-Coverage 柱状对比
    d.rounded_rectangle([48, 124, 2152, 690], radius=12, fill=CARD, outline=BORDER, width=2)
    d.text((72, 142), "一、核心识别与快通道放行指标严格同集对比（%）", fill=INK, font=F(25))
    d.line([(72, 186), (2128, 186)], fill=GRID, width=2)

    gx, gy, gw, gh = 130, 220, 1960, 340
    for pct in (40, 55, 70, 85, 100):
        yy = gy + gh - int((pct - 35) / 68 * gh)
        d.line([(gx, yy), (gx + gw, yy)], fill=GRID, width=1)
        d.text((gx - 55, yy - 10), f"{pct}%", fill=MUTED, font=F(16))

    metric_cols = [("Top-1", "top1_acc", GREEN), ("Top-5", "top5_acc", (72, 134, 106)), ("Macro-F1", "macro_f1", OCHRE), ("快通道覆盖", "auto_coverage", SLATE)]
    n_models = max(1, len(rows))
    step_x = gw // n_models
    for idx_m, row in enumerate(rows):
        cx = gx + step_x // 2 + idx_m * step_x
        bar_w = min(46, max(24, (step_x - 70) // 4))
        total_w = bar_w * 4 + 18
        sx0 = cx - total_w // 2
        for j, (_, mk, col) in enumerate(metric_cols):
            val = float(row.get(mk, 0.0)) * 100.0
            bh = max(4, int((max(35.0, val) - 35.0) / 68.0 * gh))
            bx = sx0 + j * (bar_w + 6)
            by = gy + gh - bh
            d.rounded_rectangle([bx, by, bx + bar_w, gy + gh], radius=4, fill=col)
            d.text((bx - 2, by - 22), f"{val:.1f}", fill=col, font=F(14))
        name = row.get("display_name", row.get("model_key", ""))
        d.text((cx - min(110, len(name) * 7), gy + gh + 14), name, fill=GREEN if "HerbID" in name else INK, font=F(17))

    for j, (mlbl, _, col) in enumerate(metric_cols):
        lx = 130 + j * 240
        d.rectangle([lx, 636, lx + 22, 656], fill=col)
        d.text((lx + 30, 634), mlbl, fill=INK, font=F(17))

    # 下半卡：完整指标对比表
    d.rounded_rectangle([48, 716, 2152, 1236], radius=12, fill=CARD, outline=BORDER, width=2)
    d.text((72, 734), "二、完整量化指标明细（Top-1 / Top-5 / Macro-F1 / ECE / AURC / FAR / 延迟 / chm315）", fill=INK, font=F(25))
    d.line([(72, 778), (2128, 778)], fill=GRID, width=2)

    headers = [
        ("模型名称", 76),
        ("Top-1", 490),
        ("Top-5", 640),
        ("Macro-F1", 790),
        ("ECE ↓", 960),
        ("AURC ↓", 1110),
        ("快通道覆盖", 1260),
        ("FAR", 1440),
        ("chm315 Top-1", 1590),
        ("推理延迟", 1810),
        ("模式", 1970),
    ]
    d.rounded_rectangle([68, 796, 2132, 842], radius=6, fill=GREEN)
    for htxt, hx in headers:
        d.text((hx, 810), htxt, fill=(255, 255, 255), font=F(17))

    ry = 852
    for idx_r, row in enumerate(rows[:6]):
        is_v4 = "V4" in str(row.get("display_name", ""))
        bg = (234, 243, 237) if is_v4 else (CARD if idx_r % 2 == 0 else (244, 240, 232))
        d.rounded_rectangle([68, ry, 2132, ry + 56], radius=6, fill=bg, outline=GREEN if is_v4 else GRID, width=2 if is_v4 else 1)
        chm315_acc = row.get("per_source_top1", {}).get("chm315", {}).get("top1_acc")
        vals = [
            str(row.get("display_name", row.get("model_key", ""))),
            f"{row.get('top1_acc', 0)*100:.2f}%",
            f"{row.get('top5_acc', 0)*100:.2f}%",
            f"{row.get('macro_f1', 0)*100:.2f}%",
            f"{row.get('ece', 0):.4f}",
            f"{row.get('aurc', 0):.4f}",
            f"{row.get('auto_coverage', 0)*100:.2f}%",
            f"{row.get('far', 0)*100:.2f}%",
            f"{chm315_acc*100:.2f}%" if chm315_acc is not None else "-",
            f"{row.get('avg_latency_ms', 0):.1f} ms",
            str(row.get("mode", "")),
        ]
        for (htxt, hx), vtxt in zip(headers, vals):
            d.text((hx, ry + 18), vtxt, fill=GREEN if is_v4 else INK, font=F(16))
        ry += 62

    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_png)
    print(f"[chart] 已生成同集 Benchmark 对比图：{out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Same-dataset external model benchmark on unified_all (379 classes)")
    ap.add_argument("--dataset", default="unified_all")
    ap.add_argument("--models", nargs="+", default=["resnet50", "convnext_base", "swin_base"], choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--mode", choices=["probe", "finetune"], default="probe")
    ap.add_argument("--epochs", type=int, default=4, help="Only used in --mode finetune")
    ap.add_argument("--lr", type=float, default=1e-4, help="Only used in --mode finetune")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--target-val-far", type=float, default=0.008)
    ap.add_argument("--dry-run", action="store_true", help="快速离线自检脚本结构与图表渲染（不下载权重）")
    args = ap.parse_args()

    if args.dry_run:
        for k in args.models:
            m = timm.create_model(MODEL_REGISTRY[k]["timm_name"], pretrained=False, num_classes=0)
            x = torch.randn(2, 3, 224, 224)
            y = m(x)
            print(f"[dry-run] {k} ({MODEL_REGISTRY[k]['timm_name']}): output shape={tuple(y.shape)}", flush=True)
        print("[dry-run] OK", flush=True)
        return

    meta = assert_dataset_allowed(args.dataset, track="A")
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
    leak = validate_splits_no_leakage(records)
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected: {leak}")

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    labels = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(labels)}
    device = select_device()

    print(f"[bench] dataset={args.dataset} | classes={len(labels)} | train={len(train_recs)} val={len(val_recs)} test={len(test_recs)} | device={device}", flush=True)

    results: List[Dict[str, Any]] = []
    for key in args.models:
        spec = MODEL_REGISTRY[key]
        if args.mode == "probe":
            res = _run_probe_model(key, spec, train_recs, val_recs, test_recs, root_dir, labels, label_to_idx, device, args.target_val_far)
        else:
            res = _run_finetune_model(key, spec, train_recs, val_recs, test_recs, root_dir, labels, label_to_idx, device, args.epochs, args.lr, args.num_workers, args.target_val_far)
        results.append(res)

    # 自动并入已有 HerbID V3 / V4 同集实测结果做完整对照
    v3_path = PROJECT_ROOT / "experiments" / "20261202_dinov2_base_unified_all" / "metrics.json"
    if v3_path.is_file():
        v3 = json.loads(v3_path.read_text(encoding="utf-8"))
        v3["display_name"] = "HerbID V3 (DINOv2-Base 冻结)"
        v3["mode"] = "probe"
        results.append(v3)

    v4_candidates = sorted((PROJECT_ROOT / "experiments").glob("*_dinov2_base_lora_unified_all/metrics.json"))
    if v4_candidates:
        v4 = json.loads(v4_candidates[-1].read_text(encoding="utf-8"))
        v4["display_name"] = "HerbID V4 (Base + LoRA)"
        v4["mode"] = "lora_4ep"
        results.append(v4)

    day = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = PROJECT_ROOT / "experiments" / f"{day}_external_benchmark_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _render_benchmark_chart(results, out_dir / "external_benchmark_unified_all.png", f"{args.mode} (同集 379 类零泄漏)")

    print("\n=== 外部模型严格同集 Benchmark 汇总 ===", flush=True)
    for r in results:
        print(
            f"  {r.get('display_name', ''):<28s} | Top-1={r['top1_acc']*100:5.2f}% | Top-5={r['top5_acc']*100:5.2f}% "
            f"| F1={r['macro_f1']*100:5.2f}% | ECE={r['ece']:.4f} | AutoCov={r['auto_coverage']*100:5.2f}%",
            flush=True,
        )
    print(f"\n[saved] 报告与图表目录：{out_dir}", flush=True)


if __name__ == "__main__":
    main()
