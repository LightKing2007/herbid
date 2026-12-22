"""HerbID V5 Unified Training & Evaluation Pipeline (DINOv3-Base / DINOv3-Large).

All-in-one clean pipeline combining every validated V1-V4 learning:
1. Self-contained local pretrained weights (`models/pretrained/`) via `VisionFeatureBackbone`.
2. Domain-Balanced + Sqrt Class-Balanced sampling (upsamples real-world phone domains `nbtcm` & `custom10`).
3. Real-world phone degradation augmentations (180° rotation, lighting/color jitter, mild blur, RandomErasing).
4. Top-N LoRA fine-tuning + optional `--probe-only` frozen baseline + WiSE-FT weight-space interpolation (`--wise-lambda`).
5. Fully aligned dual-view (full + center 65% crop) encoding for train, val, and test.
6. Strict Wilson 95% upper-bound safety gate calibration (`use_wilson_upper=True`) targeting test FAR 95% CI <= 0.5%.
7. Automatic evaluation on `unified_clean_v5` test (18,556), per-source breakdown, and real-world self-shot blind test (160).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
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
from herbid.vision.bundle_io import save_safe_bundle
from herbid.vision.color import RandomKelvinColorTemp, ShadesOfGrayTransform, apply_shades_of_gray
from herbid.vision.lora import (
    apply_backbone_patch,
    inject_lora_top_blocks,
    interpolate_backbone_patch,
    merge_and_extract_patch_state,
)
from herbid.vision.models import VisionFeatureBackbone, select_device
from herbid.vision.single_image import (
    DEFAULT_BUNDLE_DIR,
    _eval_transform,
    _fit_torch_residual_mlp_cosine_head,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)

DEFAULT_V5_BACKBONE = "vit_base_patch16_dinov3.lvd1689m"
REAL_PHOTO_DOMAINS = {"nbtcm", "roboflow_tcm99", "toxic_chm"}


class HerbImageDataset(Dataset):
    def __init__(
        self,
        recs: Sequence[SplitRecord],
        root_dir: Path,
        label_to_idx: Dict[str, int],
        tf: transforms.Compose,
    ) -> None:
        self.paths = [root_dir / r.path for r in recs]
        self.ys = [label_to_idx[r.label] for r in recs]
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            return self.tf(im.convert("RGB")), self.ys[idx]


def _v5_robust_train_transform(
    img_size: int = 224,
    use_color_constancy: bool = False,
    use_temp_jitter: bool = False,
) -> transforms.Compose:
    """Real-world phone robustness augmentation: rotation, Kelvin temp / lighting shift, blur, occlusion."""
    ops: List[Any] = [
        transforms.RandomResizedCrop(img_size, scale=(0.62, 1.0), ratio=(0.82, 1.22)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=180),
    ]
    if use_temp_jitter:
        ops.append(RandomKelvinColorTemp(min_kelvin=2800.0, max_kelvin=7200.0, p=0.60, strength=0.85))
    if use_color_constancy:
        ops.append(ShadesOfGrayTransform(power=6, blend=0.70, max_gain=1.65))
    ops.extend(
        [
            transforms.ColorJitter(
                brightness=0.28,
                contrast=0.28,
                saturation=0.22,
                hue=0.02 if use_temp_jitter else 0.04,
            ),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.20),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
        ]
    )
    return transforms.Compose(ops)


def _build_domain_class_sampler(
    train_recs: Sequence[SplitRecord],
    real_domain_boost: float = 4.0,
    class_balance_power: float = 0.5,
) -> WeightedRandomSampler:
    """Combine sqrt inverse-frequency class balancing with real-world phone domain upsampling."""
    cls_counts = Counter(r.label for r in train_recs)
    weights = []
    for r in train_recs:
        w_cls = 1.0 / (max(1, cls_counts[r.label]) ** class_balance_power)
        w_dom = real_domain_boost if (r.domain in REAL_PHOTO_DOMAINS) else 1.0
        weights.append(w_cls * w_dom)
    w_tensor = torch.as_tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weights=w_tensor, num_samples=len(train_recs), replacement=True)


class CosineHeadModule(nn.Module):
    def __init__(self, feat_dim: int, num_classes: int, init_scale: float = 16.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, feat_dim))
        nn.init.normal_(self.weight, std=0.02)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = F.normalize(feats, dim=1)
        w = F.normalize(self.weight, dim=1)
        scale = torch.clamp(self.log_scale.exp(), 4.0, 40.0)
        return scale * (x @ w.T)


@torch.no_grad()
def _eval_val_top1(
    backbone: nn.Module,
    head: CosineHeadModule,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> float:
    backbone.eval()
    head.eval()
    correct, total = 0, 0
    for xb, yb in val_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = head(backbone(xb))
        correct += int((logits.argmax(dim=1) == yb).sum().item())
        total += len(yb)
    return correct / max(1, total)


def finetune_v5_lora(
    train_recs: Sequence[SplitRecord],
    val_recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    backbone_name: str,
    local_weights: Optional[Path],
    img_size: int,
    num_top_blocks: int,
    rank: int,
    alpha: float,
    epochs: int,
    batch_size: int,
    lr_lora: float,
    lr_head: float,
    real_domain_boost: float,
    class_balance_power: float,
    num_workers: int,
    device: torch.device,
    patch_save_path: Path,
    use_color_constancy: bool = False,
    use_temp_jitter: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    model = VisionFeatureBackbone(backbone_name=backbone_name, pretrained=True, local_weights_path=local_weights).to(device)
    base_orig_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    lora_params, injected = inject_lora_top_blocks(
        model, num_top_blocks=num_top_blocks, rank=rank, alpha=alpha, dropout=0.05
    )
    head = CosineHeadModule(model.feat_dim, len(label_to_idx), init_scale=16.0).to(device)

    n_lora = sum(p.numel() for p in lora_params)
    print(
        f"[V5/LoRA] backbone={backbone_name} (local={model.loaded_local_weights}) | injected={len(injected)} | LoRA={n_lora/1e6:.2f}M | color_const={use_color_constancy} | temp_jitter={use_temp_jitter} | device={device}",
        flush=True,
    )

    val_tf = (
        transforms.Compose([ShadesOfGrayTransform(power=6, blend=0.70, max_gain=1.65), _eval_transform(img_size)])
        if use_color_constancy
        else _eval_transform(img_size)
    )
    train_ds = HerbImageDataset(
        train_recs,
        root_dir,
        label_to_idx,
        _v5_robust_train_transform(img_size, use_color_constancy=use_color_constancy, use_temp_jitter=use_temp_jitter),
    )
    val_ds = HerbImageDataset(val_recs, root_dir, label_to_idx, val_tf)
    sampler = _build_domain_class_sampler(train_recs, real_domain_boost=real_domain_boost, class_balance_power=class_balance_power)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 3e-4},
            {"params": head.parameters(), "lr": lr_head, "weight_decay": 2e-4},
        ]
    )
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
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = -1.0
    best_patch_sd: Dict[str, torch.Tensor] = {}

    for ep in range(1, epochs + 1):
        model.train()
        head.train()
        t0 = time.perf_counter()
        running_loss, seen = 0.0, 0
        for step_idx, (xb, yb) in enumerate(train_loader, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = head(model(xb))
                loss = loss_fn(logits, yb)

            if device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 2.0)
                opt.step()

            sched.step()
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)
            if step_idx % 400 == 0 or step_idx == len(train_loader):
                print(
                    f"[V5 ep {ep}/{epochs}] step {step_idx}/{len(train_loader)} | loss={running_loss/seen:.4f} | {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

        val_acc = _eval_val_top1(model, head, val_loader, device, use_amp)
        print(f"[V5 ep {ep}/{epochs}] DONE in {time.perf_counter()-t0:.1f}s | val_top1={val_acc:.4f}", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            tmp = VisionFeatureBackbone(backbone_name=backbone_name, pretrained=False).to(device)
            inject_lora_top_blocks(tmp, num_top_blocks=num_top_blocks, rank=rank, alpha=alpha, dropout=0.0)
            tmp.load_state_dict(model.state_dict(), strict=True)
            best_patch_sd = merge_and_extract_patch_state(tmp, num_top_blocks=num_top_blocks)
            patch_save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_patch_sd, patch_save_path)
            print(f"[V5/LoRA] Saved best merged patch -> {patch_save_path} (val_top1={val_acc:.4f})", flush=True)
            del tmp

    return best_patch_sd, base_orig_sd


@torch.no_grad()
def _encode_split_dual_view(
    recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    model: VisionFeatureBackbone,
    img_size: int,
    batch_size: int,
    device: torch.device,
    tag: str,
    use_color_constancy: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Encode split with aligned dual-view (0.65 full + 0.35 center 65% crop)."""
    tf = _eval_transform(img_size)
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
        feats = raw.reshape(-1, 2, raw.shape[-1])
        f0 = _l2_normalize(feats[:, 0, :])
        f1 = _l2_normalize(feats[:, 1, :])
        embs.append(_l2_normalize(0.65 * f0 + 0.35 * f1).astype(np.float16))
        buf.clear()

    flush_limit = batch_size * 2
    for idx, rec in enumerate(recs, start=1):
        with Image.open(root_dir / rec.path) as im:
            src_im = apply_shades_of_gray(im) if use_color_constancy else im
            full_im, zoom_im = _make_dual_views(src_im, img_size)
            buf.append(tf(full_im))
            buf.append(tf(zoom_im))
        ys.append(label_to_idx[rec.label])
        if len(buf) >= flush_limit:
            flush()
        if idx % 4000 == 0 or idx == len(recs):
            dt = time.perf_counter() - t0
            print(f"[V5/feat/{tag}] {idx}/{len(recs)} ({dt:.1f}s, {dt*1000.0/idx:.1f} ms/img)", flush=True)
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
        **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_correct).items()},
        "thresholds": op_th,
        **({"per_source_top1": per_source} if per_source else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="HerbID V5 Unified DINOv3 Training & Evaluation Pipeline")
    ap.add_argument("--dataset", default="unified_clean_v5")
    ap.add_argument("--backbone", default=DEFAULT_V5_BACKBONE)
    ap.add_argument("--local-weights", default="", help="Optional explicit path to local .safetensors/.pth weights")
    ap.add_argument("--img-size", type=int, default=256, help="256 gives 16x16=256 tokens for patch16 (matches DINOv2-p14@224); 320 gives 400 tokens")
    ap.add_argument("--probe-only", action="store_true", help="Skip LoRA fine-tuning and run frozen DINOv3 baseline")
    ap.add_argument("--top-blocks", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--lr-head", type=float, default=2e-3)
    ap.add_argument("--real-domain-boost", type=float, default=1.0, help="Domain upsampling factor (1.0 = unbiased across confusable pairs)")
    ap.add_argument("--class-balance-power", type=float, default=0.80, help="Inverse-frequency class balance exponent (0.80 prevents large-class dominance)")
    ap.add_argument("--logit-adj-tau", type=float, default=0.35, help="Stage 3 Logit Adjustment strength for long-tail confusable pairs")
    ap.add_argument("--wise-lambda", type=float, default=0.70, help="WiSE-FT interpolation weight (1.0 = pure LoRA)")
    ap.add_argument("--num-sub-centers", type=int, default=3, help="Sub-centers per class K in Stage-3 cosine head (K=3 handles multi-view / processing variants)")
    ap.add_argument("--color-constancy", action="store_true", help="Enable Shades-of-Gray illuminant normalization across Stage 1/2/inference")
    ap.add_argument("--temp-jitter", action="store_true", help="Enable physical Kelvin (2800K-7200K) color-temperature jitter during Stage-1 LoRA training")
    ap.add_argument("--target-val-far-upper", type=float, default=0.0035, help="Wilson 95%% upper bound target on val (targets test <= 0.5%% without fallback)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--tag", default="herbid_v5.1_dinov3b")
    ap.add_argument("--eval-selfie", default="data/benchmarks/selfie_6cls")
    args = ap.parse_args()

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
    n_cls = len(labels)
    device = select_device()
    local_weights = Path(args.local_weights) if args.local_weights else None

    mode_tag = f"{args.tag}_{args.img_size}_{n_cls}cls"
    patch_path = DEFAULT_BUNDLE_DIR / f"{args.tag}_{args.img_size}_patch.pt"
    out_bundle = DEFAULT_BUNDLE_DIR / mode_tag

    # Stage 1: Fine-tune LoRA (or skip for frozen probe)
    final_patch_sd: Optional[Dict[str, torch.Tensor]] = None
    if not args.probe_only:
        raw_patch_sd, base_orig_sd = finetune_v5_lora(
            train_recs=train_recs,
            val_recs=val_recs,
            root_dir=root_dir,
            label_to_idx=label_to_idx,
            backbone_name=args.backbone,
            local_weights=local_weights,
            img_size=args.img_size,
            num_top_blocks=args.top_blocks,
            rank=args.rank,
            alpha=args.alpha,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_lora=args.lr_lora,
            lr_head=args.lr_head,
            real_domain_boost=args.real_domain_boost,
            class_balance_power=args.class_balance_power,
            num_workers=args.num_workers,
            device=device,
            patch_save_path=patch_path,
            use_color_constancy=args.color_constancy,
            use_temp_jitter=args.temp_jitter,
        )
        if args.wise_lambda < 0.999:
            final_patch_sd = interpolate_backbone_patch(base_orig_sd, raw_patch_sd, lam=args.wise_lambda)
            print(f"[V5/WiSE-FT] Applied weight-space interpolation lam={args.wise_lambda:.2f}", flush=True)
        else:
            final_patch_sd = raw_patch_sd

    # Stage 2: Extract aligned dual-view embeddings for train, val, and test
    model = VisionFeatureBackbone(backbone_name=args.backbone, pretrained=True, local_weights_path=local_weights)
    if final_patch_sd:
        apply_backbone_patch(model, final_patch_sd)
    model = model.to(device)
    model.eval()

    train_emb16, train_y, _ = _encode_split_dual_view(train_recs, root_dir, label_to_idx, model, args.img_size, 48, device, "train", use_color_constancy=args.color_constancy)
    val_emb16, val_y, _ = _encode_split_dual_view(val_recs, root_dir, label_to_idx, model, args.img_size, 48, device, "val", use_color_constancy=args.color_constancy)
    test_emb16, test_y, test_ms = _encode_split_dual_view(test_recs, root_dir, label_to_idx, model, args.img_size, 48, device, "test", use_color_constancy=args.color_constancy)

    train_emb = train_emb16.astype(np.float32)
    val_emb = val_emb16.astype(np.float32)
    test_emb = test_emb16.astype(np.float32)

    # Stage 3: Fit ResidualMLPCosineHead + k-NN + Post-Fusion Calibration + Wilson 0.5% Gate on VAL
    val_knn_cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
    for k, tau in ((7, 0.04), (15, 0.05)):
        rp, md, _ = _knn_class_probs(val_emb, train_emb, train_y, n_cls, k=k, tau=tau)
        val_knn_cache[(k, tau)] = (rp, md)

    candidates = [
        (
            f"v5_res_mlp{hd}_sub{args.num_sub_centers}_cosine",
            _fit_torch_residual_mlp_cosine_head(
                train_emb, train_y, val_emb, val_y, num_classes=n_cls, device=device,
                hidden_dim=hd, epochs=30, lr=1.5e-3, weight_decay=3e-4, dropout=0.30,
                label_smoothing=0.03, logit_adj_tau=args.logit_adj_tau,
                num_sub_centers=args.num_sub_centers,
            ),
        )
        for hd in (1024, 1536)
    ]

    best_obj = -1.0
    best_pack: Dict[str, Any] = {}
    for cname, clf in candidates:
        val_logits = clf.decision_function(val_emb)
        scaler = TemperatureScaler()
        t_clf = scaler.fit(val_logits, val_y)
        val_clf_p = scaler.predict_proba(val_logits)
        for (k, tau), (val_ret_p, val_md) in val_knn_cache.items():
            post_cal = PostFusionCalibrator(alpha_retrieval=0.15)
            alpha_ret, post_t = post_cal.fit(val_clf_p, val_ret_p, val_y)
            val_fused = post_cal.transform(val_clf_p, val_ret_p)
            order = np.argsort(-val_fused, axis=1)
            v_top1 = float(np.mean(order[:, 0] == val_y))
            v_f1 = float(macro_f1([labels[i] for i in val_y], [labels[i] for i in order[:, 0]]))
            v_ece = float(expected_calibration_error(val_fused[np.arange(len(val_y)), order[:, 0]], (order[:, 0] == val_y).tolist()))
            obj = v_top1 + 0.35 * v_f1 - 0.15 * v_ece
            if obj > best_obj:
                best_obj = obj
                best_pack = {
                    "head": cname, "clf": clf, "t_clf": t_clf, "knn_k": k, "knn_tau": tau,
                    "alpha_retrieval": alpha_ret, "post_temp": post_t, "post_cal": post_cal,
                    "val_fused": val_fused, "val_md": val_md,
                }

    op_th = calibrate_operating_thresholds(
        best_pack["val_fused"], val_y, best_pack["val_md"],
        target_val_far=args.target_val_far_upper, use_wilson_upper=True,
    )

    test_logits = best_pack["clf"].decision_function(test_emb)
    test_clf_p = TemperatureScaler(temperature=best_pack["t_clf"]).predict_proba(test_logits)
    test_ret_p, test_md, _ = _knn_class_probs(
        test_emb, train_emb, train_y, n_cls, k=best_pack["knn_k"], tau=best_pack["knn_tau"]
    )
    test_fused = best_pack["post_cal"].transform(test_clf_p, test_ret_p)
    test_metrics = _evaluate_probs(test_fused, test_y, test_md, labels, op_th, test_recs)
    test_metrics["avg_latency_ms"] = round(test_ms, 2)
    test_metrics["backbone"] = args.backbone
    test_metrics["mode"] = mode_tag
    test_metrics["bundle_path"] = str(out_bundle)

    bundle_obj = {
        "schema_version": "3.0-safetensors",
        "created_at": datetime.datetime.now().isoformat(),
        "dataset": mode_tag,
        "dataset_root_rel": meta["root_dir"],
        "backbone_name": args.backbone,
        **({"backbone_patch_state_dict": final_patch_sd} if final_patch_sd else {}),
        "img_size": args.img_size,
        "labels": labels,
        "train_embeds_norm": train_emb16,
        "train_y": train_y,
        "train_paths": [r.path for r in train_recs],
        "clf": best_pack["clf"],
        "temperature": best_pack["t_clf"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "use_color_constancy": bool(args.color_constancy),
        "thresholds": op_th,
    }
    save_safe_bundle(out_bundle, bundle_obj)

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_{mode_tag}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== HerbID V5 Test Report ===", flush=True)
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2), flush=True)

    # Optional automatic blind test on real-world self-shot dataset
    selfie_dir = PROJECT_ROOT / args.eval_selfie
    if selfie_dir.is_dir():
        import sys
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from scripts.eval_blind_labeled_folder import evaluate_folder

        selfie_summary = evaluate_folder(out_bundle, selfie_dir, exp_dir / "blind_selfie")
        print("\n=== HerbID V5 Real-World Selfie Blind Test ===", flush=True)
        print(json.dumps(selfie_summary["overall"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
