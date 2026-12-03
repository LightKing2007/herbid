"""exp/dinov2-base-lora 实验分支：DINOv2-Base 顶层 4-Block LoRA 端到端微调 + 特征缓存 + 验证集寻优脚本。

亮点：
1. 纯 PyTorch 实现（零外部依赖），冻结前 8 层、仅对最后 4 个 Transformer Block 注入 LoRA (r=8, alpha=16) 并解冻 norm。
2. 训练完成后自动将 LoRA 权重折叠回标准 Linear 层，推理时 0ms 额外开销。
3. 支持 Apple M4 MPS / CUDA 混合精度加速、断点复用（自动保存 patch 权重与 768d 特征缓存）。
4. 独立输出模型包 models/unified_all_base_lora_dinov2_single_image.pkl（绝不覆盖 main 的 Small / Base 模型包）。
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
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
from herbid.vision.lora import (
    apply_backbone_patch,
    inject_lora_top_blocks,
    merge_and_extract_patch_state,
)
from herbid.vision.models import DINOv2FeatureBackbone, select_device
from herbid.vision.single_image import (
    DEFAULT_BUNDLE_DIR,
    _eval_transform,
    _fit_torch_residual_mlp_cosine_head,
    _knn_class_probs,
    _l2_normalize,
    _make_dual_views,
)

DEFAULT_BASE_BACKBONE = "vit_base_patch14_dinov2.lvd142m"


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
            rgb = im.convert("RGB")
            return self.tf(rgb), self.ys[idx]


def _train_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.68, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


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
    correct = 0
    total = 0
    amp_dtype = torch.float16
    dev_type = device.type
    for xb, yb in val_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
            feats = backbone(xb)
            logits = head(feats)
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += len(yb)
    return correct / max(1, total)


def finetune_lora_backbone(
    train_recs: Sequence[SplitRecord],
    val_recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    backbone_name: str,
    img_size: int,
    num_top_blocks: int,
    rank: int,
    alpha: float,
    epochs: int,
    batch_size: int,
    lr_lora: float,
    lr_head: float,
    num_workers: int,
    device: torch.device,
    patch_save_path: Path,
) -> Dict[str, torch.Tensor]:
    model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=True).to(device)
    lora_params, injected = inject_lora_top_blocks(
        model, num_top_blocks=num_top_blocks, rank=rank, alpha=alpha, dropout=0.05
    )
    head = CosineHeadModule(model.feat_dim, len(label_to_idx), init_scale=16.0).to(device)

    n_lora = sum(p.numel() for p in lora_params)
    n_head = sum(p.numel() for p in head.parameters())
    print(
        f"[lora] 注入完成：{len(injected)} 处模块 | 可训练 LoRA 参数={n_lora / 1e6:.2f}M, Head={n_head / 1e6:.2f}M | device={device}",
        flush=True,
    )

    train_ds = HerbImageDataset(train_recs, root_dir, label_to_idx, _train_transform(img_size))
    val_ds = HerbImageDataset(val_recs, root_dir, label_to_idx, _eval_transform(img_size))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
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
            {"params": lora_params, "lr": lr_lora, "weight_decay": 1e-4},
            {"params": head.parameters(), "lr": lr_head, "weight_decay": 1e-4},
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
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        head.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        seen = 0
        for step_idx, (xb, yb) in enumerate(train_loader, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                feats = model(xb)
                logits = head(feats)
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
            global_step += 1
            running_loss += float(loss.item()) * len(yb)
            seen += len(yb)

            if step_idx % 400 == 0 or step_idx == len(train_loader):
                dt = time.perf_counter() - t0
                print(
                    f"[lora ep {ep}/{epochs}] step {step_idx}/{len(train_loader)} | loss={running_loss / seen:.4f} | {dt:.1f}s",
                    flush=True,
                )

        val_acc = _eval_val_top1(model, head, val_loader, device, use_amp)
        dt_ep = time.perf_counter() - t0
        print(f"[lora ep {ep}/{epochs}] DONE in {dt_ep:.1f}s | val_top1={val_acc:.4f} (best={max(best_val_acc, val_acc):.4f})", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Snapshot merged patch weights without mutating live LoRA modules
            tmp_model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=False).to(device)
            inject_lora_top_blocks(tmp_model, num_top_blocks=num_top_blocks, rank=rank, alpha=alpha, dropout=0.0)
            tmp_model.load_state_dict(model.state_dict(), strict=True)
            best_patch_sd = merge_and_extract_patch_state(tmp_model, num_top_blocks=num_top_blocks)
            patch_save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_patch_sd, patch_save_path)
            print(f"[lora] 保存新最优合并权重补丁：{patch_save_path} (val_top1={val_acc:.4f})", flush=True)
            del tmp_model

    return best_patch_sd


@torch.no_grad()
def _encode_split(
    recs: Sequence[SplitRecord],
    root_dir: Path,
    label_to_idx: Dict[str, int],
    model: DINOv2FeatureBackbone,
    img_size: int,
    batch_size: int,
    device: torch.device,
    dual_view: bool,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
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
            print(f"[lora_feat/{tag}] {idx}/{len(recs)} ({dt:.1f}s, {dt * 1000.0 / idx:.1f} ms/img)", flush=True)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune DINOv2-Base top-4 blocks with LoRA & build unified_all bundle")
    ap.add_argument("--dataset", default="unified_all")
    ap.add_argument("--backbone", default=DEFAULT_BASE_BACKBONE)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--top-blocks", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=2e-3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--target-val-far", type=float, default=0.008)
    ap.add_argument("--patch-path", default=str(DEFAULT_BUNDLE_DIR / "unified_all_base_lora_patch.pt"))
    ap.add_argument("--cache", default=str(DEFAULT_BUNDLE_DIR / "unified_all_base_lora_feats.npz"))
    ap.add_argument("--out-bundle", default=str(DEFAULT_BUNDLE_DIR / "unified_all_base_lora_dinov2_single_image.pkl"))
    ap.add_argument("--skip-finetune", action="store_true", help="复用已有 patch 权重跳过 LoRA 训练")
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
    patch_path = Path(args.patch_path)
    cache_path = Path(args.cache)

    # Stage 1: LoRA fine-tuning (or load existing merged patch)
    if args.skip_finetune and patch_path.is_file():
        print(f"[lora] 复用已有微调补丁：{patch_path}", flush=True)
        patch_sd = torch.load(patch_path, map_location="cpu", weights_only=True)
    else:
        patch_sd = finetune_lora_backbone(
            train_recs=train_recs,
            val_recs=val_recs,
            root_dir=root_dir,
            label_to_idx=label_to_idx,
            backbone_name=args.backbone,
            img_size=args.img_size,
            num_top_blocks=args.top_blocks,
            rank=args.rank,
            alpha=args.alpha,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_lora=args.lr_lora,
            lr_head=args.lr_head,
            num_workers=args.num_workers,
            device=device,
            patch_save_path=patch_path,
        )

    # Stage 2: Extract & cache 768d embeddings using fine-tuned merged backbone
    if cache_path.is_file() and args.skip_finetune:
        print(f"[cache] 命中微调特征缓存：{cache_path}", flush=True)
        z = np.load(cache_path)
        train_emb = z["train_emb"].astype(np.float32)
        train_y = z["train_y"].astype(np.int64)
        val_emb = z["val_emb"].astype(np.float32)
        val_y = z["val_y"].astype(np.int64)
        test_emb = z["test_emb"].astype(np.float32)
        test_y = z["test_y"].astype(np.int64)
        test_ms = float(z["test_ms"])
    else:
        model = DINOv2FeatureBackbone(backbone_name=args.backbone, pretrained=True)
        apply_backbone_patch(model, patch_sd)
        model = model.to(device)
        model.eval()
        train_emb16, train_y, _ = _encode_split(train_recs, root_dir, label_to_idx, model, args.img_size, 48, device, False, "train")
        val_emb16, val_y, _ = _encode_split(val_recs, root_dir, label_to_idx, model, args.img_size, 48, device, True, "val")
        test_emb16, test_y, test_ms = _encode_split(test_recs, root_dir, label_to_idx, model, args.img_size, 48, device, True, "test")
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
        print(f"[cache] LoRA 微调后特征缓存已保存：{cache_path}", flush=True)
        train_emb = train_emb16.astype(np.float32)
        val_emb = val_emb16.astype(np.float32)
        test_emb = test_emb16.astype(np.float32)

    # Stage 3: Val grid search for ResidualMLPCosineHead + k-NN + post-fusion calibration
    knn_grid = [(7, 0.04), (15, 0.05)]
    val_knn_cache: Dict[Tuple[int, float], Tuple[np.ndarray, np.ndarray]] = {}
    for k, tau in knn_grid:
        rp, md, _ = _knn_class_probs(val_emb, train_emb, train_y, n_cls, k=k, tau=tau)
        print(f"  [val k-NN LoRA] k={k:2d}, tau={tau:.2f} -> val_top1={float(np.mean(rp.argmax(1) == val_y)):.4f}", flush=True)
        val_knn_cache[(k, tau)] = (rp, md)

    candidates: List[Tuple[str, Any]] = []
    for hidden_dim in (1024, 1536):
        head = _fit_torch_residual_mlp_cosine_head(
            train_emb,
            train_y,
            val_emb,
            val_y,
            num_classes=n_cls,
            device=device,
            hidden_dim=hidden_dim,
            epochs=30,
            lr=1.5e-3,
            weight_decay=3e-4,
            dropout=0.30,
            label_smoothing=0.03,
            logit_adj_tau=0.0,
        )
        candidates.append((f"lora_res_mlp{hidden_dim}_cosine", head))

    best_obj = -1.0
    best_pack: Dict[str, Any] = {}
    for cname, clf in candidates:
        val_logits = clf.decision_function(val_emb)
        scaler = TemperatureScaler()
        t_clf = scaler.fit(val_logits, val_y)
        val_clf_p = scaler.predict_proba(val_logits)
        for (k, tau), (val_ret_p, val_md) in val_knn_cache.items():
            post_cal = PostFusionCalibrator(alpha_retrieval=0.10)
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
                    "head": cname,
                    "clf": clf,
                    "t_clf": t_clf,
                    "knn_k": k,
                    "knn_tau": tau,
                    "alpha_retrieval": alpha_ret,
                    "post_temp": post_t,
                    "post_cal": post_cal,
                    "val_fused": val_fused,
                    "val_md": val_md,
                }

    op_th = calibrate_operating_thresholds(
        best_pack["val_fused"], val_y, best_pack["val_md"], target_val_far=args.target_val_far
    )
    test_logits = best_pack["clf"].decision_function(test_emb)
    test_clf_p = TemperatureScaler(temperature=best_pack["t_clf"]).predict_proba(test_logits)
    test_ret_p, test_md, _ = _knn_class_probs(
        test_emb, train_emb, train_y, n_cls, k=best_pack["knn_k"], tau=best_pack["knn_tau"]
    )
    test_fused = best_pack["post_cal"].transform(test_clf_p, test_ret_p)
    test_metrics = _evaluate_probs(test_fused, test_y, test_md, labels, op_th, test_recs)
    test_metrics["avg_latency_ms"] = round(test_ms, 2)
    test_metrics["backbone"] = f"{args.backbone}+LoRA(top{args.top_blocks},r={args.rank})"
    test_metrics["bundle_path"] = args.out_bundle
    test_metrics["best_config"] = {
        "head": best_pack["head"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "target_val_far": args.target_val_far,
    }

    out_bundle = Path(args.out_bundle)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle_obj = {
        "schema_version": "1.3",
        "created_at": datetime.datetime.now().isoformat(),
        "dataset": f"{args.dataset}_base_lora",
        "dataset_root_rel": meta["root_dir"],
        "backbone_name": args.backbone,
        "backbone_patch_state_dict": patch_sd,
        "img_size": args.img_size,
        "labels": labels,
        "train_embeds_norm": train_emb.astype(np.float16),
        "train_y": train_y,
        "train_paths": [r.path for r in train_recs],
        "clf": best_pack["clf"],
        "temperature": best_pack["t_clf"],
        "alpha_retrieval": best_pack["alpha_retrieval"],
        "post_fusion_temp": best_pack["post_temp"],
        "knn_k": best_pack["knn_k"],
        "knn_tau": best_pack["knn_tau"],
        "thresholds": op_th,
    }
    with out_bundle.open("wb") as f:
        pickle.dump(bundle_obj, f)

    day = datetime.datetime.now().strftime("%Y%m%d")
    out_dir = PROJECT_ROOT / "experiments" / f"{day}_dinov2_base_lora_unified_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== DINOv2-Base + Top-4 LoRA 最终测试集报告 ===", flush=True)
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"\n[saved] 独立 LoRA 模型包已保存：{out_bundle}", flush=True)


if __name__ == "__main__":
    main()
