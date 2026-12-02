"""Phase 1 training, calibration, retrieval, and archiving pipeline for L1/E and L2/C."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import platform
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from herbid.config import PROJECT_ROOT, assert_dataset_allowed, load_datasets_config
from herbid.data.splits import SplitRecord, load_splits, validate_splits_no_leakage
from herbid.decision.calibration import TemperatureScaler, calibrate_operating_thresholds
from herbid.eval.metrics import (
    brier_score,
    expected_calibration_error,
    far_with_upper_bound,
    hierarchical_consistency,
    macro_f1,
    ood_auroc,
    risk_coverage_aurc,
    topk_accuracy,
)
from herbid.vision.models import DINOv2FeatureBackbone, DualHeadEdgeNet, select_device
from herbid.vision.retrieval import TrainOnlyVectorIndex


class HerbSplitDataset(Dataset):
    def __init__(
        self,
        records: Sequence[SplitRecord],
        root_dir: Path,
        label_to_idx: Dict[str, int],
        part_to_idx: Optional[Dict[str, int]],
        transform: transforms.Compose,
    ) -> None:
        self.records = list(records)
        self.root_dir = Path(root_dir)
        self.label_to_idx = label_to_idx
        self.part_to_idx = part_to_idx or {}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int, int]:
        rec = self.records[idx]
        with Image.open(self.root_dir / rec.path) as im:
            img = im.convert("RGB")
        tensor = self.transform(img)
        y = self.label_to_idx[rec.label]
        p = self.part_to_idx.get(rec.part, -1) if rec.part else -1
        return tensor, y, p, idx


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_transforms(img_size: int, is_train: bool) -> transforms.Compose:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def _evaluate_and_archive(
    exp_dir: Path,
    config: Dict[str, object],
    splits_csv: Path,
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_embeds: np.ndarray,
    test_records: Sequence[SplitRecord],
    test_logits: np.ndarray,
    test_targets: np.ndarray,
    test_embeds: np.ndarray,
    train_records: Sequence[SplitRecord],
    train_embeds: np.ndarray,
    idx_to_label: List[str],
    test_part_preds: Optional[List[str]],
    herb_to_part: Dict[str, str],
    avg_latency_ms: float,
) -> Dict[str, object]:
    # 1. Fit train-only vector index
    vindex = TrainOnlyVectorIndex()
    vindex.build(
        embeddings=train_embeds,
        labels=[r.label for r in train_records],
        paths=[r.path for r in train_records],
        splits=[r.split for r in train_records],
        groups=[r.group for r in train_records],
    )
    _, val_min_dists = vindex.search(val_embeds, top_k=5)
    test_hits, test_min_dists = vindex.search(test_embeds, top_k=5)

    # 2. Temperature scaling on val split only
    scaler = TemperatureScaler()
    raw_val_probs = scaler.predict_proba(val_logits)  # T=1.0
    raw_test_probs = scaler.predict_proba(test_logits)  # T=1.0

    best_temp = scaler.fit(val_logits, val_targets)
    cal_val_probs = scaler.predict_proba(val_logits)
    cal_test_probs = scaler.predict_proba(test_logits)

    # 3. Calibrate operating thresholds on val split only
    op_thresholds = calibrate_operating_thresholds(cal_val_probs, val_targets, val_min_dists)

    # 4. Compute test metrics
    y_true = [idx_to_label[i] for i in test_targets]
    sorted_idx = np.argsort(-cal_test_probs, axis=1)
    topk_labels = [[idx_to_label[j] for j in row[:5]] for row in sorted_idx]
    y_pred = [row[0] for row in topk_labels]

    raw_top1_conf = [float(raw_test_probs[i, sorted_idx[i, 0]]) for i in range(len(y_true))]
    cal_top1_conf = [float(cal_test_probs[i, sorted_idx[i, 0]]) for i in range(len(y_true))]
    cal_top2_conf = [
        float(cal_test_probs[i, sorted_idx[i, 1]]) if cal_test_probs.shape[1] > 1 else 0.0
        for i in range(len(y_true))
    ]
    correct = [yp == yt for yp, yt in zip(y_pred, y_true)]

    # Auto-accept subset under val-calibrated thresholds
    auto_correct: List[bool] = []
    decision_states: List[str] = []
    for i in range(len(y_true)):
        margin = cal_top1_conf[i] - cal_top2_conf[i]
        if (
            cal_top1_conf[i] >= op_thresholds["l4_high_conf_min"]
            and margin >= op_thresholds["l4_margin_min"]
            and float(test_min_dists[i]) <= op_thresholds["l4_ood_distance_max"]
        ):
            decision_states.append("AUTO_SUGGEST")
            auto_correct.append(correct[i])
        elif cal_top1_conf[i] >= op_thresholds["l4_mid_conf_min"]:
            decision_states.append("NEED_SUPPLEMENT")
        else:
            decision_states.append("REJECT_TO_PHARMACIST")

    # Retrieval-only Top-1
    ret_top1 = sum(1 for yt, hits in zip(y_true, test_hits) if hits and hits[0].label == yt) / max(1, len(y_true))

    metrics: Dict[str, object] = {
        "group1_recognition": {
            "top1_acc": round(topk_accuracy(y_true, topk_labels, k=1), 4),
            "top5_acc": round(topk_accuracy(y_true, topk_labels, k=5), 4),
            "macro_f1": round(macro_f1(y_true, y_pred), 4),
            "retrieval_top1_acc": round(ret_top1, 4),
            "hierarchical_consistency": round(
                hierarchical_consistency(test_part_preds, y_pred, herb_to_part), 4
            )
            if test_part_preds
            else None,
        },
        "group2_calibration": {
            "temperature": round(best_temp, 4),
            "ece_before": round(expected_calibration_error(raw_top1_conf, correct), 4),
            "ece_after": round(expected_calibration_error(cal_top1_conf, correct), 4),
            "brier_after": round(brier_score(cal_top1_conf, correct), 4),
            "aurc": round(risk_coverage_aurc(cal_top1_conf, correct), 4),
        },
        "group3_safety": {
            "auto_coverage": round(len(auto_correct) / max(1, len(y_true)), 4),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in far_with_upper_bound(auto_correct).items()},
            "val_calibrated_thresholds": op_thresholds,
        },
        "latency": {
            "avg_inference_ms_per_image": round(avg_latency_ms, 2),
        },
    }

    # 5. Archive artifacts per docs/02 Section 5
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "timestamp": datetime.datetime.now().isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(config.get("device")),
        "splits_csv_sha256": _file_sha256(splits_csv),
        "n_train": len(train_records),
        "n_val": len(val_targets),
        "n_test": len(test_records),
    }
    (exp_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (exp_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    with (exp_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "group", "y_true", "y_pred", "top1_prob", "min_cosine_dist", "decision_state", "correct"])
        for i, rec in enumerate(test_records):
            w.writerow(
                [
                    rec.path,
                    rec.group or "",
                    y_true[i],
                    y_pred[i],
                    round(cal_top1_conf[i], 4),
                    round(float(test_min_dists[i]), 4),
                    decision_states[i],
                    int(correct[i]),
                ]
            )

    with (exp_dir / "error_analysis.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "y_true", "y_pred", "top1_prob", "decision_state"])
        for i, rec in enumerate(test_records):
            if not correct[i]:
                w.writerow([rec.path, y_true[i], y_pred[i], round(cal_top1_conf[i], 4), decision_states[i]])

    return metrics


def run_edge_mobilenet(
    dataset_name: str,
    track: str = "A",
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 3e-4,
    img_size: int = 224,
    seed: int = 42,
    exp_tag: Optional[str] = None,
    freeze_backbone: bool = False,
) -> Dict[str, object]:
    """Train & evaluate L1/E MobileNetV3-Large (coarse+fine dual-head) on a leak-free dataset."""
    _set_seed(seed)
    meta = assert_dataset_allowed(dataset_name, track=track)
    root_dir = PROJECT_ROOT / meta["root_dir"]
    splits_csv = PROJECT_ROOT / meta["splits_csv"]
    records = load_splits(
        splits_csv,
        path_col=meta["path_col"],
        label_col=meta["label_col"],
        split_col=meta["split_col"],
        group_col=meta.get("group_col"),
        part_col=meta.get("part_col"),
        domain_col=meta.get("domain_col"),
    )
    leak = validate_splits_no_leakage(records)
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected in {dataset_name}: {leak}")

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    if not val_recs:
        rng = random.Random(seed)
        train_copy = list(train_recs)
        rng.shuffle(train_copy)
        cut = max(1, int(len(train_copy) * 0.15))
        val_recs = train_copy[:cut]
        train_recs = train_copy[cut:]

    labels = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(labels)}
    parts = sorted({r.part for r in records if r.part})
    part_to_idx = {p: i for i, p in enumerate(parts)}
    herb_to_part = {r.label: r.part for r in records if r.part}

    train_ds = HerbSplitDataset(train_recs, root_dir, label_to_idx, part_to_idx, _build_transforms(img_size, True))
    val_ds = HerbSplitDataset(val_recs, root_dir, label_to_idx, part_to_idx, _build_transforms(img_size, False))
    test_ds = HerbSplitDataset(test_recs, root_dir, label_to_idx, part_to_idx, _build_transforms(img_size, False))
    train_eval_ds = HerbSplitDataset(train_recs, root_dir, label_to_idx, part_to_idx, _build_transforms(img_size, False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = select_device()
    model = DualHeadEdgeNet(num_classes=len(labels), num_parts=len(parts)).to(device)

    if freeze_backbone:
        @torch.no_grad()
        def extract_feats(loader: DataLoader, tag: str) -> Tuple[np.ndarray, np.ndarray, float]:
            model.eval()
            embs, ys = [], []
            t0 = time.perf_counter()
            n = 0
            for xb, yb, _, _ in loader:
                xb = xb.to(device)
                _, _, feats = model(xb)
                embs.append(feats.cpu().numpy())
                ys.append(yb.numpy())
                n += xb.shape[0]
            dt = time.perf_counter() - t0
            print(f"[edge_probe/{dataset_name}] {tag}: {n} imgs in {dt:.1f}s ({dt*1000/max(1,n):.1f} ms/img)", flush=True)
            return np.concatenate(embs, axis=0), np.concatenate(ys, axis=0), dt * 1000.0 / max(1, n)

        train_embeds, train_y, _ = extract_feats(train_eval_loader, "train")
        val_embeds, val_targets, _ = extract_feats(val_loader, "val")
        test_embeds, test_targets, avg_ms = extract_feats(test_loader, "test")

        def _norm(x: np.ndarray) -> np.ndarray:
            return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

        clf = LogisticRegression(max_iter=1000, C=10.0)
        clf.fit(_norm(train_embeds), train_y)
        val_logits = clf.decision_function(_norm(val_embeds))
        test_logits = clf.decision_function(_norm(test_embeds))

        day = datetime.datetime.now().strftime("%Y%m%d")
        exp_id = exp_tag or f"A1_edge_mobilenetv3_probe_{dataset_name}"
        exp_dir = PROJECT_ROOT / "experiments" / f"{day}_{exp_id}"
        cfg = {
            "exp_id": exp_id,
            "dataset": dataset_name,
            "track": track,
            "model": "mobilenetv3_large_100_frozen_probe",
            "freeze_backbone": True,
            "batch_size": batch_size,
            "img_size": img_size,
            "seed": seed,
            "device": str(device),
        }
        return _evaluate_and_archive(
            exp_dir,
            cfg,
            splits_csv,
            val_logits,
            val_targets,
            val_embeds,
            test_recs,
            test_logits,
            test_targets,
            test_embeds,
            train_recs,
            train_embeds,
            labels,
            None,
            herb_to_part,
            avg_ms,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        running_loss = 0.0
        for step, (xb, yb, pb, _) in enumerate(train_loader, start=1):
            xb, yb, pb = xb.to(device), yb.to(device), pb.to(device)
            opt.zero_grad()
            fine_logits, part_logits, _ = model(xb)
            loss = ce(fine_logits, yb)
            if part_logits is not None and (pb >= 0).any():
                valid = pb >= 0
                loss = loss + 0.3 * ce(part_logits[valid], pb[valid])
            loss.backward()
            opt.step()
            running_loss += float(loss.item())
        print(
            f"[edge/{dataset_name}] epoch {epoch}/{epochs} loss={running_loss / max(1, len(train_loader)):.4f} "
            f"time={time.perf_counter() - t_ep:.1f}s device={device}",
            flush=True,
        )

    @torch.no_grad()
    def infer(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[List[str]], float]:
        model.eval()
        all_logits, all_targets, all_embeds = [], [], []
        all_parts: List[str] = []
        t0 = time.perf_counter()
        n_imgs = 0
        for xb, yb, _, _ in loader:
            xb = xb.to(device)
            fine_logits, part_logits, feats = model(xb)
            all_logits.append(fine_logits.cpu().numpy())
            all_targets.append(yb.numpy())
            all_embeds.append(feats.cpu().numpy())
            if part_logits is not None:
                p_idx = part_logits.argmax(dim=1).cpu().tolist()
                all_parts.extend([parts[i] for i in p_idx])
            n_imgs += xb.shape[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_imgs)
        return (
            np.concatenate(all_logits, axis=0),
            np.concatenate(all_targets, axis=0),
            np.concatenate(all_embeds, axis=0),
            all_parts if parts else None,
            elapsed_ms,
        )

    _, _, train_embeds, _, _ = infer(train_eval_loader)
    val_logits, val_targets, val_embeds, _, _ = infer(val_loader)
    test_logits, test_targets, test_embeds, test_part_preds, avg_ms = infer(test_loader)

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_id = exp_tag or f"A1_edge_mobilenetv3_{dataset_name}"
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_{exp_id}"
    cfg = {
        "exp_id": exp_id,
        "dataset": dataset_name,
        "track": track,
        "model": "mobilenetv3_large_100",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "img_size": img_size,
        "seed": seed,
        "device": str(device),
    }
    return _evaluate_and_archive(
        exp_dir,
        cfg,
        splits_csv,
        val_logits,
        val_targets,
        val_embeds,
        test_recs,
        test_logits,
        test_targets,
        test_embeds,
        train_recs,
        train_embeds,
        labels,
        test_part_preds,
        herb_to_part,
        avg_ms,
    )


def run_dinov2_linear_faiss(
    dataset_name: str,
    track: str = "A",
    backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
    batch_size: int = 32,
    img_size: int = 224,
    seed: int = 42,
    exp_tag: Optional[str] = None,
) -> Dict[str, object]:
    """Extract DINOv2 embeddings + fit linear head + train-only retrieval + calibration."""
    _set_seed(seed)
    meta = assert_dataset_allowed(dataset_name, track=track)
    root_dir = PROJECT_ROOT / meta["root_dir"]
    splits_csv = PROJECT_ROOT / meta["splits_csv"]
    records = load_splits(
        splits_csv,
        path_col=meta["path_col"],
        label_col=meta["label_col"],
        split_col=meta["split_col"],
        group_col=meta.get("group_col"),
        part_col=meta.get("part_col"),
        domain_col=meta.get("domain_col"),
    )
    leak = validate_splits_no_leakage(records)
    if not leak["ok"]:
        raise RuntimeError(f"Leakage detected in {dataset_name}: {leak}")

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split in {"val", "valid"}]
    test_recs = [r for r in records if r.split == "test"]
    if not val_recs:
        rng = random.Random(seed)
        train_copy = list(train_recs)
        rng.shuffle(train_copy)
        cut = max(1, int(len(train_copy) * 0.15))
        val_recs = train_copy[:cut]
        train_recs = train_copy[cut:]

    labels = sorted({r.label for r in records})
    label_to_idx = {c: i for i, c in enumerate(labels)}
    herb_to_part = {r.label: r.part for r in records if r.part}

    tf = _build_transforms(img_size, False)
    train_loader = DataLoader(HerbSplitDataset(train_recs, root_dir, label_to_idx, None, tf), batch_size=batch_size)
    val_loader = DataLoader(HerbSplitDataset(val_recs, root_dir, label_to_idx, None, tf), batch_size=batch_size)
    test_loader = DataLoader(HerbSplitDataset(test_recs, root_dir, label_to_idx, None, tf), batch_size=batch_size)

    device = select_device()
    model = DINOv2FeatureBackbone(backbone_name=backbone_name, pretrained=True).to(device)
    model.eval()

    @torch.no_grad()
    def extract(loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, float]:
        embs, ys = [], []
        t0 = time.perf_counter()
        n = 0
        for xb, yb, _, _ in loader:
            xb = xb.to(device)
            feats = model(xb).cpu().numpy()
            embs.append(feats)
            ys.append(yb.numpy())
            n += xb.shape[0]
        return np.concatenate(embs, axis=0), np.concatenate(ys, axis=0), (time.perf_counter() - t0) * 1000.0 / max(1, n)

    train_embeds, train_y, _ = extract(train_loader)
    val_embeds, val_y, _ = extract(val_loader)
    test_embeds, test_y, avg_ms = extract(test_loader)

    # L2-normalize features for linear probe
    def norm(x: np.ndarray) -> np.ndarray:
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)

    clf = LogisticRegression(max_iter=1000, C=10.0)
    clf.fit(norm(train_embeds), train_y)
    val_logits = clf.decision_function(norm(val_embeds))
    test_logits = clf.decision_function(norm(test_embeds))

    day = datetime.datetime.now().strftime("%Y%m%d")
    exp_id = exp_tag or f"A3_dinov2_retrieval_{dataset_name}"
    exp_dir = PROJECT_ROOT / "experiments" / f"{day}_{exp_id}"
    cfg = {
        "exp_id": exp_id,
        "dataset": dataset_name,
        "track": track,
        "model": backbone_name,
        "img_size": img_size,
        "seed": seed,
        "device": str(device),
    }
    return _evaluate_and_archive(
        exp_dir,
        cfg,
        splits_csv,
        val_logits,
        val_y,
        val_embeds,
        test_recs,
        test_logits,
        test_y,
        test_embeds,
        train_recs,
        train_embeds,
        labels,
        None,
        herb_to_part,
        avg_ms,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="HerbID Phase 1 Vision Baseline Runner")
    ap.add_argument("--mode", choices=["edge", "dinov2"], required=True)
    ap.add_argument("--dataset", choices=["nbtcm", "chm100", "zenodo56", "chm315"], required=True)
    ap.add_argument("--track", choices=["A", "B"], default="A")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--exp-tag", default=None)
    ap.add_argument("--freeze-backbone", action="store_true")
    args = ap.parse_args()

    if args.mode == "edge":
        res = run_edge_mobilenet(
            dataset_name=args.dataset,
            track=args.track,
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=args.img_size,
            exp_tag=args.exp_tag,
            freeze_backbone=args.freeze_backbone,
        )
    else:
        res = run_dinov2_linear_faiss(
            dataset_name=args.dataset,
            track=args.track,
            batch_size=args.batch_size,
            img_size=args.img_size,
            exp_tag=args.exp_tag,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
