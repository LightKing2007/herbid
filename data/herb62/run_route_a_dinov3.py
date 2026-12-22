"""Herb62 Route A reproducible training, anonymous inference, official scoring & latency benchmark.

Follows `data/herb62/多组操作说明.md` v2 strictly:
- Frozen pretrained backbone (`eval()`), 224x224 direct bilinear resize, ImageNet norm, zero augmentation.
- Single 62-class nn.Linear(feat_dim, 62, bias=True) head.
- 20 epochs, batch_size=32 (drop_last=False), CrossEntropyLoss (no weights, no label smoothing),
  AdamW(lr=1e-3, weight_decay=0.01), CosineAnnealingLR(T_max=20, eta_min=0.0), per-epoch step, no warmup/early-stop.
- 3 independent seeds (42, 43, 44), model selection strictly by val 62-class Macro-F1 (tie -> earlier epoch).
- Anonymous inference reads ONLY `inputs/val/*.png` and `inputs/test/*.png` sorted by image_id.
- Scores via `benchmark.py score` and `benchmark.py summary`, measures batch=1 latency (30 warmup + 200 sync runs),
  and appends verified rows to `results.csv`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

HERB62_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = HERB62_ROOT.parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from herbid.vision.bundle_io import load_bundle
from herbid.vision.lora import apply_backbone_patch
from herbid.vision.models import VisionFeatureBackbone

PRETRAINED_SAFETENSORS = PROJECT_ROOT / "models" / "pretrained" / "vit_base_patch16_dinov3" / "model.safetensors"
V51_BUNDLE = PROJECT_ROOT / "models" / "herbid_v5.1_dinov3b_320_423cls"


def _ident(row: Dict[str, str]) -> str:
    return hashlib.sha256(("herb62-v1-" + row["sha256"]).encode()).hexdigest()[:20]


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _macro_f1_62(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 62) -> float:
    f1s: List[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        n = int(np.sum(y_true == c))
        m = int(np.sum(y_pred == c))
        f1s.append((2.0 * tp / (m + n)) if (m + n) > 0 else 0.0)
    return float(statistics.mean(f1s))


def _ensure_anonymous_inputs(rows: List[Dict[str, str]]) -> None:
    for split in ("val", "test"):
        expected = {_ident(r) + ".png" for r in rows if r["split"] == split}
        actual = {p.name for p in (HERB62_ROOT / "inputs" / split).glob("*.png")}
        if actual != expected:
            subprocess.run(
                [sys.executable, str(HERB62_ROOT / "benchmark.py"), "prepare"],
                check=True,
                cwd=HERB62_ROOT,
            )
            return


def _route_a_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _load_backbone(variant: str, device: torch.device) -> Tuple[VisionFeatureBackbone, str, str, str]:
    backbone_name = "vit_base_patch16_dinov3.lvd1689m"
    model = VisionFeatureBackbone(
        backbone_name=backbone_name,
        pretrained=True,
        local_weights_path=PRETRAINED_SAFETENSORS,
    )
    if variant == "pretrained":
        model_id = "dinov3_base_lvd1689m"
        weights_desc = "timm:vit_base_patch16_dinov3.lvd1689m (local model.safetensors)"
    elif variant == "herbid_v5_1":
        bundle = load_bundle(V51_BUNDLE)
        apply_backbone_patch(model, bundle["backbone_patch_state_dict"])
        model_id = "herbid_v5_1_dinov3_base_lora_wise70"
        weights_desc = "HerbID V5.1 merged DINOv3-Base Top-6 LoRA(r=16) + WiSE-FT(0.70)"
    else:
        raise ValueError(f"Unknown variant: {variant}")

    for p in model.parameters():
        p.requires_grad = False
    model = model.to(device).eval()
    pool_method = str(getattr(model.backbone, "global_pool", "token/default"))
    return model, model_id, weights_desc, pool_method


@torch.no_grad()
def _extract_features(
    model: VisionFeatureBackbone,
    items: List[Tuple[str, Path]],
    tf: transforms.Compose,
    device: torch.device,
    batch_size: int,
    exif_transpose: bool,
    tag: str,
) -> Tuple[List[str], np.ndarray]:
    ids: List[str] = []
    feats: List[np.ndarray] = []
    buf: List[torch.Tensor] = []
    t0 = time.perf_counter()

    def flush() -> None:
        if not buf:
            return
        xb = torch.stack(buf, dim=0).to(device)
        out = model(xb).float().cpu().numpy()
        feats.append(out)
        buf.clear()

    for i, (item_id, p) in enumerate(items, start=1):
        with Image.open(p) as im:
            rgb = (ImageOps.exif_transpose(im) if exif_transpose else im).convert("RGB")
            buf.append(tf(rgb))
        ids.append(item_id)
        if len(buf) >= batch_size:
            flush()
        if i % 200 == 0 or i == len(items):
            print(f"  [feat/{tag}] {i}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    flush()
    return ids, np.concatenate(feats, axis=0).astype(np.float32)


def _train_one_seed(
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    val_ids: List[str],
    test_ids: List[str],
    run_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    feat_dim = x_train.shape[1]
    head = nn.Linear(feat_dim, 62, bias=True).to(device)
    trainable_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    ds_tr = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=False, generator=gen)

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=0.0)
    loss_fn = nn.CrossEntropyLoss()

    x_va_t = torch.from_numpy(x_val).to(device)
    x_te_t = torch.from_numpy(x_test).to(device)

    best_f1 = -1.0
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    logs: List[Dict[str, Any]] = []

    for ep in range(1, 21):
        cur_lr = float(opt.param_groups[0]["lr"])
        head.train()
        tot_loss, seen = 0.0, 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(head(xb), yb)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(yb)
            seen += len(yb)
        sched.step()

        head.eval()
        with torch.no_grad():
            va_preds = head(x_va_t).argmax(dim=1).cpu().numpy()
        va_acc = float(np.mean(va_preds == y_val))
        va_f1 = _macro_f1_62(y_val, va_preds, 62)

        logs.append(
            {
                "epoch": ep,
                "lr": round(cur_lr, 8),
                "train_loss": round(tot_loss / seen, 6),
                "val_accuracy": round(va_acc, 6),
                "val_macro_f1": round(va_f1, 6),
            }
        )
        # Strictly '>' so ties select the earlier epoch
        if va_f1 > best_f1:
            best_f1 = va_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    torch.save(best_state, run_dir / "best_head.pt")
    (run_dir / "train_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Inference with best checkpoint ONLY ONCE on anonymous val & test
    head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    head.eval()
    with torch.no_grad():
        val_pred_ids = head(x_va_t).argmax(dim=1).cpu().numpy().tolist()
        test_pred_ids = head(x_te_t).argmax(dim=1).cpu().numpy().tolist()

    def _write_pred(template_name: str, out_name: str, ids_list: List[str], preds_list: List[int]) -> Path:
        pred_map = {iid: str(pid) for iid, pid in zip(ids_list, preds_list)}
        tpl_rows = _read_csv(HERB62_ROOT / template_name)
        out_p = run_dir / out_name
        with out_p.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "pred_id"])
            for r in tpl_rows:
                w.writerow([r["image_id"], pred_map[r["image_id"]]])
        return out_p

    val_csv = _write_pred("val_template.csv", "val.csv", val_ids, val_pred_ids)
    test_csv = _write_pred("test_template.csv", "test.csv", test_ids, test_pred_ids)

    # Official scoring via benchmark.py
    subprocess.run([sys.executable, str(HERB62_ROOT / "benchmark.py"), "score", "val", str(val_csv)], check=True, cwd=HERB62_ROOT)
    subprocess.run([sys.executable, str(HERB62_ROOT / "benchmark.py"), "score", "test", str(test_csv)], check=True, cwd=HERB62_ROOT)

    val_metrics = json.loads((run_dir / "val_val_scores" / "metrics.json").read_text(encoding="utf-8"))
    test_metrics = json.loads((run_dir / "test_test_scores" / "metrics.json").read_text(encoding="utf-8"))

    return {
        "seed": seed,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_metrics_path": run_dir / "test_test_scores" / "metrics.json",
    }


@torch.no_grad()
def _measure_latency(
    model: VisionFeatureBackbone,
    head_state_path: Path,
    val_pngs: List[Path],
    tf: transforms.Compose,
    device: torch.device,
) -> Tuple[float, float]:
    head = nn.Linear(model.feat_dim, 62, bias=True).to(device)
    head.load_state_dict({k: v.to(device) for k, v in torch.load(head_state_path, map_location="cpu", weights_only=True).items()})
    model.eval()
    head.eval()

    # Load RGB PIL images into memory (disk read excluded per protocol)
    mem_imgs: List[Image.Image] = []
    for p in val_pngs[:230]:
        with Image.open(p) as im:
            mem_imgs.append(im.convert("RGB").copy())

    # 30 warmup + 200 timed sync iterations, batch=1
    for i in range(30):
        x = tf(mem_imgs[i % len(mem_imgs)]).unsqueeze(0).to(device)
        _ = int(head(model(x)).argmax(dim=1).item())
    _sync_device(device)

    times_ms: List[float] = []
    for i in range(200):
        im = mem_imgs[(30 + i) % len(mem_imgs)]
        _sync_device(device)
        t0 = time.perf_counter()
        x = tf(im).unsqueeze(0).to(device)
        _ = int(head(model(x)).argmax(dim=1).item())
        _sync_device(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    times_sorted = sorted(times_ms)
    median_ms = statistics.median(times_sorted)
    p95_idx = min(len(times_sorted) - 1, int(round(0.95 * (len(times_sorted) - 1))))
    p95_ms = times_sorted[p95_idx]
    return round(median_ms, 2), round(p95_ms, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["pretrained", "herbid_v5_1"], default="pretrained")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = _select_device(args.device)
    model, model_id, weights_desc, pool_method = _load_backbone(args.variant, device)
    print(f"[Route A] variant={args.variant} | model={model_id} | device={device} | pool={pool_method} | dim={model.feat_dim}", flush=True)

    route_dir = HERB62_ROOT / "runs" / model_id / "A"
    feat_dir = route_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    tf = _route_a_transform()
    split_rows = _read_csv(HERB62_ROOT / "split.csv")
    _ensure_anonymous_inputs(split_rows)

    # 1. Extract or load split-isolated features
    tr_cache = feat_dir / "train.npz"
    if tr_cache.is_file():
        z = np.load(tr_cache)
        x_train, y_train = z["x"], z["y"]
    else:
        tr_rows = [r for r in split_rows if r["split"] == "train"]
        tr_items = [(_ident(r), HERB62_ROOT / r["path"]) for r in tr_rows]
        _, x_train = _extract_features(model, tr_items, tf, device, args.batch_size, exif_transpose=True, tag="train")
        y_train = np.array([int(r["class_id"]) for r in tr_rows], dtype=np.int64)
        np.savez(tr_cache, x=x_train, y=y_train)

    val_pngs = sorted((HERB62_ROOT / "inputs" / "val").glob("*.png"))
    va_cache = feat_dir / "val.npz"
    if va_cache.is_file():
        z = np.load(va_cache, allow_pickle=True)
        val_ids, x_val = z["ids"].tolist(), z["x"]
    else:
        va_items = [(p.stem, p) for p in val_pngs]
        val_ids, x_val = _extract_features(model, va_items, tf, device, args.batch_size, exif_transpose=False, tag="val")
        np.savez(va_cache, ids=np.array(val_ids), x=x_val)

    test_pngs = sorted((HERB62_ROOT / "inputs" / "test").glob("*.png"))
    te_cache = feat_dir / "test.npz"
    if te_cache.is_file():
        z = np.load(te_cache, allow_pickle=True)
        test_ids, x_test = z["ids"].tolist(), z["x"]
    else:
        te_items = [(p.stem, p) for p in test_pngs]
        test_ids, x_test = _extract_features(model, te_items, tf, device, args.batch_size, exif_transpose=False, tag="test")
        np.savez(te_cache, ids=np.array(test_ids), x=x_test)

    # Map anonymous val_ids to labels strictly for validation Macro-F1 selection
    val_truth = {_ident(r): int(r["class_id"]) for r in split_rows if r["split"] == "val"}
    y_val = np.array([val_truth[iid] for iid in val_ids], dtype=np.int64)

    # 2. Run 3 seeds (42, 43, 44)
    seed_results = []
    for seed in (42, 43, 44):
        res = _train_one_seed(
            seed=seed,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            val_ids=val_ids,
            test_ids=test_ids,
            run_dir=route_dir / str(seed),
            device=device,
        )
        seed_results.append(res)

    # 3. Official summary across 3 seeds
    subprocess.run(
        [sys.executable, str(HERB62_ROOT / "benchmark.py"), "summary"] + [str(r["test_metrics_path"]) for r in seed_results],
        check=True,
        cwd=HERB62_ROOT,
    )
    shutil.move(str(HERB62_ROOT / "summary.json"), str(route_dir / "summary.json"))
    summary = json.loads((route_dir / "summary.json").read_text(encoding="utf-8"))

    # 4. End-to-end latency on val (batch=1, 30 warmup + 200 timed)
    med_ms, p95_ms = _measure_latency(model, route_dir / "42" / "best_head.pt", val_pngs, tf, device)
    print(f"[Latency] device={device} fp32 batch=1 | median={med_ms} ms | p95={p95_ms} ms", flush=True)

    # Save full experiment metadata
    meta = {
        "model_id": model_id,
        "weights": weights_desc,
        "route": "A",
        "pool_method": pool_method,
        "feat_dim": model.feat_dim,
        "input_size": 224,
        "epochs": 20,
        "batch_size": 32,
        "optimizer": "AdamW(lr=1e-3, weight_decay=0.01)",
        "scheduler": "CosineAnnealingLR(T_max=20, eta_min=0.0)",
        "device": str(device),
        "precision": "fp32",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "latency_median_ms": med_ms,
        "latency_p95_ms": p95_ms,
        "summary": summary,
    }
    (route_dir / "experiment_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Append rows to results.csv (non-destructive)
    results_csv = HERB62_ROOT / "results.csv"
    existing_lines = results_csv.read_text(encoding="utf-8-sig").splitlines() if results_csv.is_file() else []
    existing_keys = set()
    for ln in existing_lines[1:]:
        parts = ln.split(",")
        if len(parts) >= 5:
            existing_keys.add((parts[1], parts[3], parts[4]))

    note = (
        f"pool={pool_method};frozen_linear_probe;local_safetensors"
        if args.variant == "pretrained"
        else f"pool={pool_method};domain_adapted_from_HerbID_V5_1_423cls_no_herb62"
    )
    group_label = "A" if args.variant == "pretrained" else "A_domain_adapted"

    with results_csv.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        for r in seed_results:
            key = (model_id, "A", str(r["seed"]))
            if key in existing_keys:
                continue
            vm = r["val_metrics"]
            tm = r["test_metrics"]
            w.writerow(
                [
                    group_label,
                    model_id,
                    weights_desc,
                    "A",
                    r["seed"],
                    len(y_train),
                    r["trainable_params"],
                    224,
                    20,
                    r["best_epoch"],
                    f"{vm['macro_f1']:.6f}",
                    f"{tm['accuracy']:.6f}",
                    f"{tm['macro_precision']:.6f}",
                    f"{tm['macro_recall']:.6f}",
                    f"{tm['macro_f1']:.6f}",
                    tm["invalid"],
                    str(device),
                    "fp32",
                    med_ms,
                    p95_ms,
                    note,
                ]
            )
    print(f"[Route A DONE] {model_id} -> {route_dir}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
