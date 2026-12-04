"""Build purified `data/unified_clean_v5/splits.csv` from `unified_all` + V5 data quality audit.

Design principles (strictly apples-to-apples evaluation):
1. Keeps `val` (18,160) and `test` (18,556) identical to `unified_all` so V5 metrics are directly
   comparable against V1-V4 and all external benchmarks (ResNet-50, Swin-Base, ConvNeXt-Base).
2. Purifies `train` by removing:
   - Cross-split near-duplicate leakage (val/test vs train sim >= 0.985)
   - Train-internal near-duplicate redundancy (same-class sim >= 0.990, greedy keep-first)
   - High-confidence mislabeled samples (Confident Learning + exact LOO k-NN)
   - Severe outliers / suspected non-herb dirty images
   - Low-resolution (<96px) and extreme-aspect-ratio (>4x) images
3. Safety floor: never drops a class below `min_train_per_class` (default 15) images.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from herbid.config import PROJECT_ROOT
from herbid.vision.single_image import _l2_normalize


def _load_path_set(csv_path: Path, col: str = "path", filter_fn=None) -> Set[str]:
    if not csv_path.is_file():
        return set()
    out: Set[str] = set()
    with csv_path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if filter_fn is None or filter_fn(r):
                out.add(r[col])
    return out


def _find_train_internal_dups(
    train_rows: List[Dict[str, str]],
    feats_path: Path,
    sim_threshold: float = 0.990,
) -> Set[str]:
    if not feats_path.is_file():
        raise FileNotFoundError(f"Missing V4 feature cache for train dedup: {feats_path}")
    z = np.load(feats_path)
    train_emb = _l2_normalize(z["train_emb"].astype(np.float32))
    train_y = z["train_y"].astype(np.int64)
    assert len(train_rows) == len(train_y), f"Row mismatch: {len(train_rows)} vs {len(train_y)}"

    by_cls: Dict[int, List[int]] = defaultdict(list)
    for i, y in enumerate(train_y):
        by_cls[int(y)].append(i)

    dup_paths: Set[str] = set()
    for _, idxs in by_cls.items():
        if len(idxs) < 2:
            continue
        sub = train_emb[idxs]
        sim_mat = sub @ sub.T
        np.fill_diagonal(sim_mat, -1.0)
        kept = np.ones(len(idxs), dtype=bool)
        for local_i in range(len(idxs)):
            if not kept[local_i]:
                continue
            dups = np.where(sim_mat[local_i, local_i + 1 :] >= sim_threshold)[0] + (local_i + 1)
            for d in dups:
                if kept[d]:
                    kept[d] = False
                    dup_paths.add(train_rows[idxs[int(d)]]["path"])
    return dup_paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Build purified data/unified_clean_v5/splits.csv")
    ap.add_argument("--src-splits", default="data/unified_all/splits.csv")
    ap.add_argument("--audit-dir", default="experiments/20261203_data_audit_v5")
    ap.add_argument("--feats-npz", default="models/unified_all_base_lora_feats.npz")
    ap.add_argument("--out-dir", default="data/unified_clean_v5")
    ap.add_argument("--dup-sim", type=float, default=0.990)
    ap.add_argument("--min-train-per-class", type=int, default=15)
    args = ap.parse_args()

    src_splits = PROJECT_ROOT / args.src_splits
    audit_dir = PROJECT_ROOT / args.audit_dir
    feats_path = PROJECT_ROOT / args.feats_npz
    if not feats_path.is_file():
        alt = PROJECT_ROOT / "models/archive/caches/unified_all_base_lora_feats.npz"
        if alt.is_file():
            feats_path = alt

    with src_splits.open(encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    train_rows = [r for r in all_rows if r["split"] == "train"]
    val_rows = [r for r in all_rows if r["split"] in {"val", "valid"}]
    test_rows = [r for r in all_rows if r["split"] == "test"]

    # Collect drop sets (strictly applied to train)
    drop_cross_leak = _load_path_set(
        audit_dir / "cross_split_dups.csv",
        col="train_path",
        filter_fn=lambda r: float(r["sim"]) >= 0.985,
    )
    drop_mislabeled = _load_path_set(audit_dir / "suspicious_mislabeled.csv", col="path")
    drop_outliers = _load_path_set(audit_dir / "severe_outliers.csv", col="path")
    drop_lowres = _load_path_set(audit_dir / "low_res_and_corrupted.csv", col="path")
    drop_internal_dup = _find_train_internal_dups(train_rows, feats_path, sim_threshold=args.dup_sim)

    # Priority-ordered filtering with per-class safety floor
    by_cls_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in train_rows:
        by_cls_rows[r["class"]].append(r)

    reason_counts: Counter[str] = Counter()
    kept_train: List[Dict[str, str]] = []
    dropped_log: List[Dict[str, str]] = []

    for cls_name, rows in sorted(by_cls_rows.items()):
        # Assign drop reason priority: cross_leak > mislabeled > lowres > outlier > internal_dup
        annotated = []
        for r in rows:
            p = r["path"]
            reason = ""
            if p in drop_cross_leak:
                reason = "cross_split_leakage"
            elif p in drop_mislabeled:
                reason = "high_conf_mislabeled"
            elif p in drop_lowres:
                reason = "low_res_or_extreme_ar"
            elif p in drop_outliers:
                reason = "severe_outlier"
            elif p in drop_internal_dup:
                reason = "train_internal_dup"
            annotated.append((r, reason))

        clean_cands = [r for r, reason in annotated if not reason]
        if len(clean_cands) >= args.min_train_per_class:
            kept_train.extend(clean_cands)
            for r, reason in annotated:
                if reason:
                    reason_counts[reason] += 1
                    dropped_log.append({**r, "drop_reason": reason})
        else:
            # Keep all clean candidates, then restore lowest-severity items up to min_train_per_class
            severity = {
                "train_internal_dup": 1,
                "severe_outlier": 2,
                "low_res_or_extreme_ar": 3,
                "high_conf_mislabeled": 4,
                "cross_split_leakage": 5,
            }
            kept_train.extend(clean_cands)
            need = args.min_train_per_class - len(clean_cands)
            bad = sorted([(r, reason) for r, reason in annotated if reason], key=lambda x: severity[x[1]])
            for r, reason in bad[:need]:
                kept_train.append(r)
                reason_counts["preserved_by_class_floor"] += 1
            for r, reason in bad[need:]:
                reason_counts[reason] += 1
                dropped_log.append({**r, "drop_reason": reason})

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "splits.csv"

    final_rows = kept_train + val_rows + test_rows
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset"])
        w.writeheader()
        w.writerows(final_rows)

    with (out_dir / "dropped_train_samples.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset", "drop_reason"])
        w.writeheader()
        w.writerows(dropped_log)

    cls_counts_after = Counter(r["class"] for r in kept_train)
    summary: Dict[str, Any] = {
        "source_splits": args.src_splits,
        "before": {
            "total": len(all_rows),
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
            "train_by_source": dict(Counter(r["source_dataset"] for r in train_rows)),
        },
        "after": {
            "total": len(final_rows),
            "train": len(kept_train),
            "val": len(val_rows),
            "test": len(test_rows),
            "total_classes": len(cls_counts_after),
            "min_train_class_count": min(cls_counts_after.values()),
            "max_train_class_count": max(cls_counts_after.values()),
            "train_by_source": dict(Counter(r["source_dataset"] for r in kept_train)),
        },
        "dropped_total": len(dropped_log),
        "dropped_by_reason": dict(reason_counts),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
