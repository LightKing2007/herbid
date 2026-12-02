"""Unified split loader, leakage validator, and NB-TCM-CHM leak-free split builder."""

from __future__ import annotations

import csv
import hashlib
import itertools
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SplitRecord:
    path: str
    label: str
    split: str
    group: Optional[str] = None
    part: Optional[str] = None
    domain: Optional[str] = None


def load_splits(
    csv_path: Path,
    path_col: str = "path",
    label_col: str = "class",
    split_col: str = "split",
    group_col: Optional[str] = "group",
    part_col: Optional[str] = None,
    domain_col: Optional[str] = None,
) -> List[SplitRecord]:
    records: List[SplitRecord] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            records.append(
                SplitRecord(
                    path=row[path_col].strip(),
                    label=row[label_col].strip(),
                    split=row[split_col].strip(),
                    group=row[group_col].strip() if group_col and group_col in row and row[group_col].strip() else None,
                    part=row[part_col].strip() if part_col and part_col in row and row[part_col].strip() else None,
                    domain=row[domain_col].strip() if domain_col and domain_col in row and row[domain_col].strip() else None,
                )
            )
    return records


def validate_splits_no_leakage(
    records: Sequence[SplitRecord],
    root_dir: Optional[Path] = None,
    check_file_md5: bool = False,
) -> Dict[str, object]:
    """Validate zero cross-split path overlap, group overlap, and optional MD5 overlap."""
    split_paths: Dict[str, set] = defaultdict(set)
    split_groups: Dict[str, set] = defaultdict(set)
    split_counts: Counter = Counter()

    for rec in records:
        split_counts[rec.split] += 1
        split_paths[rec.split].add(rec.path)
        if rec.group is not None:
            split_groups[rec.split].add(rec.group)

    path_overlaps: Dict[str, int] = {}
    group_overlaps: Dict[str, int] = {}
    splits = sorted(split_counts.keys())

    for s1, s2 in itertools.combinations(splits, 2):
        p_inter = split_paths[s1] & split_paths[s2]
        if p_inter:
            path_overlaps[f"{s1}&{s2}"] = len(p_inter)
        if split_groups:
            g_inter = split_groups[s1] & split_groups[s2]
            if g_inter:
                group_overlaps[f"{s1}&{s2}"] = len(g_inter)

    md5_overlaps: Dict[str, int] = {}
    if check_file_md5 and root_dir is not None:
        split_hashes: Dict[str, set] = defaultdict(set)
        for rec in records:
            fp = Path(root_dir) / rec.path
            if fp.is_file():
                digest = hashlib.md5(fp.read_bytes()).hexdigest()
                split_hashes[rec.split].add(digest)
        for s1, s2 in itertools.combinations(splits, 2):
            h_inter = split_hashes[s1] & split_hashes[s2]
            if h_inter:
                md5_overlaps[f"{s1}&{s2}"] = len(h_inter)

    ok = not path_overlaps and not group_overlaps and not md5_overlaps
    return {
        "ok": ok,
        "total_records": len(records),
        "split_counts": dict(split_counts),
        "path_overlaps": path_overlaps,
        "group_overlaps": group_overlaps,
        "md5_overlaps": md5_overlaps,
    }


def _dhash256_or_md5(path: Path) -> Tuple[Optional[int], str]:
    md5_hex = hashlib.md5(path.read_bytes()).hexdigest()
    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("L").resize((17, 16))
            px = list(im.getdata())
        v = 0
        for r in range(16):
            for c in range(16):
                v = (v << 1) | (1 if px[r * 17 + c] > px[r * 17 + c + 1] else 0)
        return v, md5_hex
    except Exception:
        return None, md5_hex


def build_nbtcm_splits(
    nbtcm_root: Path,
    out_csv: Path,
    val_ratio: float = 0.15,
    dhash_threshold: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Build leak-free splits.csv for NB-TCM-CHM.

    - Dataset 1 (web images): grouped by near-duplicate connected components (dhash + MD5),
      then split into train/val per group.
    - Dataset 2 (400 pharmacy mobile photos): strictly reserved as domain-shift `test` split.
    """
    nbtcm_root = Path(nbtcm_root)
    d1_root = nbtcm_root / "Dataset 1"
    d2_root = nbtcm_root / "Dataset 2"
    if not d1_root.is_dir() or not d2_root.is_dir():
        raise FileNotFoundError(f"Expected 'Dataset 1' and 'Dataset 2' under {nbtcm_root}")

    d1_items: List[Tuple[str, Path, Optional[int], str]] = []
    for cls_dir in sorted(d1_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        for f in sorted(cls_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                dh, md5_hex = _dhash256_or_md5(f)
                d1_items.append((cls_dir.name, f, dh, md5_hex))

    # Union-Find on exact MD5 + perceptual dhash <= threshold
    parent = list(range(len(d1_items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    md5_seen: Dict[str, int] = {}
    bands: List[Dict[int, List[int]]] = [defaultdict(list) for _ in range(16)]
    for idx, (_, _, dh, md5_hex) in enumerate(d1_items):
        if md5_hex in md5_seen:
            union(idx, md5_seen[md5_hex])
        else:
            md5_seen[md5_hex] = idx
        if dh is not None:
            for b in range(16):
                bands[b][(dh >> (16 * b)) & 0xFFFF].append(idx)

    pairs = set()
    for b in range(16):
        for idxs in bands[b].values():
            if 2 <= len(idxs) <= 300:
                for i, j in itertools.combinations(idxs, 2):
                    pairs.add((i, j) if i < j else (j, i))

    near_dups = 0
    for i, j in pairs:
        di, dj = d1_items[i][2], d1_items[j][2]
        if di is not None and dj is not None and (di ^ dj).bit_count() <= dhash_threshold:
            union(i, j)
            near_dups += 1

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(len(d1_items)):
        groups[find(idx)].append(idx)

    gids = sorted(groups.keys())
    random.Random(seed).shuffle(gids)
    val_cut = int(len(gids) * val_ratio)
    val_gids = set(gids[:val_cut])

    rows: List[Tuple[str, str, str, str, str]] = []
    for idx, (cls_name, path, _, _) in enumerate(d1_items):
        gid = find(idx)
        split = "val" if gid in val_gids else "train"
        rel = os.path.relpath(path, nbtcm_root)
        rows.append((rel, cls_name, f"d1_g{gid}", split, "web"))

    # Dataset 2: strictly test (pharmacy mobile domain)
    d2_count = 0
    for cls_dir in sorted(d2_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        for f in sorted(cls_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                rel = os.path.relpath(f, nbtcm_root)
                rows.append((rel, cls_dir.name, f"d2_p{d2_count}", "test", "pharmacy_mobile"))
                d2_count += 1

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "group", "split", "domain"])
        w.writerows(rows)

    counts = Counter(r[3] for r in rows)
    return {
        "out_csv": str(out_csv),
        "total": len(rows),
        "split_counts": dict(counts),
        "d1_groups": len(groups),
        "near_dup_pairs": near_dups,
    }
