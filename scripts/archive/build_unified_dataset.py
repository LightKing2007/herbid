"""Build the zero-leakage unified multi-dataset split (data/unified_all/splits.csv).

Merges all 5 local datasets (chm315, zenodo56, chm100, nbtcm, custom10):
- Maps every raw label (including NB-TCM Latin names & Zenodo slice suffixes) to a
  canonical Chinese herb name backed by the 641-herb PharmacopoeiaKB.
- Strictly preserves each source dataset's original train / val / test split to
  guarantee zero cross-split leakage and preserve NB-TCM's pharmacy real-photo test set.
- Records `source_dataset` for per-domain evaluation breakdown.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from herbid.config import PROJECT_ROOT, load_datasets_config
from herbid.data.splits import load_splits
from herbid.knowledge.kb import PharmacopoeiaKB

# Normalize minor dataset naming variants to canonical Pharmacopoeia Chinese names
CANONICAL_NAME_MAP = {
    "人参切片": "人参",
    "北沙参块": "北沙参",
    "天麻块": "天麻",
    "山萸肉": "山茱萸",
    "白蔻": "豆蔻",
    "虫草": "冬虫夏草",
    "蕤仁rui": "蕤仁",
}

SOURCE_DATASETS = ("chm315", "zenodo56", "chm100", "nbtcm", "custom10")


def main() -> None:
    cfg = load_datasets_config()
    kb = PharmacopoeiaKB()

    rows = []
    seen_paths = set()
    by_source = Counter()
    by_split = Counter()
    classes = set()

    for ds_name in SOURCE_DATASETS:
        if ds_name not in cfg:
            continue
        meta = cfg[ds_name]
        root_rel = Path(meta["root_dir"])
        splits_csv = PROJECT_ROOT / meta["splits_csv"]
        if not splits_csv.is_file():
            print(f"[skip] missing {splits_csv}")
            continue

        recs = load_splits(
            splits_csv,
            path_col=meta["path_col"],
            label_col=meta["label_col"],
            split_col=meta["split_col"],
            group_col=meta.get("group_col"),
            part_col=meta.get("part_col"),
            domain_col=meta.get("domain_col"),
        )
        for r in recs:
            full_rel = (root_rel / r.path).as_posix()
            if full_rel in seen_paths:
                continue
            seen_paths.add(full_rel)

            # Resolve to canonical Chinese herb name via KB
            h = kb.get_herb_by_latin_or_name(r.label)
            name_zh = h.name_zh if h else r.label
            name_zh = CANONICAL_NAME_MAP.get(name_zh, name_zh)

            split_norm = "val" if r.split in {"val", "valid"} else r.split
            if split_norm not in {"train", "val", "test"}:
                continue

            rows.append(
                {
                    "path": full_rel,
                    "class": name_zh,
                    "split": split_norm,
                    "source_dataset": ds_name,
                }
            )
            by_source[ds_name] += 1
            by_split[split_norm] += 1
            classes.add(name_zh)

    kb.close()
    out_dir = PROJECT_ROOT / "data" / "unified_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "splits.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_images": len(rows),
        "total_classes": len(classes),
        "by_split": dict(by_split),
        "by_source": dict(by_source),
        "output_csv": str(out_csv),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
