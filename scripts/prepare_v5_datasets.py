"""Clean and integrate newly acquired datasets (`toxic_chm`, `roboflow_tcm99`) into `unified_clean_v5`.

Performs:
1. `data/toxic_chm`: Maps 47 pinyin classes to canonical Chinese names, removes corrupted/low-res (<96px),
   internal MD5 duplicates, and cross-split MD5 leaks -> writes `data/toxic_chm/splits.csv`.
2. `data/roboflow_tcm99`: Maps 50 YOLO classes to canonical Chinese names, removes empty/multi-class/low-res,
   deduplicates `.rf.` Roboflow augmented copies by `(class, base_stem)`, removes cross-split leaks,
   and creates stratified train/val + untouched test -> writes `data/roboflow_tcm99/splits.csv`.
3. Rebuilds `data/unified_clean_v5/splits.csv`:
   - Drops any missing/deleted file paths (e.g., removed `custom10` / `data/图片`)
   - Merges cleaned `chm315` + `zenodo56` + `chm100` + `nbtcm` + `toxic_chm` + `roboflow_tcm99`
   - Verifies 100% file existence and zero path overlap across splits.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

from herbid.config import PROJECT_ROOT

TOXIC_PINYIN_TO_ZH: Dict[str, str] = {
    "badou": "巴豆", "baifan": "白矾", "baifuzi": "白附子", "baiguo": "白果", "banmao": "斑蝥",
    "banxia": "半夏", "beidougen": "北豆根", "caowu": "草乌", "changshan": "常山", "chansu": "蟾酥",
    "chonglou": "重楼", "chuanlianzi": "川楝子", "gansui": "甘遂", "heshi": "鹤虱", "hongdaji": "红大戟",
    "huajiao": "花椒", "jili": "蒺藜", "jinqianbaihuashe": "金钱白花蛇", "jiulixiang": "九里香", "kulianpi": "苦楝皮",
    "langdu": "狼毒", "liangmianzhen": "两面针", "maqianzi": "马钱子", "mianmaguanzhong": "绵马贯众", "mubiezi": "木鳖子",
    "naoyanghua": "闹羊花", "qianjinzi": "千金子", "qianniuzi": "牵牛子", "quanxie": "全蝎", "shancigu": "山慈菇",
    "shanglu": "商陆", "shechuangzi": "蛇床子", "tiannanxing": "天南星", "tianxianzi": "天仙子", "tujingpi": "土荆皮",
    "wugong": "蜈蚣", "wuzhuyu": "吴茱萸", "xiangjiapi": "香加皮", "xiangsizi": "相思子", "xianmao": "仙茅",
    "xionghuang": "雄黄", "yadanzi": "鸦胆子", "yangjinhua": "洋金花", "yingsuqiao": "罂粟壳", "yuanhua": "芫花",
    "zhusha": "朱砂", "zhuyazao": "猪牙皂",
}

ROBOFLOW_IDX_TO_ZH: List[str] = [
    "当归", "羚羊角", "槟榔", "白术", "柴胡", "菊花", "川芎", "蝉蜕", "蛤壳", "薏苡仁",
    "黄连", "西红花", "姜黄", "山药", "杜仲", "土鳖虫", "川贝母", "大蒜", "银杏叶", "甘草",
    "山楂", "鱼腥草", "白茅根", "核桃仁", "大枣", "水蛭", "百合", "金银花", "罗汉果", "枸杞子",
    "厚朴", "桑椹", "乌梅", "莲子心", "莲子", "木蝴蝶", "牡蛎", "胖大海", "毕澄茄", "三七",
    "蜈蚣", "全蝎", "海马", "蛇蜕", "天麻", "通草", "鳖甲", "八角茴香", "栀子", "人参",
]


def _check_img_ok(path: Path, min_side: int = 96) -> Tuple[bool, str]:
    try:
        with Image.open(path) as im:
            w, h = im.size
        if min(w, h) < min_side:
            return False, "low_res"
        if max(w, h) / max(1, min(w, h)) > 4.5:
            return False, "extreme_ar"
        return True, "ok"
    except Exception:
        return False, "corrupt"


def clean_toxic_chm() -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    base = PROJECT_ROOT / "data" / "toxic_chm" / "extracted" / "dataset"
    # Scan test & val first so any cross-split MD5 duplicate is dropped from train (never touching test/val)
    seen_md5: Dict[str, str] = {}
    stats: Counter[str] = Counter()
    rows: List[Dict[str, str]] = []

    for split in ("test", "val", "train"):
        sp_dir = base / split
        if not sp_dir.is_dir():
            continue
        for cls_dir in sorted(p for p in sp_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            zh = TOXIC_PINYIN_TO_ZH.get(cls_dir.name, cls_dir.name)
            for img_p in sorted(p for p in cls_dir.iterdir() if p.is_file() and not p.name.startswith(".")):
                ok, reason = _check_img_ok(img_p)
                if not ok:
                    stats[f"dropped_{reason}"] += 1
                    continue
                md5 = hashlib.md5(img_p.read_bytes()).hexdigest()
                if md5 in seen_md5:
                    if seen_md5[md5] != split:
                        stats["dropped_cross_split_md5"] += 1
                    else:
                        stats["dropped_internal_md5"] += 1
                    continue
                seen_md5[md5] = split
                rel = str(img_p.relative_to(PROJECT_ROOT))
                rows.append({"path": rel, "class": zh, "split": split, "source_dataset": "toxic_chm"})

    out_csv = PROJECT_ROOT / "data" / "toxic_chm" / "splits.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_clean": len(rows),
        "classes": len({r["class"] for r in rows}),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "dropped": dict(stats),
    }
    (PROJECT_ROOT / "data" / "toxic_chm" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows, summary


def clean_roboflow_tcm99() -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    rf_root = PROJECT_ROOT / "data" / "roboflow_tcm99"
    stats: Counter[str] = Counter()

    def _scan_split(sp: str) -> List[Tuple[str, str, str]]:
        """Return list of (rel_path, zh_class, base_stem) for clean single-class images."""
        img_d = rf_root / sp / "images"
        lbl_d = rf_root / sp / "labels"
        out: List[Tuple[str, str, str]] = []
        for img_p in sorted(img_d.iterdir()):
            if not img_p.is_file() or img_p.name.startswith("."):
                continue
            lf = lbl_d / (img_p.stem + ".txt")
            if not lf.is_file():
                stats["dropped_empty_lbl"] += 1
                continue
            lines = [ln.strip() for ln in lf.read_text().splitlines() if ln.strip()]
            if not lines:
                stats["dropped_empty_lbl"] += 1
                continue
            cids = sorted({int(ln.split()[0]) for ln in lines})
            if len(cids) != 1:
                stats["dropped_multi_cls"] += 1
                continue
            zh = ROBOFLOW_IDX_TO_ZH[cids[0]]
            if zh == "大蒜":
                stats["dropped_non_decoction_garlic"] += 1
                continue
            ok, reason = _check_img_ok(img_p)
            if not ok:
                stats[f"dropped_{reason}"] += 1
                continue
            base_stem = img_p.name.split(".rf.")[0]
            out.append((str(img_p.relative_to(PROJECT_ROOT)), zh, base_stem))
        return out

    test_raw = _scan_split("test")
    train_raw = _scan_split("train")

    # Deduplicate test first, then train (dropping cross-split same (zh, base_stem) & internal .rf. copies)
    seen_keys = set()
    test_rows: List[Dict[str, str]] = []
    for rel, zh, stem in test_raw:
        key = (zh, stem)
        if key in seen_keys:
            stats["dropped_rf_aug_dup"] += 1
            continue
        seen_keys.add(key)
        test_rows.append({"path": rel, "class": zh, "split": "test", "source_dataset": "roboflow_tcm99"})

    train_unique_by_cls: Dict[str, List[str]] = defaultdict(list)
    test_keys = set(seen_keys)
    for rel, zh, stem in train_raw:
        key = (zh, stem)
        if key in test_keys:
            stats["dropped_cross_split_stem"] += 1
            continue
        if key in seen_keys:
            stats["dropped_rf_aug_dup"] += 1
            continue
        seen_keys.add(key)
        train_unique_by_cls[zh].append(rel)

    # Stratified 90/10 train/val split (deterministic)
    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []
    for zh, rels in sorted(train_unique_by_cls.items()):
        n_val = max(1, int(round(len(rels) * 0.10))) if len(rels) >= 5 else 0
        for rel in rels[:n_val]:
            val_rows.append({"path": rel, "class": zh, "split": "val", "source_dataset": "roboflow_tcm99"})
        for rel in rels[n_val:]:
            train_rows.append({"path": rel, "class": zh, "split": "train", "source_dataset": "roboflow_tcm99"})

    rows = train_rows + val_rows + test_rows
    out_csv = rf_root / "splits.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset"])
        w.writeheader()
        w.writerows(rows)

    summary = {
        "total_clean": len(rows),
        "classes": len({r["class"] for r in rows}),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "dropped": dict(stats),
    }
    (rf_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, summary


def main() -> None:
    tx_rows, tx_sum = clean_toxic_chm()
    rf_rows, rf_sum = clean_roboflow_tcm99()

    # Load existing cleaned unified_clean_v5 and drop dead/missing paths (e.g. deleted custom10)
    v5_csv = PROJECT_ROOT / "data" / "unified_clean_v5" / "splits.csv"
    with v5_csv.open(encoding="utf-8") as f:
        prev_rows = list(csv.DictReader(f))

    existing_rows: List[Dict[str, str]] = []
    dropped_missing: Counter[str] = Counter()
    for r in prev_rows:
        if r["source_dataset"] in {"toxic_chm", "roboflow_tcm99"}:
            continue
        if (PROJECT_ROOT / r["path"]).is_file():
            existing_rows.append(r)
        else:
            dropped_missing[r["source_dataset"]] += 1

    merged = existing_rows + tx_rows + rf_rows
    # Global 6-source MD5 deduplication with split priority: test > val > train
    split_priority = {"test": 0, "val": 1, "valid": 1, "train": 2}
    merged.sort(key=lambda r: (split_priority.get(r["split"], 3), r["source_dataset"], r["path"]))

    seen_p = set()
    seen_md5: Dict[str, str] = {}
    global_md5_dropped: Counter[str] = Counter()
    final_rows: List[Dict[str, str]] = []
    for r in merged:
        if r["path"] in seen_p:
            continue
        seen_p.add(r["path"])
        md5 = hashlib.md5((PROJECT_ROOT / r["path"]).read_bytes()).hexdigest()
        if md5 in seen_md5:
            if seen_md5[md5] != r["split"]:
                global_md5_dropped["cross_split_md5"] += 1
            else:
                global_md5_dropped["same_split_md5"] += 1
            continue
        seen_md5[md5] = r["split"]
        final_rows.append(r)

    with v5_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "split", "source_dataset"])
        w.writeheader()
        w.writerows(final_rows)

    train_cls_cnt = Counter(r["class"] for r in final_rows if r["split"] == "train")
    summary = {
        "total_images": len(final_rows),
        "total_classes": len({r["class"] for r in final_rows}),
        "by_split": dict(Counter(r["split"] for r in final_rows)),
        "by_source": dict(Counter(r["source_dataset"] for r in final_rows)),
        "train_by_source": dict(Counter(r["source_dataset"] for r in final_rows if r["split"] == "train")),
        "min_train_class_count": min(train_cls_cnt.values()),
        "max_train_class_count": max(train_cls_cnt.values()),
        "dropped_missing_from_prev": dict(dropped_missing),
        "global_md5_dedup_dropped": dict(global_md5_dropped),
        "toxic_chm_cleaning": tx_sum,
        "roboflow_tcm99_cleaning": rf_sum,
    }
    (PROJECT_ROOT / "data" / "unified_clean_v5" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
