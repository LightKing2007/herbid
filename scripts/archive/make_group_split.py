#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为按类分目录的图像集生成「按近重复分组」的无泄漏划分。

同一张图的不同副本（含跨类重复）会被分到同一个 split，避免训练/测试泄漏。

用法:
  python3 scripts/make_group_split.py <root> --out splits.csv --threshold 8
输出 CSV: path,class,group,split
"""
import argparse
import csv
import itertools
import os
import random
from collections import Counter, defaultdict
from multiprocessing import Pool

from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_files(root):
    out = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            for f in os.listdir(p):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    out.append((d, os.path.join(p, f)))
    return out


def dhash256(item):
    cls, path = item
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((17, 16))
            px = list(im.getdata())
        v = 0
        for r in range(16):
            for c in range(16):
                v = (v << 1) | (1 if px[r * 17 + c] > px[r * 17 + c + 1] else 0)
        return [cls, path, v]
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="splits.csv")
    ap.add_argument("--threshold", type=int, default=8)
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    fs = list_files(args.root)
    with Pool(args.workers) as pool:
        recs = [r for r in pool.imap_unordered(dhash256, fs, chunksize=200) if r]
    print(f"{len(recs)} 张 / {len({c for c, _, _ in recs})} 类")

    bands = [defaultdict(list) for _ in range(16)]
    for i, (_, _, v) in enumerate(recs):
        for b in range(16):
            bands[b][(v >> (16 * b)) & 0xFFFF].append(i)

    pairs = set()
    for b in range(16):
        for _, idxs in bands[b].items():
            if 2 <= len(idxs) <= 300:
                for i, j in itertools.combinations(idxs, 2):
                    pairs.add((i, j) if i < j else (j, i))

    parent = list(range(len(recs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n_near = 0
    for i, j in pairs:
        if bin(recs[i][2] ^ recs[j][2]).count("1") <= args.threshold:
            union(i, j)
            n_near += 1
    print(f"近重复对(≤{args.threshold})：{n_near}")

    groups = defaultdict(list)
    for i in range(len(recs)):
        groups[find(i)].append(i)
    gids = list(groups.keys())
    random.Random(args.seed).shuffle(gids)

    r = [float(x) for x in args.ratios.split(",")]
    assert len(r) == 3 and abs(sum(r) - 1) < 1e-6
    n = len(gids)
    cuts = [int(n * r[0]), int(n * (r[0] + r[1]))]
    split_of = {}
    for k, gid in enumerate(gids):
        s = "train" if k < cuts[0] else ("val" if k < cuts[1] else "test")
        for i in groups[gid]:
            split_of[i] = s

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "group", "split"])
        for i, (cls, path, _) in enumerate(recs):
            w.writerow([os.path.relpath(path, args.root), cls, find(i), split_of[i]])

    cnt = Counter(split_of.values())
    print("划分：", dict(cnt))
    # 每类在 train 的最少张数
    per = defaultdict(Counter)
    for i, (cls, _, _) in enumerate(recs):
        per[cls][split_of[i]] += 1
    mins = sorted((c.get("train", 0), cls) for cls, c in per.items())[:5]
    print("train 最少的类：", mins)
    print("写入", args.out)


if __name__ == "__main__":
    main()
