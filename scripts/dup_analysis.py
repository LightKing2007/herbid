#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重复/近重复审计：完全重复、dHash 近重复、跨类冲突、随机划分泄漏率。

用法: python3 scripts/dup_analysis.py <按类分目录的数据集> --out <统计.json>
"""
import argparse
import hashlib
import itertools
import json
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


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="dup_stats.json")
    ap.add_argument("--threshold", type=int, default=16,
                    help="256 位 dHash 的汉明距离阈值")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()

    fs = list_files(args.root)
    print(f"图片 {len(fs)} 张，类别 {len({c for c, _ in fs})} 个", flush=True)

    # 1) 完全重复
    m = defaultdict(list)
    for cls, p in fs:
        m[md5(p)].append((cls, p))
    exact = [v for v in m.values() if len(v) > 1]
    exact_cross = [v for v in exact if len({c for c, _ in v}) > 1]
    print(f"完全重复：{sum(len(v) - 1 for v in exact)} 张 / {len(exact)} 组；"
          f"跨类 {len(exact_cross)} 组", flush=True)

    # 2) dHash
    with Pool(args.workers) as pool:
        recs = [r for r in pool.imap_unordered(dhash256, fs, chunksize=200) if r]
    print(f"dHash 完成 {len(recs)}", flush=True)

    # 3) 16 条带候选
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

    near, cross = [], []
    for i, j in pairs:
        d = bin(recs[i][2] ^ recs[j][2]).count("1")
        if d <= args.threshold:
            near.append((i, j, d))
            if recs[i][0] != recs[j][0]:
                cross.append((i, j, d))

    hist = Counter(d for _, _, d in near)
    print(f"近重复对(≤{args.threshold})：{len(near)}；跨类：{len(cross)}")
    print("  距离分布:", dict(sorted(hist.items())[:12]))

    cp = Counter(tuple(sorted((recs[i][0], recs[j][0]))) for i, j, d in cross if d <= 8)
    print("  跨类冲突 Top10：")
    for (a, b), c in cp.most_common(10):
        print(f"    {c:5d}  {a} <-> {b}")

    # 4) 连通分量（近重复视为同一张图）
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

    for i, j, _ in near:
        union(i, j)
    comps = defaultdict(list)
    for i in range(len(recs)):
        comps[find(i)].append(i)
    sizes = sorted((len(v) for v in comps.values()), reverse=True)
    print(f"连通分量：{len(comps)}（≈ 独立图 {len(comps)}，"
          f"为原始的 {len(comps) / len(recs) * 100:.1f}%）")
    print(f"  最大分量：{sizes[:5]}")

    # 5) 随机 80/20 划分的泄漏率
    adj = defaultdict(list)
    for i, j, _ in near:
        adj[i].append(j)
        adj[j].append(i)

    random.seed(0)
    leak = []
    for _ in range(args.trials):
        idx = list(range(len(recs)))
        random.shuffle(idx)
        cut = int(len(idx) * 0.8)
        train = set(idx[:cut])
        test = idx[cut:]
        hit = sum(1 for t in test if any(n in train for n in adj[t]))
        leak.append(hit / len(test))
    print(f"随机 80/20 划分：测试集中 {sum(leak)/len(leak)*100:.1f}% 的图"
          f"在训练集有近重复副本（min {min(leak)*100:.1f}% / max {max(leak)*100:.1f}%）")

    payload = {
        "root": args.root,
        "num_images": len(recs),
        "num_classes": len({c for c, _, _ in recs}),
        "exact_dup_images": sum(len(v) - 1 for v in exact),
        "exact_groups": len(exact),
        "exact_cross_class_groups": len(exact_cross),
        "near_pairs": len(near),
        "near_cross_class_pairs": len(cross),
        "distance_hist": dict(sorted(hist.items())),
        "components": len(comps),
        "unique_estimate": len(comps),
        "unique_ratio": len(comps) / len(recs),
        "random_split_leak_rate": sum(leak) / len(leak),
        "top_cross_class": [[a, b, c] for (a, b), c in cp.most_common(20)],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("写入", args.out)


if __name__ == "__main__":
    main()
