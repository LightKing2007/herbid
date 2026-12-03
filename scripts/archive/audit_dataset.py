#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""审计一个「按类别分目录」的图像数据集。

输出：
  - 每类图片数、总图片数、类别数
  - 分辨率分布（有 Pillow 时）
  - 完全重复（MD5）与近重复（dHash，可选）
  - 损坏文件
  - 类别不平衡 top/bottom

用法：
  python3 scripts/audit_dataset.py data/zenodo_decoction/数据集
  python3 scripts/audit_dataset.py <dir> --json audit.json --dhash
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def md5(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash(path: str, size: int = 8):
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("L").resize((size + 1, size))
            px = list(im.getdata())
        bits = []
        for row in range(size):
            for col in range(size):
                left = px[row * (size + 1) + col]
                right = px[row * (size + 1) + col + 1]
                bits.append("1" if left > right else "0")
        return int("".join(bits), 2)
    except Exception:
        return None


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json", default="")
    ap.add_argument("--dhash", action="store_true", help="计算近重复（较慢）")
    ap.add_argument("--min-images", type=int, default=0, help="低于该数量的类标红")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print(f"目录不存在：{args.root}", file=sys.stderr)
        return 2

    class_counts = Counter()
    dims = Counter()
    sizes = []
    hashes = defaultdict(list)
    corrupt = []
    total = 0

    for dirpath, _, files in os.walk(args.root):
        imgs = [f for f in files if os.path.splitext(f)[1].lower() in IMG_EXT]
        if not imgs:
            continue
        cls = os.path.relpath(dirpath, args.root)
        class_counts[cls] += len(imgs)
        for fn in imgs:
            p = os.path.join(dirpath, fn)
            total += 1
            try:
                sizes.append(os.path.getsize(p))
                hashes[md5(p)].append(p)
                if HAS_PIL:
                    with Image.open(p) as im:
                        dims[im.size] += 1
                    im2 = Image.open(p)
                    im2.verify()
            except Exception as e:
                corrupt.append((p, str(e)))

    n_cls = len(class_counts)
    counts = sorted(class_counts.values())
    dup_groups = {h: v for h, v in hashes.items() if len(v) > 1}
    dup_imgs = sum(len(v) - 1 for v in dup_groups.values())

    print("=" * 62)
    print(f"根目录        : {args.root}")
    print(f"类别数        : {n_cls}")
    print(f"图片总数      : {total}")
    print(f"完全重复      : {dup_imgs} 张（{len(dup_groups)} 组）")
    print(f"损坏/不可读   : {len(corrupt)}")
    if counts:
        print(f"每类张数      : min={counts[0]} / median={counts[len(counts)//2]} / max={counts[-1]}")
    if HAS_PIL and dims:
        print("分辨率 Top5   :")
        for (w, h), c in dims.most_common(5):
            print(f"  {w}x{h}  {c} 张")
    else:
        print("分辨率        : 未安装 Pillow，跳过（pip install pillow）")

    print("\n类别明细（前 15 / 后 5）：")
    items = sorted(class_counts.items(), key=lambda x: -x[1])
    for cls, c in items[:15]:
        print(f"  {c:6d}  {cls}")
    if len(items) > 20:
        print("  ...")
        for cls, c in items[-5:]:
            print(f"  {c:6d}  {cls}")

    if dup_groups:
        print("\n重复示例：")
        for h, v in list(dup_groups.items())[:3]:
            print(f"  {h[:10]}  x{len(v)}  {v[0]}")
            for x in v[1:3]:
                print(f"            {x}")

    if args.dhash and HAS_PIL:
        print("\n近重复（dHash 汉明距离 ≤ 6，抽样前 5000 张）：")
        paths = [p for v in hashes.values() for p in v][:5000]
        hs = []
        for p in paths:
            d = dhash(p)
            if d is not None:
                hs.append((p, d))
        near = 0
        for i in range(len(hs)):
            for j in range(i + 1, min(i + 200, len(hs))):
                if hamming(hs[i][1], hs[j][1]) <= 6:
                    near += 1
        print(f"  近重复对（局部窗口）：{near}")

    if args.min_images:
        low = [(c, n) for c, n in class_counts.items() if n < args.min_images]
        if low:
            print(f"\n低于 {args.min_images} 张的类：{len(low)} 个")

    if args.json:
        payload = {
            "root": args.root,
            "num_classes": n_cls,
            "num_images": total,
            "duplicates": dup_imgs,
            "corrupt": len(corrupt),
            "class_counts": class_counts,
            "dims": {f"{w}x{h}": c for (w, h), c in dims.items()},
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nJSON 已写入：{args.json}")

    return 1 if corrupt else 0


if __name__ == "__main__":
    raise SystemExit(main())
