#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解压 ZIP，修复未置 UTF-8 标志位的中文（GBK）文件名。

背景：Zenodo「TCM decoction pieces dataset」的 ZIP 里文件名是 GBK 且未设
UTF-8 flag，Python zipfile 会按 cp437 解码成乱码，macOS 的 unzip 也可能报错。
"""
import os
import sys
import zipfile


def fix_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if info.flag_bits & 0x800:          # 已声明 UTF-8
        return name
    try:
        return name.encode("cp437").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return name


def main() -> int:
    if len(sys.argv) < 3:
        print("用法: extract_zip_gbk.py <archive.zip> <目标目录>", file=sys.stderr)
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)

    with zipfile.ZipFile(src) as zf:
        members = zf.infolist()
        total = len(members)
        for i, info in enumerate(members, 1):
            name = fix_name(info)
            # 防目录穿越
            safe = os.path.normpath(name).lstrip("/\\")
            if safe.startswith(".."):
                print(f"跳过可疑路径: {name}", file=sys.stderr)
                continue
            target = os.path.join(dst, safe)
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target) or dst, exist_ok=True)
            with zf.open(info) as fsrc, open(target, "wb") as fdst:
                while True:
                    chunk = fsrc.read(1 << 20)
                    if not chunk:
                        break
                    fdst.write(chunk)
            if i % 5000 == 0:
                print(f"  {i}/{total}")

    print(f"解压完成：{total} 个条目 → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
