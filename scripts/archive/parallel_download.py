#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分块并发下载（支持断点续传），用于 Zenodo 大文件。

用法:
  python3 scripts/parallel_download.py <url> <输出文件> [--size N] [--chunks 8] [--proxy URL]

设计:
  - 每个分块独立文件 part.00 ...，块内用 HTTP Range 续传；
  - 全部完成后按序拼接、校验总大小、清理分块；
  - 任一连接失败只重试该块，不重下整包。
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time

stop = threading.Event()


def head_size(url: str, proxy: str) -> int:
    cmd = ["curl", "-sSIL", "-m", "30"]
    if proxy:
        cmd += ["-x", proxy]
    cmd.append(url)
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    size = 0
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            size = int(line.split(":", 1)[1].strip())
    return size


def worker(idx, url, total, nch, proxy, outdir, errors):
    start = total * idx // nch
    end = total * (idx + 1) // nch - 1
    want = end - start + 1
    part = os.path.join(outdir, f"part.{idx:02d}")
    tmp = part + ".tmp"
    written = os.path.getsize(part) if os.path.exists(part) else 0

    attempt = 0
    while written < want and not stop.is_set():
        attempt += 1
        rng = f"{start + written}-{end}"
        cmd = ["curl", "-sS", "--fail", "-L", "-m", "600", "--retry", "0",
               "-r", rng, "-o", tmp]
        if proxy:
            cmd += ["-x", proxy]
        cmd.append(url)
        try:
            subprocess.run(cmd, check=True)
            add = os.path.getsize(tmp)
            with open(part, "ab") as dst, open(tmp, "rb") as src:
                shutil.copyfileobj(src, dst)
            written += add
        except subprocess.CalledProcessError as e:
            errors[idx] = f"chunk {idx} attempt {attempt}: curl {e.returncode}"
            time.sleep(min(30, 2 ** min(attempt, 5)))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    if written < want:
        errors[idx] = f"chunk {idx} incomplete {written}/{want}"


def human(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--proxy", default=os.environ.get("DSH_DOWNLOAD_PROXY", ""))
    args = ap.parse_args()

    total = args.size or head_size(args.url, args.proxy)
    if total <= 0:
        print("无法获取文件大小，请用 --size 指定", file=sys.stderr)
        return 2

    outdir = args.out + ".parts"
    os.makedirs(outdir, exist_ok=True)
    print(f"URL   : {args.url}")
    print(f"大小  : {total} ({human(total)})")
    print(f"分块  : {args.chunks}  代理: {args.proxy or '直连'}")
    print(f"分块目录: {outdir}")

    errors = {}
    threads = [threading.Thread(target=worker, daemon=True,
                                args=(i, args.url, total, args.chunks, args.proxy, outdir, errors))
               for i in range(args.chunks)]
    t0 = time.time()
    for t in threads:
        t.start()

    last = -1
    while any(t.is_alive() for t in threads):
        done = sum(os.path.getsize(os.path.join(outdir, f"part.{i:02d}"))
                   for i in range(args.chunks)
                   if os.path.exists(os.path.join(outdir, f"part.{i:02d}")))
        pct = done * 100 // total
        speed = done / max(0.1, time.time() - t0)
        if pct != last:
            print(f"  {pct:3d}%  {human(done)} / {human(total)}  {human(speed)}/s")
            last = pct
        time.sleep(2)

    for t in threads:
        t.join()

    if errors:
        print("存在失败的块：", file=sys.stderr)
        for k, v in sorted(errors.items()):
            print(f"  {v}", file=sys.stderr)
        print("重跑本命令会从已有分块续传。", file=sys.stderr)
        return 1

    print("拼接中 ...")
    h = hashlib.sha256()
    with open(args.out, "wb") as dst:
        for i in range(args.chunks):
            p = os.path.join(outdir, f"part.{i:02d}")
            with open(p, "rb") as src:
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    dst.write(b)
                    h.update(b)

    got = os.path.getsize(args.out)
    print(f"完成: {args.out}  {got} 字节")
    print(f"SHA256: {h.hexdigest()}")
    if got != total:
        print(f"大小不符（期望 {total}），保留分块目录以便续传。", file=sys.stderr)
        return 1

    shutil.rmtree(outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
