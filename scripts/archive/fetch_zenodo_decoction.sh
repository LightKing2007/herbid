#!/usr/bin/env bash
# 下载 Zenodo 中药饮片集（56 类 / 43,923 张 / 888 MB）
# 支持断点续传；下载后自动解压（处理中文 GBK 文件名）
set -euo pipefail

DIR="${1:-data/zenodo_decoction}"
URL="https://zenodo.org/api/records/23587575/files/%E6%95%B0%E6%8D%AE%E9%9B%86.zip/content"
ZIP="$DIR/dataset.zip"

mkdir -p "$DIR"
echo "==> 下载到 $ZIP（断点续传）"
curl -L --fail --retry 5 --retry-delay 3 -C - -o "$ZIP" "$URL"

echo "==> 校验大小（应为 888286436 字节）"
SIZE=$(wc -c < "$ZIP" | tr -d ' ')
echo "实际：$SIZE"
if [ "$SIZE" != "888286436" ]; then
  echo "大小不符，可能未下完或被改写；请重跑本脚本续传。" >&2
  exit 1
fi

echo "==> 解压（GBK 文件名修复）"
python3 "$(dirname "$0")/extract_zip_gbk.py" "$ZIP" "$DIR"

echo "==> 审计"
python3 "$(dirname "$0")/audit_dataset.py" "$DIR/数据集" --json "$DIR/audit.json" || true
echo "完成：$DIR"
