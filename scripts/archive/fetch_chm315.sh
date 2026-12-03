#!/usr/bin/env bash
# 下载 CHM-315（315 类 / 126,000 张 / 10 个 zip / 约 11.8 GB）
# 逐包 8 路分块并发；已下完的包会跳过。仅下载，解压另做。
set -uo pipefail

DIR="${1:-data/chm315}"
PROXY="${DSH_DOWNLOAD_PROXY:-http://127.0.0.1:7897}"
CHUNKS="${CHUNKS:-8}"
HERE="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$DIR"

# id|文件名|字节数
FILES=(
  "65716815|README_LICENSE.txt|2039"
  "65716830|train_1.zip|1592096159"
  "65716839|train_2.zip|1599224451"
  "65716833|train_3.zip|1588326733"
  "65716842|train_4.zip|1619090727"
  "65716836|train_5.zip|1577602511"
  "65716845|train_6.zip|1631303908"
  "65716818|train_7.zip|494765070"
  "65719539|val_1.zip|798732548"
  "65719542|val_2.zip|804404015"
  "65716827|val_3.zip|925741416"
)

for spec in "${FILES[@]}"; do
  IFS='|' read -r id name size <<< "$spec"
  out="$DIR/$name"
  if [ -f "$out" ]; then
    got=$(wc -c < "$out" | tr -d ' ')
    if [ "$got" = "$size" ]; then
      printf '==> skip %s (complete, %s bytes)\n' "$name" "$size"
      continue
    fi
    printf '==> resume %s (%s / %s)\n' "$name" "$got" "$size"
  fi
  printf '==> download %s (%s bytes)\n' "$name" "$size"
  python3 "$HERE/parallel_download.py" \
    "https://ndownloader.figshare.com/files/$id" \
    "$out" --size "$size" --chunks "$CHUNKS" --proxy "$PROXY" || {
      printf 'download failed: %s\n' "$name" >&2
    }
done

printf '==> all shards done\n'
