#!/usr/bin/env bash
set -euo pipefail

# HerbID 一键批量实验脚本（请在 Mac 本机终端运行，自动启用 Apple M4 MPS GPU 与本机 Ollama）
cd /Users/lightking/Development/中药饮片

echo "=== Step 1: 构建 CHM-100（100 类真实场景）DINOv2 单图特征与检索模型包 ==="
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m herbid.vision.single_image \
  --dataset chm100 --track A --alpha-retrieval 0.55 --batch-size 32

echo "=== Step 2: 在 NB-TCM 全部 400 张药房实拍图 + 100 张验证图上跑满 A3/A4/A5_GBDT/A5_MLP（复用已有 230 张缓存） ==="
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m herbid.decision.eval_pipeline \
  --bundle models/nbtcm_dinov2_single_image.pkl \
  --dataset nbtcm \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen3.8:27b \
  --max-val 100 \
  --max-test 400 \
  --timeout-ms 45000

echo "=== 全部批量实验完成！结果已归档至 experiments/ 与 models/ ==="
