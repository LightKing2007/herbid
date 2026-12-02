# 数据卡：CHM-100（100 类药材 / 6,556 张 / 7 个药用部位）

## 来源与许可

| 项 | 值 |
|---|---|
| 论文 | MPM-Net: Multi-task interactive network with progressive multi-granularity learning for herbal medicine recognition |
| 期刊 | Pattern Recognition 2026, 169:111868 |
| DOI | [10.1016/j.patcog.2025.111868](https://doi.org/10.1016/j.patcog.2025.111868) |
| 作者 | Kaiwen Yang, Guanqun Ding, Leyuan Sun, Jingzhong Chen, Guangying Du, Quan Zheng, Tao Zhang |
| 许可 | 仓库无 LICENSE；Data Statement 仅称 “publicly available for academic research purposes” |
| 本地体积 | 压缩包 1.5 GB + 解压后 1.5 GB |

## 本地文件

```
data/chm100/
├── CHM-100.zip
├── CHM-100_Data_Description.xlsx   # 官方类目表：中文名/拉丁名/药用部位
├── CHM-100_Data_Statement.md
├── SHA256SUMS
├── dataset/dataset_split_train_test-100/
│   ├── train/  valid/  test/       # 每类一个数字目录
├── class_map.csv                   # 目录号 → 中文名/拉丁名/部位
└── splits.csv                      # path,dir,name_zh,latin,part,split
```

## 实测统计

| 指标 | 数值 |
|---|---|
| 类别 / 图片 | 100 类 / 6,556 张 |
| 官方划分 | train 5,207 / valid 649 / test 700 |
| 每类张数 | 30–121，中位 66 |
| 药用部位 | 7 类（Whole Herbs / Stems & Woods / Leaves / Roots & Rhizomes / Fruits & Seeds 等） |
| 分辨率 | 不统一：800×800（1,678）、300×300（353）、1920×1920（261）、750×750（227）、960×960（151）… |
| 重复 | MD5 完全重复 1 张；dHash≤8 近重复 39 对，其中跨 split 11 对（约 0.2%，影响很小） |
| 类别目录名 | 数字（1, 10, 100…），需用 `class_map.csv` 映射到药名 |

## 说明

- 这是“药材”集，不保证是切制饮片；Data Statement 明确写了地理/季节/视觉相似性偏差。
- 优点是**有药用部位标签**，可用于“部位一致性校验”辅助任务。
- 分辨率参差，训练前需统一 resize；建议保留长宽比做 letterbox。

## 复现

```bash
PYTHONPATH=.pylibs python3 -m gdown --folder \
  "https://drive.google.com/drive/folders/1ZX6j7I7ZhRpT-YowEHUfJyD3dCHp9CK4" -O data/chm100
python3 scripts/extract_zip_gbk.py data/chm100/CHM-100.zip data/chm100/dataset
```
