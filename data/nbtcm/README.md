# 数据卡：NB-TCM-CHM（20 类果实类中药，含 400 张药房手机实拍）

## 来源与许可

| 项 | 值 |
|---|---|
| 名称 | Ningbo Traditional Chinese Medicine Chinese Herb Medicine (NB-TCM-CHM) Dataset |
| DOI | [10.17632/2kjmzjyrmd.3](https://data.mendeley.com/datasets/2kjmzjyrmd/3) |
| 作者 | Dingcheng Tian, Cui Zhou, Yu Wang, Ruyi Zhang, Yudong Yao（宁波大学） |
| 许可 | **CC BY 4.0** |
| 本地体积 | 压缩包 1.2 GB + 解压后约 1.2 GB |

## 本地文件

```
data/nbtcm/
├── nbtcm.zip
├── SHA256SUMS
├── audit.json
└── dataset/Ningbo Traditional Chinese Medicine Chinese Herb Medicine (NB - TCM - CHM) Dataset/
    └── NB-TCM-CHM/
        ├── Dataset 1/   # 3,384 张网络图，约 500×500
        └── Dataset 2/   # 400 张药房手机实拍，4096×3072
            └── <20 个拉丁类名>/
```

## 实测统计

| 指标 | 数值 |
|---|---|
| 类别 | 20 类果实/种子类中药（枸杞、山楂、连翘、五味子、栀子…） |
| 图片 | 3,784 张 = Dataset 1（3,384）+ Dataset 2（400） |
| Dataset 1 | 网络检索图，尺寸约 500×500，白底商品图风格 |
| Dataset 2 | **中药房手机实拍**，4096×3072，自然光、白纸/台面、有阴影与杂物 |
| 重复 | MD5 完全重复 24 张（Dataset 1 内） |
| 每类 | Dataset 1：149–280 张；Dataset 2：固定 20 张/类 |

## 价值

- Dataset 2 是本次调研里**唯一公开可下载的“药房真实手机拍摄”饮片子集**（虽然只有 20 类 × 20 张）。
- 天然构成“网络图 → 药房实拍”的域适应/域泛化测试对：在 Dataset 1 训练，在 Dataset 2 测试，能看到真实掉点。
- 对象是果实种子类，多数不经切制，属于“饮片商品形态”，但不能代表根茎切片类。

## 建议用法

```python
# 域适应实验
train = Dataset 1（3,384，网络图）
test  = Dataset 2（400，药房实拍）
```

⚠️ 不要把 Dataset 2 混进训练后再报 Dataset 2 的测试结果。

## 复现

```bash
python3 scripts/parallel_download.py \
  "https://data.mendeley.com/public-api/zip/2kjmzjyrmd/download/3" \
  data/nbtcm/nbtcm.zip --size 1285735575 --chunks 4 --proxy http://127.0.0.1:7897
python3 scripts/extract_zip_gbk.py data/nbtcm/nbtcm.zip data/nbtcm/dataset
```
