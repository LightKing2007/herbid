# 数据卡：CHM-315（315 类中药饮片/药材，640×640）

## 来源与许可

| 项 | 值 |
|---|---|
| 标题 | CHM-315: A large-scale and Class-Blanced Chinese Herbal Medicine Image Dataset for Deep Learing-Based Recognition（原题拼写如此） |
| 作者 | Fuxian Zou |
| DOI | [10.6084/m9.figshare.32745123](https://doi.org/10.6084/m9.figshare.32745123) |
| 发布 | 2026-06-22 |
| 许可 | CC BY 4.0 **+ 附加限制：仅限高校/公立科研机构/非营利团队纯学术研究；禁止任何商业用途（含训练商用 AI 模型）；未经书面许可禁止二次分发** |
| 联系 | fjtcmzfx@163.com |
| 本地体积 | 压缩包 12.66 GB + 解压后约 12 GB |

> ⚠️ **不能用于商业产品**。需要商用必须单独取得作者书面授权。

## 本地文件

```
data/chm315/
├── train_1..7.zip / val_1..3.zip   # 原始分片（10 个）
├── SHA256SUMS                      # 10 个分片的 SHA256
├── README_LICENSE.txt              # 官方许可原文
├── 数据集/                          # 解压结果：315 个类目目录
├── splits.csv                      # 按“同一张原图”分组的无泄漏划分
└── structure_stats.json            # 结构统计
```

## 实测统计

| 指标 | 数值 |
|---|---|
| 类别 / 图片 | 315 类 / 126,000 张 |
| 官方划分 | train 100,800（320/类）+ val 25,200（80/类） |
| 原图 / 增强图 | 28,174 张原图 + 97,826 张增强图（**77.6% 是增强副本**） |
| 唯一原图（按文件名去 `_aug_N` 归并） | **48,398 张**，中位数 153 张/类（77–223） |
| 分辨率 | 640×640（全部抽样一致） |
| 格式 | jpg 125,569 / png 423 / jpeg 8 |
| 文件名 | 手机 `IMG_2025...`、专业拍摄 `xxxx-_专业_`、增强 `_aug_0..4` |

## 关键质量问题：官方 train/val 严重泄漏

- val 的 20,108 张**基准照片**中，有 **16,724 张（83.2%）** 在 train 里已有同一张照片的副本（原图或增强图）。
- **315 个类全部受影响**，单类泄漏率 59%–100%，其中 3 个类 100%。
- 原因：同一张原图被增强成多份，分别放进 train 和 val；文件名去掉 `_aug_N` 后即可识别同源。
- 结论：**官方 val 上的准确率不能当作泛化能力**，它主要测的是“同一张照片的另一种增强”。

## 无泄漏划分（splits.csv）

列：`path,class,group,split,official`

- `group = 类目|去掉_aug的原文件名`；同组只进一个 split。
- 按类分层：train 100,595 / val 12,467 / test 12,938；每类 train ≥302 张。
- 生成逻辑：先按 `(class, base_photo)` 聚合，再在类内 80/10/10 分组。

```python
import pandas as pd
df = pd.read_csv("data/chm315/splits.csv")
train = df[df.split == "train"]
```

## 适用与不适用

- ✅ 细粒度分类的预训练/骨干选型（315 类、640×640、真实拍摄）。
- ✅ 增强鲁棒性研究（同一原图的多增强副本天然成组）。
- ✅ 用 `splits.csv` 做无泄漏 baseline。
- ❌ 商用、二次分发、对外演示。
- ❌ 用官方 val 报准确率。

## 复现

```bash
CHUNKS=8 bash scripts/fetch_chm315.sh data/chm315
for z in data/chm315/train_*.zip data/chm315/val_*.zip; do
  python3 scripts/extract_zip_gbk.py "$z" data/chm315/dataset
done
```
