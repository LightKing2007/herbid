# 本地数据集索引

> **使用说明（2026-12-02）：** 本文件为历史数据盘点，数据、许可和目录需在实际使用前重新核验。文中“无泄漏”等措辞仅反映所述数据集和检测方法下的划分目标或既有结果，不能证明跨来源或所有近重复均已排除；授权结论须查验原始许可和实际用途。现行项目治理要求见[数据治理规范](../docs/02_数据治理与评测规范.md)。

> 下载日期：2026-11-29。总占用约 31 GB（压缩包 + 解压图都保留，便于校验）。
> 每个数据集的详细统计、许可、坑，见各目录下的 `README.md`。

## 一览

| 数据集 | 目录 | 类别 / 图片 | 对象 | 许可 / 商用 | 本地点位 |
|---|---|---|---|---|---|
| Zenodo 饮片集 | [zenodo_decoction](zenodo_decoction) | 56 / 43,923 | 饮片（电商图） | CC BY 4.0（上传者声明，版权存疑） | 1.7 GB |
| CHM-315 | [chm315](chm315) | 315 / 126,000（唯一原图 48,398） | 药材/饮片 | CC BY 4.0 **+ 仅学术、禁商用** | 24 GB |
| CHM-100 | [chm100](chm100) | 100 / 6,556 | 药材 | 仅声明学术用途 | 3.0 GB |
| NB-TCM-CHM | [nbtcm](nbtcm) | 20 / 3,784（含 400 张药房实拍） | 果实类饮片 | CC BY 4.0 | 2.4 GB |
| 抽样图 | [samples](samples) | 6 张 + 5 组重复对 | 饮片 | 同 Zenodo | <1 MB |

## 无泄漏划分（重要）

| 数据集 | 文件 | 说明 |
|---|---|---|
| Zenodo 56 类 | [zenodo_decoction/splits.csv](zenodo_decoction/splits.csv) | 按近重复连通分量分组；train 35,182 / val 4,386 / test 4,355 |
| CHM-315 | [chm315/splits.csv](chm315/splits.csv) | 按“同一张原图”分组；train 100,595 / val 12,467 / test 12,938 |
| CHM-100 | [chm100/splits.csv](chm100/splits.csv) | 沿用官方 train/valid/test，附中文名/拉丁名/部位映射 |

> 这两个公开集的官方划分都不可直接信：
> - Zenodo 随机划分下 42%–50% 测试图在训练集有近重复副本；
> - CHM-315 官方 val 有 83.2% 的基准照片在 train 出现过。
> 用 `splits.csv` 里的 `group` 字段做 GroupKFold，才能得到可信的指标。

## 许可红线

1. **CHM-315 禁止商用**，也禁止二次分发；只能学术研究，商用需邮件 fjtcmzfx@163.com 单独授权。
2. Zenodo 56 类的图源是电商商品图，CC BY 4.0 由上传者单方声明，授权链不完整；商用前必须换自采图。
3. CHM-100 只声明“学术用途”，无正式 LICENSE。
4. NB-TCM 是唯一许可干净的（CC BY 4.0），但只有 20 类。

## 常用命令

```bash
# 审计任意“按类分目录”的数据集（类别数/分辨率/重复/损坏）
python3 scripts/audit_dataset.py data/zenodo_decoction/数据集 --json audit.json

# 重复/近重复 + 随机划分泄漏率
python3 scripts/dup_analysis.py data/zenodo_decoction/数据集 --out dup.json

# 生成按近重复分组的无泄漏划分
python3 scripts/make_group_split.py data/zenodo_decoction/数据集 --out splits.csv

# 解压 GBK 文件名的 ZIP
python3 scripts/extract_zip_gbk.py dataset.zip out_dir
```
