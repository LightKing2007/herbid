# 数据卡：TCM decoction pieces dataset（Zenodo 56 类）

## 来源

| 项 | 值 |
|---|---|
| 标题 | TCM decoction pieces dataset |
| 作者/上传者 | Zhipeng |
| DOI | [10.5281/zenodo.23587575](https://zenodo.org/records/23587575) |
| 发布 | 2026-10-23 |
| 许可 | CC BY 4.0（上传者单方声明，无采集说明/无论文） |
| 原始文件 | `数据集.zip`，888,286,436 字节 |
| SHA256 | `b60182cd1977d17371fdf42a48058c33b0b6c2dbba2d2148dcc4607647fa969a` |
| 下载日期 | 2026-11-29 |

## 结构

```
data/zenodo_decoction/
├── dataset.zip          # 原始压缩包（保留用于校验）
├── 数据集/               # 56 个类目目录
│   ├── 白芍/baishao_0001.jpg
│   ├── 三七/sanqi_0001.jpg
│   └── ...
├── splits.csv           # 按近重复分组的无泄漏划分（43,923 行）
├── audit.json           # 基础审计（类别数/分辨率/完全重复/损坏）
└── dup_stats.json       # 重复与泄漏分析（阈值 16）
```

## 实测统计

- **56 类 / 43,923 张**，每类 755–808 张，无损坏文件。
- 43,138 张为 **299×299**；其余约 785 张为 100×100、150×150、220×220、800×800 等异尺寸。
- **MD5 完全重复 719 张（602 组，全部类内，无跨类）**。
- 256 位 dHash 近重复（≤16）：**23,359 对**；连通分量 28,843，即**独立图仅约 65.7%**。
- **跨类近重复 27 对**，集中在 3 组：白芍↔赤芍（9）、天冬↔麦冬（8）、罗汉果↔野菊花（6）。抽检确认前两组为**同一张图**，属标签噪声。
- **随机 80/20 划分下，42%–50% 的测试图在训练集有近重复副本**（阈值 6–16）。任何随机划分的准确率都不可信。

## splits.csv

列：`path,class,group,split`

- `group` 是近重复连通分量 ID；同一 group 只会出现在一个 split。
- 划分：train 35,182 / val 4,386 / test 4,355。
- 每类 train ≥ 586 张。
- 生成命令：`python3 scripts/make_group_split.py data/zenodo_decoction/数据集 --out data/zenodo_decoction/splits.csv --threshold 8`

## 已知问题

1. **图源是电商商品图**：抽样可见「小丽百草行」店铺水印、手持拍摄、塑料袋背景；不是药房工位、不是标准化采集。
2. **分辨率仅 299×299**，无法支撑需要断面/纹理细节的细粒度判别。
3. **跨类重复**：白芍/赤芍、罗汉果/野菊花存在同图异标，直接训练会学到错误标签。
4. **非均衡采集**：每类约 800 张且高度同质，与真实药房的长尾分布相反。
5. **许可链不完整**：CC BY 4.0 由上传者声明，原始图权利人未知；商用有版权风险。

## 建议用途

- ✅ 骨干自监督/预训练、类别原型初始化、pipeline 联调、近重复检测与划分方法验证。
- ✅ 用 `splits.csv` 做**无泄漏**的 baseline（但结论只对本数据集成立）。
- ❌ 产品验收、跨批次泛化、商用宣传、精细断面判别。

## 复现命令

```bash
bash scripts/fetch_zenodo_decoction.sh data/zenodo_decoction
python3 scripts/audit_dataset.py data/zenodo_decoction/数据集 --json data/zenodo_decoction/audit.json
python3 scripts/dup_analysis.py data/zenodo_decoction/数据集 --out data/zenodo_decoction/dup_stats.json
python3 scripts/make_group_split.py data/zenodo_decoction/数据集 --out data/zenodo_decoction/splits.csv
```
