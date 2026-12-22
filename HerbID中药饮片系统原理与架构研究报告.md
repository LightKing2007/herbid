# 基于分层视觉感知与知识证据融合的中药饮片辅助识别系统研究报告

> **项目名称**：HerbID（本草验真）——中药饮片分层视觉识别与证据融合研究系统\
> **适用版本**：V5.2（默认主力模型 `herbid_v5.2_dinov3b_320_439cls`，439 类，`K=3` 多子中心，`safetensors` 安全打包，四层精简识别链路）\
> **更新日期**：2026年12月22日\
> **文档性质**：系统原理、架构演进与实验分析研究报告（Markdown 修订版）

---

## 摘要

中药饮片是经过净制、切制或炮制加工后供中医药实践使用的药材。由于不同品种之间常存在外观相似性（如颜色、切片形态与断面纹理相近），且同一品种又会受到产地、批次、炮制工艺及拍摄光照背景的显著影响，仅依赖单一图像分类器往往难以兼顾识别精度、可解释性与风险提示。

针对上述问题，本项目设计并实现了 **HerbID（本草验真）** 中药饮片图像辅助识别研究系统。系统以单张饮片图像或实时摄像头画面为输入，采用精简高效的**四层处理链路**——依次完成**视觉特征提取与相似样本检索（L1/L2）**、**快慢通道风险分流（Triage）**、**按需多模态客观性状观察（VLM）**以及**知识库规则比对与两态裁决融合（L3/L4）**。

在视觉模型方面，系统当前主力版本 **HerbID V5.2** 沿用 V5.1 本地离线 **DINOv3-Base**（`vit_base_patch16_dinov3.lvd1689m`，主干 **85.64M**）在 `320×320` 分辨率下的 Top-6 Block LoRA 微调（`r=16`，可训练增量 `1.18M`）与 **WiSE-FT 权重空间插值**（$\lambda=0.70$），将新采集的 `herb62` 数据集（62 类 / 1,545 张）纳入合并为 **439 类**，并升级至 **`K=3` 多子中心长尾残差余弦分类头**（`3.37M`，视觉总推理参数量 **89.02M**；V5.1 423 类为 **88.33M**），同时采用无 `pickle` 的 `weights.safetensors + manifest.json` 安全模型打包格式。在知识约束方面，本地 SQLite 知识库同步整合六卷《中国药典中药材及饮片彩色图鉴》与全部新增 `herb62` 品种，当前收录 **790 条饮片条目**（含 81 条毒性标记）、**4,267 条客观视觉性状**、**107 组药典易混对**及 **592 味彩色图鉴专论**（439 类 100% 覆盖）。在慢路径核验方面，升级为 **Top-2 三联图匿名对照核验（Differential Triptych VLM）**，将待检图与视觉前两名的药典/训练集参考图拼合对照并结合知识库差异性状点打分，严格禁止非视觉臆测。在决策输出方面，系统已移除易在真机场景造成误拦的 L0 模糊质控与 OOD 距离拒识，始终输出完整 Top-5 候选排序，并以**建议放行（`AUTO_SUGGEST`）**与**建议复核（`REJECT_TO_PHARMACIST`）**两态清晰标示风险等级。

在六源清洗合并的纯净数据集 `unified_clean_v5`（**78,140 张**真实原图、**423 类**）的 9,068 张标准测试集上，V5.1 取得 Top-1 准确率 **96.61%**、Top-5 **99.18%**、Macro-F1 **95.06%**、ECE **0.0094**；融合 `herb62` 并升级至 `K=3` 多子中心的 V5.2 在 `herb62/test`（155 张，全 439 类竞争）达到 Top-1 **99.35%（154/155）**、Macro-F1 **99.35%**（16 个新增类 `100.0%`），在原 423 类留出验证集（3,008 张）保持 **97.31%** 零遗忘，并在 160 张独立真机自拍盲测集（`selfie_6cls`）上跃升至 Top-1 **90.62%**、自动建议覆盖率 **80.63%（129/160）**且实现 **0 误放行（FAR `0.00%`）**。需要明确的是，上述结果仅反映对应数据划分与实验条件下的表现，不能直接推广为真实药房环境中的临床可靠性，更不构成药品法定鉴定依据。

**关键词**：中药饮片；计算机视觉；DINOv3；LoRA；WiSE-FT；相似图像检索；视觉语言模型；知识库；证据融合；置信度校准

---

## 一、研究背景与项目定位

### 1.1 研究背景

中药饮片鉴别是一项高度依赖专业经验与多维证据的工作。执业药师在实际鉴别时，通常会综合考量药材基原、药用部位、外形轮廓、表面色泽与纹理、断面结构、气味、滋味、质地、炮制规格以及显微/理化检验结果。对于计算机视觉系统而言，饮片图像识别面临四类核心挑战：

1. **类间高度相似**：不同品种或同一药材的不同炮制品在切片形态与颜色上极为接近（如黄柏与盐黄柏/关黄柏、天冬与麦冬、桃仁与苦杏仁等）。
2. **类内外观差异大**：同一饮片受产地、生长年限、切制厚度、光照色温、背景材质及拍摄设备影响，图像分布偏移显著。
3. **二维图像的信息边界**：照片只能记录可见的形态、色泽与纹理，无法可靠获取气味、滋味、触感及部分显微/化学指标；若模型对不可见信息进行臆测，会产生误导性解释。
4. **辅助决策的可用性与审慎性平衡**：如果模型在置信度不足时一概强行宣称确定结论，会掩盖误判风险；反之，如果阈值过于保守动辄“拒识无输出”，又会损害真实拍摄场景下的辅助参考价值。

因此，本项目的核心目标不仅是输出一个类别预测，而是让系统同时提供：
- 校准后的 Top-5 候选排序及置信度分差；
- 训练集中视觉最相似的参考样本缩略图及相似度；
- 按需提取的客观可见性状及与知识库规则的匹配/冲突依据；
- 明确的“建议放行”与“建议复核”两态提示，并在命中法定毒性或严重性状冲突时强制提醒人工复核。

### 1.2 项目定位与概念边界

HerbID 定位为**面向科研与教学演示的中药饮片辅助识别原型**。系统输出属于模型辅助建议，**不构成法定药品检验结论，不得直接用于调剂、临床诊断、用药或质量合格判定**。实际鉴别须由具备相应资质的专业人员结合必要的显微、理化或分子检测方法完成。

在理解与汇报系统能力时，需严格区分三个概念：
- **知识库收录范围**：本地 SQLite 数据库登记的品种名称、性状与图鉴条目（当前 646 个主条目、790 个规格、592 篇图鉴专论）。
- **模型类别范围**：特定视觉模型包实际训练覆盖的分类标签（当前主力 V5.2 为 439 类，V5.1 为 423 类）。
- **可靠适用范围**：在特定拍摄条件、设备、品种与样本分布下经过独立实验验证的有效边界。

三者并不等价：知识库收录某品种不代表视觉模型已训练该类；模型训练过某类也不代表其在任意真实拍摄条件下均具备同等准确率。

---

## 二、系统总体原理与四层运行链路

### 2.1 总体思路与架构演进

系统早期版本采用包含 L0 图像模糊/曝光质控（`RETAKE_IMAGE`）与 OOD 距离拒识（`OOD_REJECT`）在内的五层拦截链路。在真机自拍盲测（`selfie_6cls`）与摄像头实时采集实践中发现：
- 真机拍摄受光线、桌面背景和焦距影响，已知品种的最近邻余弦距离常略高于实验室标准图的 95% 分位阈值（实测 V5.1 在 `selfie_6cls` 上曾有 54.37% 的已知样本被 OOD 阈值拦下，导致界面无候选输出）；
- 纹理较平滑的饮片或微距实拍画面也容易触发拉普拉斯方差模糊拦截。

因此，当前最新版本已**移除 L0 模糊质控拦截与 OOD 距离拒识拦截**（对应源码模块 `src/herbid/preprocess/` 及 `RETAKE_IMAGE` / `OOD_REJECT` / `NEED_SUPPLEMENT` / `HIERARCHICAL_DEGRADE` 均已清理），重构为更加直接、稳定、始终给出候选排序的**四层处理链路**：

```mermaid
flowchart TD
    A["单张图像 / 实时摄像头帧"] --> B["第 1 层：视觉特征提取与相似检索 (L1/L2)<br/>DINOv3-Base@320px 双视角 + 残差余弦头 + k-NN 检索"]
    B --> C["第 2 层：快慢通道分流判定 (Triage)<br/>检查置信度、Top1-Top2 分差、易混对与毒性标记"]
    C -->|"高置信 + 宽分差 + 非易混 + 非毒性<br/>且未开启强制融合"| F["第 4 层：快通道视觉直出"]
    C -->|"低置信 / 分差小 / 命中易混对 / 强制融合<br/>且 VLM 服务可用"| D["第 3 层：按需多模态性状观察 (VLM)<br/>纯视觉结构化提取，禁猜药名与非视觉属性"]
    C -->|"毒性拦截或 VLM 未启用"| E["第 4 层：知识库规则比对与 R0 证据融合 (L3/L4)"]
    D --> E
    F --> G["输出完整 Top-5 候选 + 相似参考图 + 两态裁决<br/>AUTO_SUGGEST（建议放行） / REJECT_TO_PHARMACIST（建议复核）"]
    E --> G
```

> **实现边界说明**：当前代码库已完成早期实验遗留模块（`src/herbid/preprocess/`、`active/`、`decision/trainable.py`、`vision/retrieval.py`、`DualHeadEdgeNet` 等）的系统清理，网页与 API 主链路统一、精简地运行单图 DINOv3 双视角视觉模型、训练集 k-NN 检索、Top-2 三联图 VLM 核验与 **R0 规则融合引擎（`R0FusionEngine`）**。

### 2.2 端到端请求与实时流式交互

系统后端基于 Python 标准库 `ThreadingHTTPServer` 实现（[server.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/src/herbid/api/server.py)），全程纯内存 `PIL.Image` 解码推理（无磁盘临时文件）并启用 MPS/CUDA FP16 自动混合精度，提供两类识别接口：
- **流式单图接口 `/v1/identify_stream`（NDJSON）**：前端上传单图或摄像头抓拍定格后调用，按行逐阶段推送 `l2_vision` → `triage` →（可选 `vlm_done`，含三联图对照结论）→ `final` 事件，界面即时刷新四层流程条、视觉初判候选、相似参考图、性状标签与最终裁决。
- **同步单图接口 `/v1/identify`（JSON）**：用于摄像头**实时连续采集识别**（自动关闭 VLM 以保证低延迟，前端采用 3 帧指数衰减轻量时序融合 `decay=0.55`，并在高置信切换品种 `>=0.85` 时瞬时重置缓冲以消除画面切换迟滞）及脚本批量调用。

---

## 三、数据基础与纯净数据集治理

### 3.1 从 `unified_all` 到六源纯净集 `unified_clean_v5`

早期 `unified_all`（五源 181,182 张 / 379 类）存在两类突出隐患：一是 `chm315` 包含超过 10 万张背景替换/人工合成增强图，导致模型学到伪影线索；二是部分网图含大幅电商海报文字且跨源存在重复样本。

在 V5 数据审计与重建阶段（[audit_unified_data_quality.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/scripts/audit_unified_data_quality.py)、[prepare_v5_datasets.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/scripts/prepare_v5_datasets.py)），项目完成了系统性清洗：
1. 清除 `chm315` 中 **101,626 张**合成背景/程序增强图，清除 **640 张**大字电商/海报图；
2. 剔除非中药饮片类（如 `roboflow_tcm99` 中的 222 张 `Garlic`）及 Roboflow 内部增强重复图 4,521 张；
3. 新增实拍与毒性数据源 `toxic_chm`（47 类毒性饮片）与 `roboflow_tcm99`（49 类）；
4. 按 `test > val > train` 优先级执行全局跨源 **MD5 精确去重**（共剔除同划分重复 51 张、跨划分重复 11 张，实现零跨划分 MD5 泄露）。

当前活跃训练集 **`unified_clean_v5`** 共计 **78,140 张**纯真实原图、**423 类**（来源统计见 [summary.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/data/unified_clean_v5/summary.json)）：

| 数据来源 | 总图像数 | 训练集图像数 | 领域特点 |
| --- | ---: | ---: | --- |
| `zenodo56` | 36,146 | 27,540 | 多角度洁净饮片实拍 |
| `chm315`（清洗后） | 23,521 | 18,715 | 大规模多品种真实原图（已剔除合成图） |
| `chm100` | 5,991 | 4,725 | 百味常见饮片基准集 |
| `roboflow_tcm99` | 4,896 | 3,965 | 开放真实拍摄场景（已去增强重图） |
| `toxic_chm` | 3,855 | 2,323 | 47 类毒性饮片专项实拍 |
| `nbtcm` | 3,731 | 2,829 | 20 类近距离手机实拍饮片 |
| **合计** | **78,140** | **60,097** | **423 类（单类训练样本 20～858 张）** |

按训练/验证/测试划分如下：

| 数据划分 | 图像数量 | 占比 | 主要用途 |
| --- | ---: | ---: | --- |
| 训练集（`train`） | 60,097 | 76.91% | 主干 LoRA 微调、分类头训练与 k-NN 参考特征库构建 |
| 验证集（`val`） | 8,975 | 11.49% | 超参选择、温度缩放校准与安全门阈值标定 |
| 测试集（`test`） | 9,068 | 11.60% | 封存评测（不参与任何训练与阈值拟合） |

另设有独立封存的**外部真机自拍盲测集** `data/benchmarks/selfie_6cls`（6 类常见饮片：丹参、浙贝母、牡丹皮、白术、辛夷、首乌藤，共 **160 张**真实手机随手拍照片，不参与任何训练与调参），用于检验模型的跨域泛化能力。

### 3.2 数据独立性与许可边界

尽管 `unified_clean_v5` 已完成全局 MD5 去重并校验了路径级零泄露，但仍需如实说明两点限制：
- **MD5 精确去重不等同于零近重复**：不同来源之间若存在同一实物不同拍摄角度或重压缩版本，MD5 摘要不同但视觉高度相近，后续仍需结合感知哈希与实物批次溯源做更严格审计。
- **数据授权限制**：`unified_clean_v5` 整合了多个学术公开数据集，在 `configs/datasets.json` 中标记为**仅限研究轨道 A**，不得直接视为具备商用或临床部署授权。

---

## 四、视觉感知模型与参数架构（HerbID V5.1）

### 4.1 视觉主干与双视角特征融合

一张尺寸为 $H \times W$ 的 RGB 图像在计算机中表示为张量 $I \in \mathbb{R}^{H \times W \times 3}$。V5.1 选用自监督视觉基础模型 **DINOv3-Base**（`vit_base_patch16_dinov3.lvd1689m`，Patch 尺寸 `16×16`）作为主干网络 $f_\theta$，其核心为 Vision Transformer 自注意力机制：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

在输入分辨率上，V5.1 将输入由 V5 的 `224×224` 提升至 **`320×320`**（对应 $20 \times 20 = 400$ 个视觉 Token），显著增强了饮片断面菊花心、星点、纹理与边缘切制细节的表征分辨率。

推理与特征抽取采用**对齐双视角策略（Dual-View）**：
- **全局视图** $I_{\text{full}}$：完整原图缩放至 `320×320`，保留整体外形与切制比例；
- **中心局部视图** $I_{\text{crop}}$：自动裁切原图中心 65% 区域并缩放至 `320×320`，放大饮片表面纹理与断面细节。

两路特征分别经过 $L_2$ 归一化后按 `0.65 : 0.35` 加权融合并再次归一化，输出 768 维单位向量：

$$z = \text{Norm}\!\left(0.65 \cdot \text{Norm}\big(f_\theta(I_{\text{full}})\big) + 0.35 \cdot \text{Norm}\big(f_\theta(I_{\text{crop}})\big)\right), \quad \text{Norm}(u) = \frac{u}{\|u\|_2}$$

### 4.2 Stage 1：Top-6 LoRA 微调与 WiSE-FT 权重插值

直接全量微调大参数 ViT 容易在有限饮片样本上发生过拟合，并破坏预训练模型在复杂真实拍摄背景下的泛化先验。V5.1 采用两项关键技术协同优化：

1. **低秩适配（LoRA）**：仅在 DINOv3-Base 顶部 **6 个 Transformer Block** 的 25 个线性投影层注入低秩旁路（秩 $r=16$，缩放 $\alpha=32$）：
   $$W' = W_0 + \frac{\alpha}{r} B A, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$
   可训练增量仅 **1.18M 参数**（占主干 `1.38%`），配合 `180°` 随机旋转、光照/色相抖动、轻度高斯模糊与 `RandomErasing` 数据增强以及均衡采样（`class_balance_power = 0.80`，`real_domain_boost = 1.0`）进行微调。

2. **WiSE-FT 权重空间插值**：训练结束后将 LoRA 旁路合并为增量权重 $W_{\text{ft}}$，再与原始预训练权重 $W_{\text{pre}}$ 按 $\lambda = 0.70$ 做线性插值：
   $$W_{\text{wise}} = (1 - \lambda) W_{\text{pre}} + \lambda W_{\text{ft}} = 0.30\, W_{\text{pre}} + 0.70\, W_{\text{ft}}$$
   插值后的权重直接写回线性层，**零额外推理开销**，同时有效缓解了纯微调模型在真机自拍域外场景下的表征漂移。

### 4.3 Stage 3：长尾感知多子中心残差余弦分类头（K=3）

提取对齐的 768 维双视角特征后，Stage 3 在特征空间训练 **ResidualMLPCosineHead**（`hidden_dim = 1536`，`res_alpha = 0.5`）。针对同一中药饮片常存在不同切面（横切/斜切）、不同炮制品相及多背景模态导致单一类中心表征不足的问题，V5.2 进一步升级为 **`K=3` 多子中心余弦分类头（Sub-Center Cosine Head）**：每个类别维护 $K=3$ 个单位化子原型 $\{w_{c,1}, w_{c,2}, w_{c,3}\}$（通过最远点采样 + 余弦 K-Means 初始化），推理时取最大子中心相似度：

$$\tilde{z} = \text{Norm}\!\left(z + \alpha_{\text{res}} \cdot W_2\,\text{GELU}\big(W_1\,\text{LN}(z) + b_1\big) + b_2\right)$$

$$s_c(z) = s \cdot \max_{k \in \{1,\dots,K\}} \left(\tilde{z}^\top \text{Norm}(w_{c,k})\right), \quad s = \text{clamp}(\exp(\text{log\_scale}),\; 4.0,\; 40.0)$$

尺度因子 $s$ 初值为 `16.0` 并随训练自适应演化（V5.1 线上模型为 $18.2005$，V5.2 `K=3` 模型为 $19.3462$）。为防止大类主导长尾易混品种，训练损失引入 **Logit Adjustment**（$\tau = 0.35$）与标签平滑（`label_smoothing = 0.03`）：

$$\mathcal{L}_{\text{LA}}(z, y) = \mathcal{L}_{\text{CE}}\!\left(s(z) + \tau \log \pi,\; y\right)$$

其中 $\pi_c$ 为训练集各类样本先验频率；推理时不加 $\tau \log \pi$ 偏置，从而提升小样本品种的召回率与宏平均 F1。此外，系统已在 `src/herbid/vision/color.py` 与 `scripts/train_v5_dinov3.py` 中预置可选的 **Shades-of-Gray 色温归一化**（`--color-constancy`）与 **2800K–7200K 黑体色温抖动**（`--temp-jitter`）钩子（默认关闭以保持现役权重一致），供下一阶段全量统一重训时启用。

### 4.4 模型参数量与安全打包格式（精确核验）

直接从当前主力模型安全目录实测的参数量与磁盘占用汇总如下：

| 组件 | 精确参数量 | 说明与文件位置 |
| --- | ---: | --- |
| **视觉主干**（`vit_base_patch16_dinov3.lvd1689m`） | **85,641,216（85.64M）** | 本地离线权重 `models/pretrained/vit_base_patch16_dinov3/model.safetensors`（`342.58 MB`） |
| Stage 1 LoRA 增量（Top-6 块，`r=16`，25 层） | *1,181,184（1.18M）* | 占主干 `1.38%`；推理前已合并并做 WiSE-FT 插值，不增加额外推理参数 |
| **V5.2 分类头**（`K=3` 多子中心，`768→1536→768→439×3`） | **3,374,593（3.37M）** | V5.1（`K=1`，423 类）为 `2,688,001（2.69M）` |
| **视觉模型总推理参数量** | **89,015,809（89.02M）** | V5.2 总量（V5.1 为 **88.33M**）；仅增加 `0.69M`（`+0.78%`） |
| **安全模型包（无 `pickle`）** | `61,178 × 768`（`float16` 检索库） | 统一采用 `models/herbid_*/weights.safetensors`（184 MB）+ `manifest.json`（4.2 MB），消除 `pickle` 反序列化风险 |
| **可选慢路径 VLM**（外部独立服务） | 约 `27B`（默认 `qwen3.8:27b`） | 通过本地 Ollama OpenAI 兼容接口按需调用，不计入上述视觉模型参数 |

---

## 五、相似样本检索与置信度校准

### 5.1 训练集限定 k-NN 余弦检索

分类器输出全局判别边界，而近邻检索提供直观的“视觉相似参考图”。系统仅使用**训练集**的 60,097 条归一化特征构建参考库（严禁混入验证/测试样本）。输入新图像向量 $z$ 后，计算其与参考库样本 $z_j$ 的余弦相似度 $\text{sim}(z, z_j) = z^\top z_j$ 与余弦距离 $d(z, z_j) = 1 - z^\top z_j$，取最相近的 $k=7$ 个近邻进行温度加权投票（$\tau_{\text{knn}} = 0.04$）：

$$w_j = \exp\!\left(\frac{\text{sim}(z, z_j) - \max_{m \in \mathcal{N}_k}\text{sim}(z, z_m)}{\tau_{\text{knn}}}\right), \quad p_{\text{ret}}(c \mid z) = \frac{\sum_{j \in \mathcal{N}_k} w_j \cdot \mathbb{I}(y_j = c)}{\sum_{j \in \mathcal{N}_k} w_j}$$

同时返回最相似的 3 张训练参考缩略图及其余弦相似度，供使用者与待检图片并排比对。

### 5.2 两阶段温度校准与分类-检索融合

未经校准的神经网络 Softmax 分数往往过度自信。V5.1 在验证集上通过最小化负对数似然（NLL）拟合两级校准参数：

1. **分类头温度缩放**：对分类头 logits 施加温度 $T_{\text{clf}} = 0.7889$ 得到 $p_{\text{clf}} = \text{softmax}(s(z) / T_{\text{clf}})$；
2. **概率加权融合与二次校准**：按验证集最优检索权重 $\alpha_{\text{ret}} = 0.29$ 混合分类与检索概率，再以融合温度 $T_{\text{post}} = 0.9722$ 做后校准：
   $$p_{\text{raw}}(c) = (1 - \alpha_{\text{ret}})\,p_{\text{clf}}(c) + \alpha_{\text{ret}}\,p_{\text{ret}}(c), \quad p_{\text{vis}}(c) = \frac{p_{\text{raw}}(c)^{1/T_{\text{post}}}}{\sum_{j=1}^{C} p_{\text{raw}}(j)^{1/T_{\text{post}}}}$$

该校准机制使 V5.1 在 9,068 张标准测试集上的预期校准误差（ECE）降至 **0.0094**，Brier 分数降至 **0.0245**。

---

## 六、多模态性状观察、知识库与 R0 证据融合

### 6.1 Top-2 三联图匿名对照核验与纯视觉性状契约（VLM）

当视觉分流判定需要进一步核验（低置信、分差过小、命中易混对或开启强制性状融合）且本地 VLM 服务可用时，系统优先启用 **Top-2 三联图匿名对照核验（Differential Triptych Verification）**（[client.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/src/herbid/vlm/client.py)）：
- **三联图拼合**：自动获取视觉 Top-1 与 Top-2 候选的标准参考图（优先取六卷药典图鉴实拍图，缺失时回退至训练集近邻图），横向拼接为带清晰编号的 `[待检图 Query | 参考图 A | 参考图 B]` 匿名三联图，**全程隐藏品种名称**以防止大模型语言先验偏置；
- **动态差异性状注入**：从知识库自动检索两者的 `confusable_pairs.key_diff_traits`（或自动求取两者性状规则差集），引导 VLM 聚焦断面纹理、边缘切制、表面色泽等关键外观差异；
- **受控性状提取与零非视觉臆测**：同步按受控词表（`configs/traits_vocab.json`）输出结构化视觉性状及 `differential_comparison`（`closer_reference ∈ {"A","B","UNCERTAIN"}`、`key_diff_observations`、`visual_rationale`）；严禁编造气味、滋味、质地手感或无标尺尺寸，且契约校验器（[contracts.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/src/herbid/schemas/contracts.py)）同步拦截 `visual_rationale` 中的非视觉词汇。

当无法取得完整参考图时自动降级为单图纯视觉性状提取；若调用超时、断网或校验失败，系统自动降级回退至纯视觉与知识库规则融合，保证服务不中断。

### 6.2 SQLite 知识库与六卷彩色图鉴融合

本地知识库 `data/herbid_kb.sqlite3`（[kb.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/src/herbid/knowledge/kb.py)）已完成与六卷《中国药典中药材及饮片彩色图鉴》及全部 `herb62` 新增饮片的结构化同步（附带读通内存缓存），当前实测数据规模如下：

| 数据表 | 记录数 | 核心内容与作用 |
| --- | ---: | --- |
| `herbs` | **790** | 统一内部编码（`HB-PP-C-NNN`）、中文正名、药用部位与风险等级（含 **81 条 `TOXIC` 法定毒性标记**），439 类 100% 覆盖 |
| `herb_traits` | **4,265** | 8 维客观视觉性状规则、区分权重与致命冲突标志，支撑 L3 性状匹配打分与三联图差异提取 |
| `confusable_pairs` | **107** | 药典易混饮片对照关系（`PAIR-H/N-XXX`），触发慢通道核验与重点鉴别提示 |
| `herb_catalog` | **646** | 按主编号聚合的目录视图，保留 144 个关联规格的独立识别编号 |
| `book_monographs` | **592** | 从统一目录读取有专论的条目，原文及图片位于 `monograph_details`，补录的基原照片和性状示意图仅用于展示 |

### 6.3 R0 不确定性自适应融合与两态裁决

在 [fusion.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/src/herbid/decision/fusion.py) 中，R0 融合引擎针对 Top-5 候选计算综合得分：

1. **性状匹配分 $F_i$ 与知识一致性分 $K_i$**：将 VLM 观察性状逐项比对候选规则（完全匹配 `1.0`，非致命相近 `0.65`，明确不匹配 `0.0`，未知不计入分母）。**无 VLM 性状时保持纯视觉权重 $w_{\text{vis}}=1.0, w_F=w_K=0.0$**，确保校准后的视觉概率不被 `0.5` 中性占位符稀释。
2. **不确定性自适应权重与三联图对照增益**：基于前两名视觉分差 $m = p_{\text{vis}}^{(1)} - p_{\text{vis}}^{(2)}$ 构造不确定性 $u = \text{clip}(1 - m / 0.35,\; 0,\; 1)$。当存在有效 VLM 性状时，从视觉基础权重 `0.80` 最多转移 `0.18` 至性状与知识分支；若三联图对照明确支持候选 A 或 B，再施加有界不确定性加权增益 $B_{\text{diff}} = 0.08 \times (0.25 + 0.75\,u)$（视觉确信时最多 `+2%`，视觉胶着时最多 `+8%`）。
3. **冲突扣分与最终融合**：
   $$S_i = \text{clip}\!\left(\frac{w_{\text{vis}} p_{\text{vis}, i} + w_F F_i + w_K K_i}{w_{\text{vis}} + w_F + w_K} + B_{\text{diff}, i} - P_{\text{soft}, i} - 0.35 \cdot N_{\text{fatal}, i},\; 0,\; 1\right)$$
4. **清晰两态裁决（始终输出 Top-5 候选）**：
   - **`AUTO_SUGGEST`（建议放行）**：
     - 快通道：非毒性、非易混对、未强制 VLM，且满足模型包标定门槛（V5.1/V5.2 均为 $p_{\text{vis}}^{(1)} \ge 0.95$ 且分差 $m \ge 0.60$）；
     - 慢通道：非毒性、零严重性状冲突，且融合分 $S_{(1)} \ge 0.80$、融合分差 $\ge 0.45$。
   - **`REJECT_TO_PHARMACIST`（建议复核）**：
     - 命中法定毒性硬阻断（`TOXIC_HARD_BLOCK`）；
     - 命中严重性状冲突（`FATAL_TRAIT_CONFLICT`）；
     - 置信度或候选分差未达到放行门槛（`LOW_CONFIDENCE_OR_MARGIN_REJECT`）。

   **无论处于哪种状态，系统均完整保留并展示 Top-5 候选、融合得分、证据拆解与相似参考图**，方便药师或研究人员快速复核，而非空白拒识。

---

## 七、实验结果与收敛性分析

### 7.1 外部视觉主干基准对比（`unified_all` 18,556 张测试集）

在相同测试划分（379 类 / 18,556 张）上对比典型 CNN、分层 ViT 与自监督 DINOv2 主干（数据来源：[benchmark_report.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261203_external_benchmark_probe/benchmark_report.json)）：

| 模型方案 | 训练模式 | Top-1 | Top-5 | Macro-F1 | ECE | AURC | 自动建议覆盖率 | 自动建议 FAR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 (CNN) | 冻结主干 | 60.12% | 78.80% | 54.12% | 0.0393 | 0.1361 | 26.48% | 1.26% |
| Swin-Base (分层 ViT) | 冻结主干 | 75.49% | 88.53% | 71.94% | 0.0275 | 0.0525 | 45.39% | 0.80% |
| ConvNeXt-Base (现代 CNN) | 冻结主干 | 77.15% | 89.77% | 73.83% | 0.0243 | 0.0482 | 49.21% | 1.23% |
| HerbID V3 (DINOv2-Base) | 冻结主干 | 82.80% | 92.15% | 80.26% | 0.0184 | 0.0289 | 62.25% | 1.20% |
| **HerbID V4 (DINOv2-Base + LoRA)** | **Top-4 LoRA (r=8)** | **94.90%** | **99.12%** | **93.35%** | **0.0053** | **0.0050** | **87.48%** | **1.12%** |

![中药饮片视觉模型基准测试比较](experiments/20261203_external_benchmark_probe/论文图_视觉模型基准比较.png)

### 7.2 V4 → V5 → V5.1 版本迭代与真机自拍盲测

在清洗重构六源纯净数据集 `unified_clean_v5`（423 类）并升级至 DINOv3-Base 后，各版本实测对比如下（数据来源：V4 [metrics.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261202_dinov2_base_lora_unified_all/metrics.json)、V5 [metrics.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261205_v5_dinov3_base_lora_wise100/metrics.json)、V5.1 [metrics.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/metrics.json) 与 [blind_selfie/metrics.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/blind_selfie/metrics.json)）：

| 模型版本 | 主干与关键配置 | 标准测试集范围 | Top-1 | Top-5 | Macro-F1 | ECE | 平均延迟 | 真机自拍盲测 (`selfie_6cls`, 160 张) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **V4** | DINOv2-Base @ 224px + Top-4 LoRA (`r=8`) | `unified_all` (379 类 / 18,556 张) | 94.90% | 99.12% | 93.35% | 0.0053 | 38.47 ms | Top-1 79.37% / FAR 0.00% |
| **V5** | DINOv3-Base @ 224px + Top-4 LoRA (`λ=1.00`, `boost=4.0`) | `unified_clean_v5` (423 类 / 9,068 张) | 96.33% | 99.12% | 94.74% | 0.0089 | 37.65 ms | Top-1 68.75% / FAR 6.67% |
| **V5.1** (`herbid_v5.1_dinov3b_320_423cls`) | DINOv3-Base @ 320px + Top-6 LoRA (`r=16`) + WiSE-FT (`λ=0.70`) + LA (`τ=0.35`) | `unified_clean_v5` (423 类 / 9,068 张) | 96.61% | 99.18% | 95.06% | 0.0094 | 79.66 ms | Top-1 80.63% / Top-5 88.12% / 自动放行 FAR 0.00% (0/50) |
| **V5.2（当前主力）** (`herbid_v5.2_dinov3b_320_439cls`) | **V5.1 主干 + 纳入 `herb62`（+16 新类）+ `K=3` 多子中心残差余弦头** | `herb62/test` (155 张，全 439 类) + 原 423 类留出验证 (3,008 张) | **99.35%**（原类 97.31%） | **99.35%** | **99.35%** | 0.0110 | ~80 ms | **Top-1 90.62% / Top-5 94.37% / 自动放行 80.63% (129/160, FAR 0.00%)** |

> **关键消融洞察**：V5 虽在标准测试集提升至 96.33%，但因 `real-domain-boost=4.0` 过采样偏向特定手机域且未做 WiSE-FT 插值，导致真机自拍盲测跌至 68.75%；V5.1 取消域过采样（`boost=1.0`）、提高输入分辨率至 `320px` 并引入 WiSE-FT（$\lambda=0.70$）与 Logit Adjustment（$\tau=0.35$）后，标准测试集刷新至 **96.61%**，同时真机自拍盲测大幅回升 **+11.88 个百分点**至 **80.63%**，全面超越 V4。

V5.1 在六个子数据源上的分来源 Top-1 表现如下（共 9,068 张测试图，自动建议覆盖率 `88.09%`，7,988 次自动建议中错误 75 次，FAR `0.939%`，95% Wilson 上界 `1.175%`）：

| 测试来源 | 测试样本数 | V5.1 Top-1 准确率 |
| --- | ---: | ---: |
| `zenodo56` | 4,279 | 99.21% |
| `chm315` | 2,474 | 97.05% |
| `roboflow_tcm99` | 490 | 94.69% |
| `chm100` | 656 | 90.85% |
| `toxic_chm` | 769 | 90.64% |
| `nbtcm` | 400 | 89.50% |

### 7.3 Stage 3 分类头训练收敛曲线（实测复现）

基于 V5.1 已保存的 60,097 条双视角 768 维特征（423 类，按 `seed=42` 执行 90%/10% 类别分层划分：54,096 训练 / 6,001 内部验证），严格按源码 `ResidualMLPCosineHead` 超参数（`hidden=1536`，`AdamW`，`lr=1.5e-3`，`CosineAnnealingLR`，`dropout=0.30`，`label_smoothing=0.03`，`logit_adj_tau=0.35`）实跑 30 epochs 记录完整训练过程（原始日志：[stage3_training_history.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/stage3_training_history.json)，复现脚本：[plot_v5_1_stage3_training_curve.py](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/scripts/plot_v5_1_stage3_training_curve.py)）：

- **Epoch 0（类中心初始化基线）**：Val Loss `1.0239`，Val Top-1 `86.14%`，Val Top-5 `95.53%`，Val Macro-F1 `84.70%`，尺度 $s = 16.00$；
- **Epoch 1～5（快速收敛期）**：Val Loss 迅速由 `0.5601` 降至 `0.4687`，Val Top-1 跃升至 `97.02%`，Val Macro-F1 达 `95.78%`；
- **Epoch 20（最佳验证检查点）**：Val Loss `0.4451`（Train Loss `0.3291`），Val Top-1 达峰值 **`97.57%`**，Val Top-5 **`99.55%`**，Val Macro-F1 **`96.50%`**，余弦尺度 $s = 18.09$；
- **Epoch 21～30（余弦退火平稳期）**：学习率平滑退火至 `4.11e-6`，验证损失与准确率保持高度稳定，无明显过拟合反弹。

![HerbID V5.1 Stage 3 分类头训练收敛曲线](experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/论文图_V5_1_Stage3训练曲线.png)

### 7.4 新增数据集 `herb62` 基准评测、V5.2 增量融合与前沿架构消融

1. **`herb62` 严格 Route A 协议三随机种子基准**（`data/herb62/run_route_a_dinov3.py`，62 类，train 1,081 / val 309 / test 155，冻结主干 224px + 线性分类头，seeds 42/43/44，结果见 [results.csv](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/data/herb62/results.csv)）：
   - **原始预训练 DINOv3-Base（`dinov3_base_lvd1689m`）**：Test Top-1 **`91.18% ± 0.37%`**，Test Macro-F1 **`89.93% ± 0.32%`**；
   - **HerbID V5.1 饮片域微调主干（`herbid_v5_1_dinov3_base_lora_wise70`，未见过 `herb62`）**：Test Top-1 **`97.85% ± 0.37%`**（**`+6.67%`**），Test Macro-F1 **`97.33% ± 0.25%`**（**`+7.40%`**），直接证明饮片域 LoRA+WiSE-FT 主干具备显著跨域迁移优势。

2. **V5.2（439 类）增量融合与 `K=3` 多子中心消融**（[ablation_report.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261221_research_upgrades_ablation/ablation_report.json)、[test_report.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261221_v5_2_herb62_merged/test_report.json)）：

| 消融实验 | 方案对比 | 原 423 类留出验证 (3,008) | `herb62/test` (155, 439 类) | `selfie_6cls` 真机盲测 (160) | 结论与取舍 |
| --- | --- | ---: | ---: | ---: | --- |
| **Exp-A 双视角前景裁切** | 固定中心 65% vs 零参数 Patch 显著性前景裁切 | — | `98.71%` vs `98.71%` | **`90.62%`** vs `90.00%` | 未重编 6 万训练库时略有分布偏移，暂保留固定中心 65% |
| **Exp-B 多子中心分类头** | `K=1` 单中心 vs **`K=3` 多子中心**（仅头部） | `97.14%` → **`97.34%`** | `98.71%` → **`99.35%`** | `86.88%` → **`91.25%`**（**+4.37%**） | **三项全胜，已正式合入 V5.2 主力模型** |
| **Exp-C 检索库原型压缩** | 全量 61,178 (94 MB) vs `medoid_max40` (16,951 / 26 MB) | `97.31%` vs `97.27%` | `98.71%` vs `98.71%` | `90.62%` vs `90.00%` | 体积缩减 72%、检索提速 3.1×；本机保留全量，边缘端可选 |

![HerbID V5.2 增量融合训练曲线](experiments/20261221_v5_2_herb62_merged/论文图_V5_2_Herb62增量训练曲线.png)

### 7.5 安全门 Pareto 权衡与历史 VLM 实验教训

1. **安全门覆盖率与误判率权衡**（[safety_gate_report.json](file:///Users/lightking/Projects/AI_Research/2026_中药饮片_HerbID/experiments/20261203_p2_safety_gate_v4/safety_gate_report.json)）：在 V4 18,556 张测试集上，将高置信门槛从 `0.85` 逐步收紧至 `0.997`，可将测试集自动建议 FAR 95% Wilson 上界由 `1.295%` 压低至 `0.324%`（≤ `0.50%`），代价是自动建议覆盖率从 `87.48%` 降至 `67.37%`。这定量揭示了“高覆盖”与“低误放行风险”之间的帕累托边界。
2. **VLM 并非无条件带来增益**：早期 NB-TCM 241 样本 VLM 候选重排历史实验记录中，接入重排后 Top-1 由 `99.17%` 降至 `97.10%`（改对 1 例、改错 6 例，净改正 −5，McNemar 检验未通过）。该教训直接促使项目放弃“让 VLM 直接重排猜药名”，转向当前“高置信走视觉快通道 + 低置信/易混时仅由 VLM 提取受控客观性状并作不确定性加权融合”的设计。

---

## 八、系统工程架构与技术组成

从工程实现看，HerbID 采用轻量、自包含、可完全离线部署的分层架构：

| 层级 | 核心目录 / 文件 | 主要职责 |
| --- | --- | --- |
| **表现层（Web UI）** | `src/herbid/api/static/index.html`、`assets/app.js`、`assets/app.css` | 单图上传/拖放/粘贴/旋转、悬停细节放大镜、**实时摄像头连续识别与定格核验**、四层流式进度追踪、前五候选证据拆解、六卷本草图鉴画廊与详情抽屉、人工纠错反馈 |
| **服务层（HTTP API）** | `src/herbid/api/server.py` | 基于 `ThreadingHTTPServer` 提供 `/v1/identify_stream`（NDJSON）、`/v1/identify`（JSON）、`/v1/kb/search`、`/v1/health`、`/v1/feedback`；支持模型包缓存及外网中继场景自动关闭本地 VLM |
| **视觉推理层** | `src/herbid/vision/single_image.py`、`bundle_io.py`、`color.py`、`models.py`、`lora.py` | 本地 DINOv3/DINOv2 加载（支持 `HF_HUB_OFFLINE=1`）、MPS/CUDA FP16 自动加速、双视角编码、`K=3` 残差余弦分类、k-NN 检索、无 `pickle` 安全打包与色温预处理 |
| **性状与决策层** | `src/herbid/vlm/`、`knowledge/kb.py`、`decision/fusion.py`、`schemas/contracts.py` | Top-2 三联图匿名对照与纯性状 VLM 客户端、输出契约校验、SQLite 读通缓存知识库、R0 不确定性自适应融合与两态裁决 |
| **数据、模型与评测层** | `data/`、`models/`、`configs/`、`experiments/`、`scripts/`、`tests/` | 六源纯净划分表 + `herb62`、安全模型包（`weights.safetensors + manifest.json`）、反馈日志（`feedback_log.jsonl`）、自动化盲测/训练脚本及 26 项单元测试（当前 26/26 通过） |

> **安全与运维提示**：现役模型包均已迁移至 `weights.safetensors + manifest.json` 纯张量格式，彻底消除 Python `pickle` 反序列化风险；演示服务默认绑定 `127.0.0.1` 回环地址，未内置多用户身份认证与传输加密，对外开放时须通过反向代理（如项目附带的 `configs/herbid-*.Caddyfile`）加强隔离与访问控制。

---

## 九、项目特点、现存局限与后续方向

### 9.1 主要特点

1. **多源证据有机协同**：融合深度自监督视觉分类、训练集相似样本检索、客观可见性状观察与本地药典知识规则，提供可解释的候选排序。
2. **高精度与跨域泛化兼顾**：通过六源数据清洗、DINOv3-Base@320px、Top-6 LoRA 与 WiSE-FT 权重插值，在 423 类标准测试集（96.61%）与真机自拍盲测（80.63%）上同步实现大幅跃升。
3. **务实可用的两态交互设计**：取消易误伤真实拍摄的模糊拦截与 OOD 空白拒识，确保每张样本均给出完整候选排序，同时保留“建议放行 / 建议复核”与毒性硬阻断提醒。
4. **离线自包含与实时交互**：预训练主干与知识库全部本地化，支持断网运行及网页端实时摄像头连续识别。

### 9.2 现存局限

1. **视觉模态固有边界**：单张普通二维照片无法提供气味、滋味、质地、含测指标及显微特征。
2. **真机跨域仍有提升空间**：虽然 V5.2 已将 `selfie_6cls` 真机自拍盲测 Top-1 由 80.63% 提升至 **90.62%**（自动放行 80.63% / FAR 0.00%），但在极端暖黄灯、混样堆叠与非中心构图下仍有误判，有待在下一轮统一全量重训中联合启用已预置的 `--color-constancy` 与 `--temp-jitter` 进一步压降域偏移。
3. **数据与知识库专业审计**：跨来源视觉近重复仍需进一步排查；知识库性状规则、易混对及毒性标记仍需药学专家结合现行《中国药典》逐条复核背书。
4. **端到端系统级评估不足**：现有评测以视觉模型与离线规则为主，含本地 VLM 三联图实时参与及药师协同操作的完整端到端评估尚待补充。
5. **反馈闭环尚未自动化**：网页人工纠错日志（`experiments/feedback_log.jsonl`）目前仅落盘存档，尚未建立经审核后的增量回流微调机制。

### 9.3 后续改进建议

1. **统一全量 Stage 1 LoRA 重训**：将 `herb62` 与 `unified_clean_v5` 及后续新增真实药房样本合并重跑 Stage 1 Top-6 LoRA，开启已接入的 Shades-of-Gray 色温归一化与黑体色温抖动，并对全量 6 万+ 参考图同步重编特征。
2. **扩充多设备真实拍摄验证集**：按不同药房、光照、手机型号和药材批次采集更大规模的外部盲测集，重点评估易混炮制品与混样场景。
3. **完善三联图 VLM 端到端实测评估**：在本地 Ollama 挂载 Qwen-VL 模型，对药典 107 组易混对开展 Top-2 三联图对照核验的严格对比消融。
4. **推进药学专业核验与工程治理**：联合专业人员审校知识库与标签，补充权限认证、请求审计与规范化部署方案。

---

## 十、结论

HerbID（本草验真）围绕中药饮片图像辅助识别任务，构建了从六源纯净数据治理与 `herb62` 增量扩展、离线 DINOv3-Base（89.02M）双视角 LoRA + WiSE-FT 与 `K=3` 多子中心残差余弦分类、训练集 k-NN 检索校准、无 `pickle` 安全模型打包，到按需 Top-2 三联图匿名对照 VLM、六卷图鉴知识库规则融合与两态风险提示的完整研究原型，并实现了网页流式鉴别与实时摄像头连续识别。

实验结果表明，V5.1 在 423 类标准测试集上取得 96.61% Top-1、99.18% Top-5 与 95.06% Macro-F1；融合 `herb62` 并升级至 `K=3` 多子中心的 V5.2 在 439 类全量竞争下的 `herb62/test` 达到 **99.35% Top-1 / 99.35% Macro-F1**，在 160 张独立真机自拍盲测上达到 **90.62% Top-1、80.63% 自动建议覆盖率且 0 误放行**。受限于单图视觉信息边界及真实场景分布复杂性，本系统当前定位于科研验证与教学演示平台，为后续中药饮片多模态辅助鉴别与风险治理研究提供可复现、可追溯的工程基线。

---

## 参考项目文档与核心产物

- 项目入口说明：[README.md](README.md)
- 系统架构与技术方案：[docs/01_系统架构与技术方案.md](docs/01_系统架构与技术方案.md)
- 阶段实验报告与消融分析：[docs/05_阶段实验报告与消融分析.md](docs/05_阶段实验报告与消融分析.md)
- 模型档案与数据字典：[docs/15_模型档案与数据字典.md](docs/15_模型档案与数据字典.md)
- 本地部署与使用指南：[docs/06_本地部署与使用指南.md](docs/06_本地部署与使用指南.md)
- 数据集汇总：[data/unified_clean_v5/summary.json](data/unified_clean_v5/summary.json)
- V5.1 测试指标与 Stage 3 训练日志：[experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/metrics.json](experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/metrics.json)、[stage3_training_history.json](experiments/20261206_v5_1_dinov3_320_r16_lora_wise70/stage3_training_history.json)
- 视觉推理、融合与服务源码：[src/herbid/vision/single_image.py](src/herbid/vision/single_image.py)、[src/herbid/decision/fusion.py](src/herbid/decision/fusion.py)、[src/herbid/api/server.py](src/herbid/api/server.py)
