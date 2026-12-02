# 03 · 性状 Schema 与系统接口规范

> 版本：v1.0 ｜ 更新日期：2026-11-30  
> 适用范围：L2/V 性状提取与重排、L3 知识库建模、L4 决策状态机及 FastAPI 前后端交互。

## 1. 性状 Schema 核心原则：“不可见即未知”

普通手机或工位相机拍摄的饮片照片**无法可靠提供气味、味道、质地硬度，也无法在无尺度参照物时提供真实毫米尺寸**。因此系统强制将性状拆分为三类：

1. **视觉可观测性状（`visual_traits`）**：VLM 可从图像直接提取，但若因遮挡、模糊或角度不足无法判断，必须输出 `"unknown"` 或 `null`。
2. **条件可观测性状（`conditional_traits`）**：仅在满足前提条件时允许填充（如 `scale_calibrated == true` 时才允许填写 `diameter_mm` / `length_mm`；存在断面特写时才允许填写 `cross_section` 细节），否则必须为 `null`。
3. **非视觉性状（`non_visual_traits`）**：气味（`odor`）、味道（`taste`）、手捏质地（`texture_feel`）等。**严禁 VLM 填写或猜测**，VLM 输出中一律置为 `null`，仅允许通过用户/药师主动补充写入。

---

## 2. 性状 JSON Schema v1.0 与受控词表

### 2.1 标准性状 JSON 结构

```json
{
  "schema_version": "1.0",
  "visual_traits": {
    "part_category": "根及根茎类",
    "shape": "细长条状",
    "surface_color": ["灰黄色", "灰棕色"],
    "surface_texture": ["纵向细纹"],
    "special_structures": ["大量细长根须"],
    "rhizome_structure": "unknown",
    "cut_type": "段状"
  },
  "conditional_traits": {
    "cross_section_visible": true,
    "cross_section_color": "黄白色",
    "cross_section_pattern": "unknown",
    "scale_calibrated": false,
    "diameter_mm": null,
    "length_mm": null
  },
  "non_visual_traits": {
    "odor": null,
    "taste": null,
    "texture_feel": null,
    "source": "none"
  },
  "observability_notes": {
    "occluded_or_unclear": ["rhizome_structure", "cross_section_pattern"],
    "image_quality_flags": []
  }
}
```

### 2.2 受控词表概要（完整配置见 `configs/traits_vocab.json`）

采用**“核心闭集枚举 + `special_structures` 有界扩展标签（最多 3 个）”**两层设计：核心字段严格闭集以保障 L3 性状匹配与信息增益可计算，`special_structures` 在固定核心枚举外允许最多 3 个简短 `extra_tags` 以保留罕见药典特征。

| 字段 | 允许值示例（均包含 `"unknown"`） | 说明 |
|---|---|---|
| `part_category` | `根及根茎类`, `全草类`, `果实种子类`, `皮类`, `叶类`, `花类`, `茎木类`, `菌藻树脂及其他`, `unknown` | 与 CHM-100 7 大药用部位对齐并支持扩展 |
| `shape` | `圆形切片`, `斜切片`, `细长条状`, `不规则块状`, `颗粒/籽粒状`, `丝状`, `片叶状`, `花蕾/花朵状`, `段状`, `卷筒状`, `unknown` | 描述饮片整体形态 |
| `cut_type` | `薄片`, `厚片`, `斜片`, `直片`, `段`, `块`, `丝`, `碎块/颗粒`, `原药材/整品`, `unknown` | 闭集切制规格枚举 |
| `surface_color` | `灰黄色`, `灰棕色`, `黄白色`, `红棕色`, `暗褐色`, `灰绿色`, `紫黑色`, `金黄色`, `乳白色`, `黄绿色`, `unknown` | 支持 1–2 个主色调枚举 |
| `surface_texture` | `纵向细纹`, `横向皮孔`, `网状皱纹`, `光滑`, `绒毛/毛茸`, `鳞片/节环`, `疣状突起`, `粗糙裂纹`, `unknown` | 支持多选枚举（≤3） |
| `special_structures` | `大量细长根须`, `芦头`, `油点/油室`, `绒毛/毛茸`, `节环`, `纵沟/棱线`, `硬刺`, `粉霜`, `花萼/花托`, `果柄`, `种脐`, `unknown` | 核心闭集 + 可选 `extra_tags`（≤3） |
| `cross_section_pattern` | `菊花心`, `车轮纹`, `云锦纹`, `朱砂点`, `星点`, `金井玉栏`, `油室/油点`, `粉性均质`, `角质半透明`, `木质放射纹`, `中空/髓部疏松`, `unknown` | 仅在 `cross_section_visible=true` 时填写 |
| `odor` / `taste` / `texture_feel` | `芳香浓烈`, `微香`, `辛香浓烈`, `特异臭`, `气微` / `辛辣麻舌`, `苦`, `极苦`, `甘`, `酸涩`, `微辛凉`, `淡` / `质硬难折`, `质脆易断`, `粉性`, `韧性`, `绵软`, `油润` | **仅限用户/药师补充**，`source` 标为 `"user_input"` |

---

## 3. L2/V（VLM）强约束输出契约

当路由层按需触发 VLM 时，VLM 接收：`原图 +（可选）高分辨率裁区图 + 上游 L2/C 的 Top-K 候选清单及关键鉴别要点`，必须以**短输出、严格 JSON** 返回，禁止自由长文：

```json
{
  "schema_version": "1.0",
  "selected_herb_id": "HERB_0012",
  "selection_mode": "CANDIDATE_MATCH",
  "visual_traits": { "...": "同 2.1 结构，非视觉字段强制为 null" },
  "supporting_traits": ["大量细长根须", "纵向细纹", "黄白色断面"],
  "conflicting_traits": [],
  "needs_more_info": ["根茎连接处特写", "气味(是否辛香麻舌)"]
}
```

### 强约束与降级规则
1. **枚举闭集约束**：`selected_herb_id` 只能是上游传入 `candidate_ids` 中的某一个 ID，或 `"NONE"`（当认为均不匹配/疑似 OOD 时）；若生成词表外药名，视为契约违约。
2. **禁用口头置信度**：Schema 中**不设** `vlm_confidence` 文本打分字段，避免未校准的口头数字污染融合层；若需连续分，仅允许从服务端提取受控候选 token 的条件对数似然并独立校准。
3. **契约校验与熔断**：服务端对 VLM 输出执行 Pydantic/JSON Schema 校验；若解析失败、越界填写非视觉字段或超时（> 1,700 ms），记录 `vlm_fallback_reason` 并立即降级使用 L2/C + L3 规则结果，不阻塞主链路。

---

## 4. L3 知识库与易混对数据模型

MVP 阶段采用 SQLite，工程版无痛迁移至 PostgreSQL（+ pgvector），核心 4 张表如下：

| 表名 | 核心字段 | 用途 |
|---|---|---|
| `herbs` | `herb_id (PK)`, `name_zh`, `latin_name`, `part_category`, `base_herb`, `processing_method`, `risk_level (NORMAL/HIGH/TOXIC)`, `requires_non_visual (BOOL)` | 药材与品规主表，支撑标签层级退化与毒性硬阻断 |
| `herb_traits` | `herb_id (FK)`, `trait_key`, `expected_values (JSON)`, `discriminative_weight`, `is_visual (BOOL)`, `conflict_is_fatal (BOOL)` | 药典标准性状库，支撑性状匹配度 $F_i, K_i$ 与冲突检测 |
| `confusable_pairs` | `pair_id (PK)`, `herb_a`, `herb_b`, `key_diff_traits (JSON)`, `recommended_actions (JSON)`, `risk_flag` | 易混药材对照表，驱动 VLM 触发与主动鉴别候选追问 |
| `standard_images` | `img_id (PK)`, `herb_id (FK)`, `image_path`, `batch_id`, `split`, `view_type (MAIN/SECTION/CLOSEUP)`, `embedding_id` | 标准图库与 FAISS 索引映射，保证训练/评测批次隔离 |

---

## 5. L4 决策状态机与并发安全协议

### 5.1 五态决策输出

| 决策状态 (`decision_state`) | 触发条件 | 系统输出行为 |
|---|---|---|
| `RETAKE_IMAGE` | L0 质控不通过（严重模糊、过曝/欠曝、空盘、疑似多品混放） | 不进入推理，返回具体重拍指引 |
| `AUTO_SUGGEST` | 校准后综合分高于高阈值、Top-1/Top-2 边际分差达标、无关键性状冲突、且未命中 `TOXIC`/强制人工规则 | 输出主候选建议 + Top-K 近邻标准图 + 性状对照（仅具建议权） |
| `NEED_SUPPLEMENT` | 中置信或 2–3 个易混候选胶着，且存在高信息增益的可补充动作（且未超最大轮次） | 返回初步候选 + 1–2 项按信息增益排序的补拍/追问请求 |
| `HIERARCHICAL_DEGRADE` | 药材基原高置信，但炮制/规格（如生品 vs 炙品）视觉置信不足 | 输出“确认基原 + 规格待药师复核”的层级退化建议 |
| `REJECT_TO_PHARMACIST` | 低置信、OOD 距离超阈、关键性状冲突、毒性/不可视硬阻断、或 VLM/全链路超时 | 拒绝自动鉴定，直接转人工药师复核并展示风险原因 |

### 5.2 院内并发条件写协议（防迟到回包覆盖）
当工位快速连续切换饮片时，异步升级结果必须满足条件写校验：
- 每次识别会话携带全局唯一 `event_id`、工位单调递增 `view_version` 与服务端绝对截止时间戳 `deadline_ms`。
- 任何异步回写（如 VLM 复核结果）在更新前端或工位缓存前，必须原子校验：
  1. `current_event_id == result.event_id`；
  2. `current_view_version == result.view_version`；
  3. `now_ms <= deadline_ms`。
- 任一条件不满足则静默丢弃并计入 `stale_drop_count` 监控指标，绝不覆盖药师当前看到的饮片。

---

## 6. FastAPI 接口契约（v1）

所有接口统一前缀 `/v1`，返回 JSON 均包含 `request_id`、`schema_version`、`latency_ms`。

### 6.1 `POST /v1/identify`（首次鉴别）
- **请求**（`multipart/form-data` 或 JSON Base64）：
  - `images[]`：1–3 张饮片照片（必填）
  - `view_types[]`：对应视角标记（`MAIN` / `CLOSEUP` / `SECTION`，可选）
  - `user_traits`：可选补充性状 JSON（如已知气味、参照物尺寸）
  - `event_id` / `view_version` / `deadline_ms`：可选并发控制参数（院内模式必填）
- **响应（精简示例）**：
```json
{
  "request_id": "req_20261130_001",
  "session_id": "sess_9f8a12",
  "schema_version": "1.0",
  "decision_state": "NEED_SUPPLEMENT",
  "advisory_notice": "仅供辅助鉴别，不可替代专业药师签认及理化显微检验。",
  "candidates": [
    {
      "herb_id": "HERB_0012",
      "name_zh": "细辛",
      "part_category": "根及根茎类",
      "calibrated_score": 0.54,
      "evidence_breakdown": {"vision": 0.58, "traits": 0.51, "knowledge": 0.55, "user": 0.0},
      "nearest_standard_images": ["std/xixin_b01_03.jpg"]
    },
    {
      "herb_id": "HERB_0045",
      "name_zh": "徐长卿",
      "part_category": "根及根茎类",
      "calibrated_score": 0.39,
      "evidence_breakdown": {"vision": 0.41, "traits": 0.44, "knowledge": 0.40, "user": 0.0},
      "nearest_standard_images": ["std/xuchangqing_b02_01.jpg"]
    }
  ],
  "extracted_traits": { "...": "视觉可见性状 JSON" },
  "supplement_requests": [
    {
      "action_id": "ACT_RHIZOME_CLOSEUP",
      "type": "IMAGE_CAPTURE",
      "title": "根茎连接处特写",
      "reason": "用于区分细辛与徐长卿的根茎节间及根须着生方式",
      "expected_info_gain": 0.62
    },
    {
      "action_id": "ACT_ODOR_INPUT",
      "type": "TRAIT_QUESTION",
      "title": "补充气味/味道信息",
      "options": ["辛香浓烈、味辛辣麻舌", "香气类似丹皮酚(微辛凉)", "气微无明显辛麻", "无法判断"],
      "expected_info_gain": 0.81
    }
  ],
  "latency_ms": 640
}
```

### 6.2 `POST /v1/identify/{session_id}/supplement`（主动鉴别追问回传）
- **请求**：传入 `session_id`、补拍的 `images[]`（附 `action_id`）及/或用户勾选的 `user_traits`。
- **响应**：合并历史证据与新增证据后重算后验分数，返回更新后的 `decision_state`、`candidates`、证据变化明细及剩余追问（最多 2 轮，超时或仍胶着则自动转为 `REJECT_TO_PHARMACIST`）。

### 6.3 `POST /v1/feedback`（人工复核与难例回流）
- **请求**：`session_id`, `event_id`, `confirmed_herb_id`（或 `UNKNOWN_OOD`）, `reviewer_role`, `error_type`（`NONE` / `CONFUSED_PAIR` / `QUALITY_ISSUE` / `OOD`）, `notes`。
- **用途**：沉淀真实难例日志，为 Phase 4 的 R1（LightGBM 路由）训练与误放行审计提供数据源。

### 6.4 `GET /v1/health`
- 返回当前加载的模型版本（E/C/V）、FAISS 索引版本、知识库版本与 GPU 可用状态。
