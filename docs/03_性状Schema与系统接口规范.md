# HerbID 性状数据与系统接口规范

> 文件编号：HERBID-STD-003｜版本：2.1（征求意见稿）｜日期：2026-12-10

## 1 适用范围与约定

本文件描述当前服务接口和性状校验的基本边界，并提出未来接口治理要求。真实字段和行为以 `src/herbid/api/server.py`、`src/herbid/schemas/contracts.py` 和 `configs/traits_vocab.json` 为准。本文件中的示例不能代替机器可执行 JSON Schema。

## 2 性状数据

### 2.1 原则

性状分为 `visual_traits`、`conditional_traits` 以及代码兼容的 `non_visual_traits`。仅将图片确实可见的信息作为视觉证据；无法判定应使用约定的未知值或空值，不得从图片猜测气味、滋味和手感。尺度值须有可追溯参照及单位；没有有效校准时不应报告测量数值。受控词表以配置文件为准，变更须同时检查校验器、知识库、提示词和旧数据迁移。

### 2.2 示例

以下为结构示意，具体字段取值应以当前校验器和词表为准，并在实际模型输出时验证：

```json
{
  "schema_version": "1.0",
  "visual_traits": {
    "part_category": "unknown",
    "shape": "unknown",
    "surface_color": [],
    "surface_texture": [],
    "special_structures": []
  },
  "conditional_traits": {
    "cross_section_visible": false,
    "scale_calibrated": false,
    "diameter_mm": null,
    "length_mm": null
  },
  "non_visual_traits": {"odor": null, "taste": null, "texture_feel": null}
}
```

非视觉字段如果存在，应为空值；校验细节由 `validate_vlm_output` 决定。主链路 `extract_traits` 不要求 VLM 选药名；另有历史候选重排实验使用不同契约，不应混为一谈。输出符合结构不证明观察正确。

## 3 现行 HTTP 接口

服务基于 `http.server`，无认证、TLS、正式接口版本治理或完整输入验证，仅供本地演示。请求及输出应视为敏感数据，使用时限制访问。

| 方法与路径 | 输入 | 返回及注意事项 |
| --- | --- | --- |
| GET `/v1/health` | 无 | 状态、知识库统计（以 `book_monographs` 592 味为准）、模型包列表、配置的 VLM 名称；不验证 VLM 或推理。 |
| GET `/v1/kb/search` | `q`、`part_code`、`risk_level`、`page`、`page_size`、`all`、`dedup` | 当 `all=1&dedup=1` 时返回 `book_monographs` 全部 592 味统一编号条目（含 `YD-01-001`～`YD-06-048`、`alias_ids`、书中精简性状、炮制及 `atlas` 多图与条文）；常规分页 `page_size` 范围 1–1000。 |
| GET `/atlas-img/<文件名>` | URL 编码后的中文文件名（如 `人参饮片.jpg`） | 返回 `data/atlas_oxr/images/` 中按 `【...】` 命名的 1,076 张来源图或饮片图，支持 UTF-8 路径解码与 `no-cache` 实时刷新。 |
| GET `/review`、`/rename` | 无 | 本地人工图录核对台与左书右图对照命名工作台（配套 `/v1/review/list`、`/v1/rename/items`、`/v1/pdf/page`、`POST /v1/review/action`）。 |
| GET `/assets/<文件名>` | 静态资源名（`app.css`、`app.js`、`ginseng-plate.png`） | 返回前端样式、脚本与工笔本草插画资源。 |
| POST `/v1/identify` | JSON 单图请求 | 同步 JSON；通常返回候选、状态、原因、耗时及 VLM 相关字段。 |
| POST `/v1/identify_stream` | 同上 | `application/x-ndjson`；每行一个 JSON 事件，流内可能有错误事件。 |
| POST `/v1/feedback` | 任意 JSON 对象 | 附加时间写入 JSONL，返回 `status=saved`；不校验签名和身份。 |

识别字段：`image_b64` 为图片 Base64 或 data URL，`filename` 用于后缀，`dataset` 指定模型包前缀，`run_qc`、`use_vlm`、`force_vlm` 是布尔选项。调用方应发送真正的 JSON 布尔值，不应发送字符串 `"false"`，因为服务使用 Python `bool` 转换。模型名称应来自可信清单，服务未对所有输入完成生产级校验。

流事件可能包括 `l0_qc`、`l2_vision`、`triage`、`vlm_done`、`final` 和 `error`。`final` 的 `decision_state` 常见为 `RETAKE_IMAGE`、`AUTO_SUGGEST`、`REJECT_TO_PHARMACIST`；其他枚举虽在契约文件中出现，不代表网页完整实现。调用方须检查 `error` 和 `final`，不能仅依据 HTTP 200 判断完整成功；流式与同步输出字段并不完全相同。调用及示例见[本地部署与使用指南](06_本地部署与使用指南.md)。

## 4 尚未接入的设计

历史设计中的会话化 `/v1/identify/{session_id}/supplement`、主动追问以及并发条件写协议，当前服务未实现；`ConcurrencyToken` 类型存在不代表整个服务具备并发版本控制。不得在用户手册、验收材料或对外介绍中描述为已支持。

## 5 变更与兼容

修改请求字段、状态、模型输出结构、词表或知识库标识前，应登记变更原因、调用方、兼容风险和迁移方案，并增加正反例测试。版本号应覆盖源码、配置和语义，避免仅更新文档。正式接口需另行补齐身份鉴别、限额、请求大小、内容验证、错误规范、隐私和并发治理；本文件不构成这些能力已完成的声明。历史原文见[归档](历史归档/03_性状Schema与系统接口规范.md)。
