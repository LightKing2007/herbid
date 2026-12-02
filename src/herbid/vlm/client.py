"""L2/V On-demand VLM client: pure visual trait observer (primary) + legacy rerank mode."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

from herbid.schemas.contracts import ContractValidationResult, validate_vlm_output


@dataclass
class VLMCallResult:
    ok: bool
    payload: Optional[Dict[str, Any]]
    validation: Optional[ContractValidationResult]
    latency_ms: float
    fallback_reason: Optional[str] = None


def build_trait_only_prompt() -> str:
    """Pure visual observer prompt: VLM ONLY extracts objective visible traits, NEVER guesses herb name."""
    return (
        "你是中药饮片客观视觉性状观察员。你不负责猜药名，只需观察照片中的可见性状，输出一行合法 JSON（禁止 Markdown 与解释文字）。\n"
        "铁律：\n"
        "1. 严禁猜测药名，严禁输出置信度数字；non_visual_traits 的 odor/taste/texture_feel 必须全部为 null。\n"
        "2. visual_traits 必须严格从以下中文枚举选值（看不清填 \"unknown\"）：\n"
        "   - part_category(单选): 根及根茎类|全草类|果实种子类|皮类|叶类|花类|茎木类|菌藻树脂及其他|动物类|矿物类|unknown\n"
        "   - shape(单选): 圆形切片|斜切片|细长条状|不规则块状|颗粒/籽粒状|丝状|片叶状|花蕾/花朵状|段状|卷筒状|unknown\n"
        "   - cut_type(单选): 薄片|厚片|斜片|直片|段|块|丝|碎块/颗粒|原药材/整品|unknown\n"
        "   - surface_color(数组,1-2项): 灰黄色|灰棕色|黄白色|红棕色|暗褐色|灰绿色|紫黑色|金黄色|乳白色|黄绿色|unknown\n"
        "   - surface_texture(数组,1-2项): 纵向细纹|横向皮孔|网状皱纹|光滑|绒毛/毛茸|鳞片/节环|疣状突起|粗糙裂纹|unknown\n"
        "   - special_structures(数组,0-3项): 大量细长根须|芦头|油点/油室|绒毛/毛茸|节环|纵沟/棱线|硬刺|粉霜|花萼/花托|果柄|种脐|unknown\n"
        "请严格按此 JSON 输出："
        "{\"schema_version\":\"1.0\","
        "\"visual_traits\":{\"part_category\":\"果实种子类\",\"shape\":\"颗粒/籽粒状\",\"cut_type\":\"原药材/整品\","
        "\"surface_color\":[\"红棕色\"],\"surface_texture\":[\"网状皱纹\"],\"special_structures\":[\"种脐\"]},"
        "\"conditional_traits\":{\"cross_section_visible\":false,\"scale_calibrated\":false,\"diameter_mm\":null,\"length_mm\":null},"
        "\"non_visual_traits\":{\"odor\":null,\"taste\":null,\"texture_feel\":null}}"
    )


def build_strict_vlm_prompt(
    candidate_descriptions: Sequence[Dict[str, str]],
    reference_labels: Optional[Sequence[str]] = None,
) -> str:
    """Legacy candidate-rerank prompt (retained for A4 baseline comparison)."""
    cand_lines = [f"- {c['herb_id']}: {c['name_zh']} {c.get('hint', '')}".strip() for c in candidate_descriptions]
    ref_note = ""
    if reference_labels:
        ref_parts = [f"图{idx + 2}是【{lbl}】的标准参考图" for idx, lbl in enumerate(reference_labels)]
        ref_note = "图片说明：图1是待鉴别的药房实拍图；" + "；".join(ref_parts) + "。\n"
    return (
        "你是中药饮片视觉复核专家。请只输出一行合法 JSON（禁止 Markdown 与解释文字）。\n"
        + ref_note
        + "1. selected_herb_id 必须原样复制候选中的某一个 ID 或填 \"NONE\"；禁止输出置信度数字。\n"
        "2. non_visual_traits 的 odor/taste/texture_feel 必须全部为 null。\n"
        "候选清单：\n"
        + "\n".join(cand_lines)
        + "\n请输出 JSON：{\"schema_version\":\"1.0\",\"selected_herb_id\":\"...\","
        "\"visual_traits\":{\"part_category\":\"果实种子类\",\"shape\":\"颗粒/籽粒状\",\"surface_color\":[\"灰棕色\"],\"surface_texture\":[\"网状皱纹\"]},"
        "\"conditional_traits\":{\"cross_section_visible\":false,\"scale_calibrated\":false,\"diameter_mm\":null,\"length_mm\":null},"
        "\"non_visual_traits\":{\"odor\":null,\"taste\":null,\"texture_feel\":null}}"
    )


def _encode_jpeg_b64(image_path: Path, max_side: int = 512) -> str:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


class BaseVLMClient:
    def extract_traits(self, image_path: Optional[Path], timeout_ms: int = 30000) -> VLMCallResult:
        raise NotImplementedError

    def analyze(
        self,
        image_path: Optional[Path],
        candidate_descriptions: Sequence[Dict[str, str]],
        timeout_ms: int = 1700,
        reference_images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> VLMCallResult:
        raise NotImplementedError


class OpenAICompatibleVLMClient(BaseVLMClient):
    """Stdlib HTTP client for local Ollama / vLLM OpenAI-compatible vision endpoints."""

    def __init__(self, base_url: str, api_key: str, model: str = "qwen3.8:27b") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def _call_endpoint(self, content: List[Dict[str, Any]], max_tokens: int, timeout_ms: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "think": False,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": content}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=max(0.5, timeout_ms / 1000.0)) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            text = raw["choices"][0]["message"]["content"].strip()
            if "</think>" in text:
                text = text.split("</think>", 1)[1].strip()
            if text.startswith("```"):
                text = text.strip("`").lstrip("json").strip()
            return json.loads(text), None
        except Exception as exc:
            return None, f"VLM_REQUEST_OR_PARSE_ERROR: {type(exc).__name__}: {exc}"

    def extract_traits(self, image_path: Optional[Path], timeout_ms: int = 30000) -> VLMCallResult:
        t0 = time.perf_counter()
        content: List[Dict[str, Any]] = [{"type": "text", "text": build_trait_only_prompt()}]
        if image_path is not None and Path(image_path).is_file():
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(Path(image_path), 512)}"}})

        payload, err = self._call_endpoint(content, max_tokens=320, timeout_ms=timeout_ms)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if err or payload is None:
            return VLMCallResult(False, None, None, latency, err)
        val = validate_vlm_output(payload, require_selected_herb=False)
        if not val.valid:
            return VLMCallResult(False, payload, val, latency, f"VLM_CONTRACT_VIOLATION: {'; '.join(val.errors)}")
        return VLMCallResult(True, payload, val, latency)

    def analyze(
        self,
        image_path: Optional[Path],
        candidate_descriptions: Sequence[Dict[str, str]],
        timeout_ms: int = 1700,
        reference_images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> VLMCallResult:
        t0 = time.perf_counter()
        allowed_ids = [c["herb_id"] for c in candidate_descriptions]
        valid_refs = [r for r in (reference_images or []) if r.get("path") and Path(r["path"]).is_file()]
        ref_labels = [str(r["label"]) for r in valid_refs] if valid_refs else None
        prompt = build_strict_vlm_prompt(candidate_descriptions, reference_labels=ref_labels)

        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if image_path is not None and Path(image_path).is_file():
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(Path(image_path), 512)}"}})
        for ref in valid_refs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(Path(ref['path']), 384)}"}})

        payload, err = self._call_endpoint(content, max_tokens=512, timeout_ms=timeout_ms)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if err or payload is None:
            return VLMCallResult(False, None, None, latency, err)
        val = validate_vlm_output(payload, allowed_candidate_ids=allowed_ids, require_selected_herb=True)
        if not val.valid:
            return VLMCallResult(False, payload, val, latency, f"VLM_CONTRACT_VIOLATION: {'; '.join(val.errors)}")
        return VLMCallResult(True, payload, val, latency)


class MockVLMClient(BaseVLMClient):
    """Deterministic local client for offline testing and contract verification."""

    def __init__(self, preset_payload: Optional[Dict[str, Any]] = None, simulate_timeout: bool = False) -> None:
        self.preset_payload = preset_payload
        self.simulate_timeout = simulate_timeout

    def extract_traits(self, image_path: Optional[Path], timeout_ms: int = 15000) -> VLMCallResult:
        t0 = time.perf_counter()
        if self.simulate_timeout:
            return VLMCallResult(False, None, None, float(timeout_ms + 50), "VLM_TIMEOUT_CIRCUIT_BREAKER")
        payload = self.preset_payload or {
            "schema_version": "1.0",
            "visual_traits": {
                "part_category": "果实种子类",
                "shape": "颗粒/籽粒状",
                "cut_type": "原药材/整品",
                "surface_color": ["红棕色"],
                "surface_texture": ["网状皱纹"],
                "special_structures": ["种脐"],
            },
            "conditional_traits": {
                "cross_section_visible": False,
                "scale_calibrated": False,
                "diameter_mm": None,
                "length_mm": None,
            },
            "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
        }
        val = validate_vlm_output(payload, require_selected_herb=False)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        return VLMCallResult(val.valid, payload, val, latency, None if val.valid else "; ".join(val.errors))

    def analyze(
        self,
        image_path: Optional[Path],
        candidate_descriptions: Sequence[Dict[str, str]],
        timeout_ms: int = 1700,
        reference_images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> VLMCallResult:
        t0 = time.perf_counter()
        if self.simulate_timeout:
            return VLMCallResult(False, None, None, float(timeout_ms + 50), "VLM_TIMEOUT_CIRCUIT_BREAKER")
        allowed_ids = [c["herb_id"] for c in candidate_descriptions]
        payload = self.preset_payload or {
            "schema_version": "1.0",
            "selected_herb_id": allowed_ids[0] if allowed_ids else "NONE",
            "visual_traits": {
                "part_category": "根及根茎类",
                "shape": "细长条状",
                "surface_color": ["灰黄色", "灰棕色"],
                "surface_texture": ["纵向细纹"],
                "special_structures": ["大量细长根须"],
                "rhizome_structure": "unknown",
            },
            "conditional_traits": {
                "cross_section_visible": True,
                "cross_section_color": "黄白色",
                "cross_section_pattern": "unknown",
                "scale_calibrated": False,
                "diameter_mm": None,
                "length_mm": None,
            },
            "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
        }
        val = validate_vlm_output(payload, allowed_candidate_ids=allowed_ids, require_selected_herb=True)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if not val.valid:
            return VLMCallResult(False, payload, val, latency, f"VLM_CONTRACT_VIOLATION: {'; '.join(val.errors)}")
        return VLMCallResult(True, payload, val, latency)
