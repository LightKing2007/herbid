"""L2/V On-demand VLM client: pure visual trait observer + Top-2 Differential Triptych Verification."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont, ImageOps

from herbid.schemas.contracts import ContractValidationResult, validate_vlm_output

_TRAIT_KEY_ZH: Dict[str, str] = {
    "part_category": "药用部位",
    "shape": "外形轮廓",
    "cut_type": "切制规格",
    "surface_color": "表面色泽",
    "surface_texture": "表面纹理",
    "special_structures": "特殊标志结构",
    "rhizome_structure": "根茎形态",
    "cross_section_color": "断面色泽",
    "cross_section_pattern": "断面特征纹路",
}


@dataclass
class VLMCallResult:
    ok: bool
    payload: Optional[Dict[str, Any]]
    validation: Optional[ContractValidationResult]
    latency_ms: float
    fallback_reason: Optional[str] = None
    mode: str = "trait_only"  # trait_only | differential_triptych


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


def build_differential_vlm_prompt(
    diff_traits: Sequence[str],
    cand_a_traits: Optional[Dict[str, List[str]]] = None,
    cand_b_traits: Optional[Dict[str, List[str]]] = None,
) -> str:
    """Differential visual comparison prompt over an anonymous 3-panel triptych (Query | Ref A | Ref B)."""
    focus_lines = []
    for key in diff_traits[:4]:
        zh = _TRAIT_KEY_ZH.get(key, key)
        va = "、".join((cand_a_traits or {}).get(key, [])) or "见图2"
        vb = "、".join((cand_b_traits or {}).get(key, [])) or "见图3"
        focus_lines.append(f"   - {zh}({key})：参考A特征[{va}] vs 参考B特征[{vb}]")
    focus_block = "\n".join(focus_lines) if focus_lines else "   - 请重点比较表面色泽、表面纹理、外形轮廓与断面特征"

    return (
        "你是中药饮片客观视觉对照核验员。请观察这张三联对照图：\n"
        "  · 左图（图1）：待检饮片实拍样本\n"
        "  · 中图（图2）：匿名参考样本 A\n"
        "  · 右图（图3）：匿名参考样本 B\n"
        "你的任务：仅依据肉眼可见的客观外观，一方面描述图1的视觉性状，另一方面判断图1在以下重点差异维度上更接近图2（A）还是图3（B）。\n"
        "重点核对差异维度：\n"
        f"{focus_block}\n"
        "铁律：\n"
        "1. 严禁猜测药名，严禁输出概率/置信度数字；non_visual_traits 必须全为 null；visual_rationale 严禁提及气味、滋味、手感等不可见属性。\n"
        "2. closer_reference 只能取 \"A\"、\"B\" 或 \"UNCERTAIN\"（若光照/角度不足以区分，请诚实填 \"UNCERTAIN\"）。\n"
        "3. visual_traits 严格使用受控中文枚举（看不清填 \"unknown\"）：\n"
        "   - part_category: 根及根茎类|全草类|果实种子类|皮类|叶类|花类|茎木类|菌藻树脂及其他|动物类|矿物类|unknown\n"
        "   - shape: 圆形切片|斜切片|细长条状|不规则块状|颗粒/籽粒状|丝状|片叶状|花蕾/花朵状|段状|卷筒状|unknown\n"
        "   - cut_type: 薄片|厚片|斜片|直片|段|块|丝|碎块/颗粒|原药材/整品|unknown\n"
        "   - surface_color(1-2项): 灰黄色|灰棕色|黄白色|红棕色|暗褐色|灰绿色|紫黑色|金黄色|乳白色|黄绿色|unknown\n"
        "   - surface_texture(1-2项): 纵向细纹|横向皮孔|网状皱纹|光滑|绒毛/毛茸|鳞片/节环|疣状突起|粗糙裂纹|unknown\n"
        "   - special_structures(0-3项): 大量细长根须|芦头|油点/油室|绒毛/毛茸|节环|纵沟/棱线|硬刺|粉霜|花萼/花托|果柄|种脐|unknown\n"
        "只输出一行合法 JSON（禁止 Markdown）："
        "{\"schema_version\":\"2.0\","
        "\"visual_traits\":{\"part_category\":\"根及根茎类\",\"shape\":\"圆形切片\",\"cut_type\":\"薄片\","
        "\"surface_color\":[\"黄白色\"],\"surface_texture\":[\"纵向细纹\"],\"special_structures\":[\"unknown\"]},"
        "\"conditional_traits\":{\"cross_section_visible\":true,\"cross_section_color\":\"黄白色\",\"cross_section_pattern\":\"木质放射纹\",\"scale_calibrated\":false,\"diameter_mm\":null,\"length_mm\":null},"
        "\"non_visual_traits\":{\"odor\":null,\"taste\":null,\"texture_feel\":null},"
        "\"differential_comparison\":{\"closer_reference\":\"A\",\"matched_diff_traits\":[\"surface_color\"],\"visual_rationale\":\"图1断面放射纹与浅黄白色切面更接近图2参考样本A\"}}"
    )


def _open_rgb(image_input: Union[Path, Image.Image]) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return ImageOps.exif_transpose(image_input).convert("RGB")
    with Image.open(image_input) as im:
        return ImageOps.exif_transpose(im).convert("RGB").copy()


def compose_triptych(
    query_img: Union[Path, Image.Image],
    ref_a_img: Union[Path, Image.Image],
    ref_b_img: Union[Path, Image.Image],
    tile_size: int = 384,
) -> Image.Image:
    """Compose an anonymous labeled horizontal 3-panel triptych: [Query | Ref A | Ref B]."""
    header_h = 36
    gap = 8
    total_w = tile_size * 3 + gap * 2
    total_h = header_h + tile_size
    canvas = Image.new("RGB", (total_w, total_h), (24, 28, 34))
    draw = ImageDraw.Draw(canvas)

    font = None
    for fp in ("/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"):
        if Path(fp).is_file():
            try:
                font = ImageFont.truetype(fp, 18)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    panels = [
        ("图1 · 待检样本 (Query)", query_img, (44, 80, 112)),
        ("图2 · 参考样本 A", ref_a_img, (45, 116, 116)),
        ("图3 · 参考样本 B", ref_b_img, (150, 86, 52)),
    ]
    for idx, (title, src, bar_col) in enumerate(panels):
        x0 = idx * (tile_size + gap)
        draw.rectangle([x0, 0, x0 + tile_size, header_h], fill=bar_col)
        draw.text((x0 + 12, 8), title, fill=(255, 255, 255), font=font)
        im = _open_rgb(src)
        im = ImageOps.contain(im, (tile_size, tile_size), Image.Resampling.BILINEAR)
        tile_bg = Image.new("RGB", (tile_size, tile_size), (242, 244, 247))
        ox = (tile_size - im.width) // 2
        oy = (tile_size - im.height) // 2
        tile_bg.paste(im, (ox, oy))
        canvas.paste(tile_bg, (x0, header_h))
    return canvas


def _encode_jpeg_b64(image_input: Union[Path, Image.Image], max_side: int = 512) -> str:
    rgb = _open_rgb(image_input)
    w, h = rgb.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class BaseVLMClient:
    def extract_traits(self, image_path: Optional[Union[Path, Image.Image]], timeout_ms: int = 30000) -> VLMCallResult:
        raise NotImplementedError

    def verify_differential(
        self,
        query_image: Union[Path, Image.Image],
        ref_a_image: Union[Path, Image.Image],
        ref_b_image: Union[Path, Image.Image],
        diff_traits: Sequence[str],
        cand_a_traits: Optional[Dict[str, List[str]]] = None,
        cand_b_traits: Optional[Dict[str, List[str]]] = None,
        timeout_ms: int = 45000,
    ) -> VLMCallResult:
        # Default fallback for custom subclasses: run single-image trait extraction
        return self.extract_traits(query_image, timeout_ms=timeout_ms)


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
                text = text.strip("`").strip()
                if text.lower().startswith("json"):
                    text = text[4:].strip()
            return json.loads(text), None
        except Exception as exc:
            return None, f"VLM_REQUEST_OR_PARSE_ERROR: {type(exc).__name__}: {exc}"

    def extract_traits(self, image_path: Optional[Union[Path, Image.Image]], timeout_ms: int = 30000) -> VLMCallResult:
        t0 = time.perf_counter()
        content: List[Dict[str, Any]] = [{"type": "text", "text": build_trait_only_prompt()}]
        if isinstance(image_path, Image.Image):
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(image_path, 512)}"}})
        elif image_path is not None and Path(image_path).is_file():
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(Path(image_path), 512)}"}})

        payload, err = self._call_endpoint(content, max_tokens=320, timeout_ms=timeout_ms)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if err or payload is None:
            return VLMCallResult(False, None, None, latency, err, mode="trait_only")
        val = validate_vlm_output(payload, require_selected_herb=False)
        if not val.valid:
            return VLMCallResult(False, payload, val, latency, f"VLM_CONTRACT_VIOLATION: {'; '.join(val.errors)}", mode="trait_only")
        return VLMCallResult(True, payload, val, latency, mode="trait_only")

    def verify_differential(
        self,
        query_image: Union[Path, Image.Image],
        ref_a_image: Union[Path, Image.Image],
        ref_b_image: Union[Path, Image.Image],
        diff_traits: Sequence[str],
        cand_a_traits: Optional[Dict[str, List[str]]] = None,
        cand_b_traits: Optional[Dict[str, List[str]]] = None,
        timeout_ms: int = 45000,
    ) -> VLMCallResult:
        t0 = time.perf_counter()
        triptych = compose_triptych(query_image, ref_a_image, ref_b_image, tile_size=384)
        prompt = build_differential_vlm_prompt(diff_traits, cand_a_traits, cand_b_traits)
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode_jpeg_b64(triptych, 1168)}"}},
        ]
        payload, err = self._call_endpoint(content, max_tokens=420, timeout_ms=timeout_ms)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if err or payload is None:
            return VLMCallResult(False, None, None, latency, err, mode="differential_triptych")
        val = validate_vlm_output(payload, require_selected_herb=False)
        if not val.valid:
            return VLMCallResult(False, payload, val, latency, f"VLM_CONTRACT_VIOLATION: {'; '.join(val.errors)}", mode="differential_triptych")
        return VLMCallResult(True, payload, val, latency, mode="differential_triptych")


class MockVLMClient(BaseVLMClient):
    """Deterministic local client for offline testing and contract verification."""

    def __init__(self, preset_payload: Optional[Dict[str, Any]] = None, simulate_timeout: bool = False) -> None:
        self.preset_payload = preset_payload
        self.simulate_timeout = simulate_timeout

    def extract_traits(self, image_path: Optional[Union[Path, Image.Image]], timeout_ms: int = 15000) -> VLMCallResult:
        t0 = time.perf_counter()
        if self.simulate_timeout:
            return VLMCallResult(False, None, None, float(timeout_ms + 50), "VLM_TIMEOUT_CIRCUIT_BREAKER", mode="trait_only")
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
        return VLMCallResult(val.valid, payload, val, latency, None if val.valid else "; ".join(val.errors), mode="trait_only")

    def verify_differential(
        self,
        query_image: Union[Path, Image.Image],
        ref_a_image: Union[Path, Image.Image],
        ref_b_image: Union[Path, Image.Image],
        diff_traits: Sequence[str],
        cand_a_traits: Optional[Dict[str, List[str]]] = None,
        cand_b_traits: Optional[Dict[str, List[str]]] = None,
        timeout_ms: int = 15000,
    ) -> VLMCallResult:
        t0 = time.perf_counter()
        if self.simulate_timeout:
            return VLMCallResult(False, None, None, float(timeout_ms + 50), "VLM_TIMEOUT_CIRCUIT_BREAKER", mode="differential_triptych")
        # Exercise real triptych composition in offline tests too
        _ = compose_triptych(query_image, ref_a_image, ref_b_image, tile_size=128)
        payload = self.preset_payload or {
            "schema_version": "2.0",
            "visual_traits": {
                "part_category": "根及根茎类",
                "shape": "细长条状",
                "surface_color": ["灰黄色"],
                "surface_texture": ["纵向细纹"],
                "special_structures": ["大量细长根须"],
            },
            "conditional_traits": {
                "cross_section_visible": False,
                "scale_calibrated": False,
                "diameter_mm": None,
                "length_mm": None,
            },
            "non_visual_traits": {"odor": None, "taste": None, "texture_feel": None},
            "differential_comparison": {
                "closer_reference": "B",
                "matched_diff_traits": list(diff_traits[:2]),
                "visual_rationale": "图1可见明显细长根须与灰黄色表面，外观更接近图3参考样本B",
            },
        }
        val = validate_vlm_output(payload, require_selected_herb=False)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        return VLMCallResult(val.valid, payload, val, latency, None if val.valid else "; ".join(val.errors), mode="differential_triptych")
