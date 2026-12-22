"""HerbID 本地单图演示服务（单文件零依赖版，对接 src/herbid/api/static/index.html）"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image, ImageOps

from herbid.config import PROJECT_ROOT
from herbid.decision.fusion import R0FusionEngine, VisionCandidate
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.knowledge.unified import search_catalog
from herbid.vision.bundle_io import discover_safe_bundles, resolve_bundle_path
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier
from herbid.vlm.client import OpenAICompatibleVLMClient

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DATASET_KEY = "herbid_v5.2_dinov3b_320_439cls"


def _decode_b64_image(body: Dict[str, Any]) -> Image.Image:
    b64 = str(body.get("image_b64", ""))
    if "," in b64 and b64.startswith("data:"):
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as im:
        return ImageOps.exif_transpose(im).convert("RGB").copy()


def _thumb_data_url(path: Path, max_side: int = 240) -> Optional[str]:
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


class HerbIDService:
    def __init__(self, vlm_url: str, vlm_model: str, vlm_key: str = "ollama") -> None:
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.vlm_key = vlm_key
        self.kb_path = PROJECT_ROOT / "data" / "herbid_kb.sqlite3"
        self.atlas_img_dir = PROJECT_ROOT / "data" / "atlas" / "images"
        self.feedback_log = PROJECT_ROOT / "experiments" / "feedback_log.jsonl"
        self._idents: Dict[str, SingleImageHerbIdentifier] = {}
        self._kb_lock = threading.Lock()
        self._kb: Optional[PharmacopoeiaKB] = None
        self._kb_mtime: float = -1.0

        kb = self._get_kb()
        if kb.conn.execute("SELECT COUNT(*) FROM herbs").fetchone()[0] == 0:
            kb.seed_all()

    def _get_kb(self) -> PharmacopoeiaKB:
        mtime = self.kb_path.stat().st_mtime if self.kb_path.is_file() else -1.0
        with self._kb_lock:
            if self._kb is None or mtime != self._kb_mtime:
                if self._kb is not None:
                    try:
                        self._kb.close()
                    except Exception:
                        pass
                self._kb = PharmacopoeiaKB(self.kb_path)
                self._kb_mtime = mtime
            return self._kb

    def list_bundles(self) -> List[Dict[str, Any]]:
        items = [
            {k: v for k, v in item.items() if k != "path"}
            for item in discover_safe_bundles(DEFAULT_BUNDLE_DIR)
        ]
        # 默认主力模型置顶，其余按版本号倒序（v5.2 > v5.1 > v5.0 > v4.0）
        items = [x for x in items if x["dataset"] == DEFAULT_DATASET_KEY] + sorted(
            [x for x in items if x["dataset"] != DEFAULT_DATASET_KEY],
            key=lambda x: x["dataset"],
            reverse=True,
        )
        return items

    def _get_ident(self, dataset: str) -> SingleImageHerbIdentifier:
        if dataset not in self._idents:
            p = resolve_bundle_path(DEFAULT_BUNDLE_DIR / dataset)
            if not p.is_dir() and not p.is_file():
                p_legacy = DEFAULT_BUNDLE_DIR / f"{dataset}.pkl"
                if p_legacy.is_file():
                    p = p_legacy
                else:
                    raise FileNotFoundError(f"未找到模型包：{dataset}")
            self._idents[dataset] = SingleImageHerbIdentifier(p)
        return self._idents[dataset]

    def health(self) -> Dict[str, Any]:
        kb = self._get_kb()
        c = kb.conn.cursor()
        total_herbs, toxic_herbs, atlas_with_img, articles = c.execute(
            """SELECT count(*), sum(risk_level='TOXIC'),
               sum(plate_img IS NOT NULL OR decoction_img IS NOT NULL
                   OR json_extract(provenance_json,'$.diagram') IS NOT NULL), sum(has_monograph)
               FROM herb_catalog"""
        ).fetchone()
        stats = {
            "total_herbs": total_herbs,
            "total_specs": c.execute("SELECT count(*) FROM herbs").fetchone()[0],
            "monographs": articles,
            "total_traits": c.execute("SELECT COUNT(*) FROM herb_traits").fetchone()[0],
            "total_confusable_pairs": c.execute("SELECT COUNT(*) FROM confusable_pairs").fetchone()[0],
            "toxic_herbs": toxic_herbs,
            "atlas_with_images": atlas_with_img,
        }
        return {
            "status": "ok",
            "schema_standard": "HerbID-HB v3",
            "kb_stats": stats,
            "available_datasets": self.list_bundles(),
            "vlm_model": self.vlm_model,
        }

    def search_kb(
        self,
        q: str = "",
        part_code: str = "",
        risk_level: str = "",
        page: int = 1,
        page_size: int = 60,
        show_all: bool = False,
        dedup: bool = False,
    ) -> Dict[str, Any]:
        kb = self._get_kb()
        return search_catalog(kb.conn, self.kb_path.stat().st_mtime_ns, q, part_code,
                              risk_level, page, page_size, show_all, dedup)

    def _build_candidates_and_refs(
        self,
        ident: SingleImageHerbIdentifier,
        vpred: Any,
        kb: PharmacopoeiaKB,
        include_refs: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[VisionCandidate], List[Dict[str, Any]]]:
        vis_cands_ui: List[Dict[str, Any]] = []
        vcands: List[VisionCandidate] = []
        for c in vpred.candidates:
            h = kb.get_herb_by_latin_or_name(c["name"])
            hid = h.herb_id if h else c["name"]
            nzh = h.name_zh if h else c["name"]
            vis_cands_ui.append({
                "herb_id": hid, "name_zh": nzh,
                "fused_prob": c["fused_prob"],
                "classifier_prob": c["classifier_prob"],
                "retrieval_prob": c["retrieval_prob"],
            })
            vcands.append(VisionCandidate(
                herb_id=hid, name_zh=nzh,
                vision_prob=float(c["classifier_prob"]),
                retrieval_sim=float(c["retrieval_prob"]),
                min_cosine_dist=float(vpred.min_cosine_dist),
                fused_vision_prob=float(c["fused_prob"]),
            ))
        refs: List[Dict[str, Any]] = []
        if include_refs:
            for ref in vpred.nearest_references[:3]:
                h_ref = kb.get_herb_by_latin_or_name(ref["label"])
                refs.append({
                    "label": h_ref.name_zh if h_ref else ref["label"],
                    "similarity": ref["similarity"],
                    "thumbnail": _thumb_data_url(ident.dataset_root / ref["rel_path"]),
                })
        return vis_cands_ui, vcands, refs

    @staticmethod
    def _format_final_candidates(dec: Any, vcands: List[VisionCandidate]) -> List[Dict[str, Any]]:
        vc_map = {c.herb_id: c for c in vcands}
        return [
            {
                "herb_id": r.herb_id, "name_zh": r.name_zh, "part_category": r.part_category,
                "fused_score": r.fused_score,
                "vision_prob": vc_map[r.herb_id].vision_prob if r.herb_id in vc_map else 0.0,
                "retrieval_prob": vc_map[r.herb_id].retrieval_sim if r.herb_id in vc_map else 0.0,
                "evidence_breakdown": r.evidence_breakdown,
                "conflicts": r.conflicts, "risk_level": r.risk_level,
            }
            for r in dec.candidates
        ]

    def _resolve_candidate_ref_image(
        self,
        ident: SingleImageHerbIdentifier,
        vc: VisionCandidate,
        raw_label: str,
        vpred: Any,
        kb: PharmacopoeiaKB,
    ) -> Optional[Path]:
        # 1. Prefer official 6-volume pharmacopoeia decoction/plate image
        atlas_ref = kb.get_atlas_ref_image(vc.herb_id, self.atlas_img_dir)
        if atlas_ref is not None and atlas_ref.is_file():
            return atlas_ref
        # 2. Fallback: matching top nearest reference already retrieved
        for ref in getattr(vpred, "nearest_references", []) or []:
            if ref.get("label") == raw_label:
                p = ident.dataset_root / ref["rel_path"]
                if p.is_file():
                    return p
        # 3. Fallback: first valid training-bank image of this class
        label_to_idx = {lbl: i for i, lbl in enumerate(ident.labels)}
        cls_idx = label_to_idx.get(raw_label)
        if cls_idx is None:
            cls_idx = label_to_idx.get(vc.name_zh)
        if cls_idx is not None:
            hits = np.flatnonzero(ident.train_y == cls_idx)
            for idx in hits[:10]:
                p = ident.dataset_root / ident.train_paths[int(idx)]
                if p.is_file():
                    return p
        return None

    def _resolve_top2_ref_images(
        self,
        ident: SingleImageHerbIdentifier,
        vcands: List[VisionCandidate],
        vpred: Any,
        kb: PharmacopoeiaKB,
    ) -> Optional[Tuple[Path, Path]]:
        if len(vcands) < 2:
            return None
        raw_a = vpred.candidates[0]["name"] if len(vpred.candidates) >= 1 else vcands[0].name_zh
        raw_b = vpred.candidates[1]["name"] if len(vpred.candidates) >= 2 else vcands[1].name_zh
        ref_a = self._resolve_candidate_ref_image(ident, vcands[0], raw_a, vpred, kb)
        ref_b = self._resolve_candidate_ref_image(ident, vcands[1], raw_b, vpred, kb)
        if ref_a is not None and ref_b is not None:
            return (ref_a, ref_b)
        return None

    def identify(self, body: Dict[str, Any]) -> Dict[str, Any]:
        img = _decode_b64_image(body)
        t0 = time.perf_counter()
        ds = str(body.get("dataset") or DEFAULT_DATASET_KEY)
        ident = self._get_ident(ds)
        vpred = ident.predict(img, top_k=5)
        kb = self._get_kb()
        _, vcands, refs = self._build_candidates_and_refs(ident, vpred, kb, include_refs=bool(body.get("include_refs", True)))

        use_vlm = bool(body.get("use_vlm", True))
        vlm = OpenAICompatibleVLMClient(self.vlm_url, self.vlm_key, self.vlm_model) if (use_vlm and self.vlm_url) else None
        top2_refs = self._resolve_top2_ref_images(ident, vcands, vpred, kb) if vlm is not None else None
        engine = R0FusionEngine(
            kb=kb, vlm_client=vlm, high_conf_min=0.80, margin_min=0.45,
            fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
            fast_path_margin_min=ident.thresholds["l4_margin_min"],
        )
        dec = engine.decide(
            vcands,
            image_path=img,
            force_vlm=bool(body.get("force_vlm", False)),
            top2_ref_images=top2_refs,
        )
        return {
            "dataset": ds, "route": dec.route, "decision_state": dec.decision_state.value,
            "reason": dec.reason, "vlm_called": dec.vlm_called,
            "vlm_fallback_reason": dec.vlm_fallback_reason,
            "extracted_traits": dec.extracted_traits,
            "min_cosine_dist": vpred.min_cosine_dist,
            "candidates": self._format_final_candidates(dec, vcands),
            "nearest_references": refs,
            "vision_latency_ms": vpred.latency_ms,
            "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def identify_stream(self, body: Dict[str, Any], emit) -> None:
        """Stream step-by-step NDJSON events so the frontend updates live at every layer."""
        img = _decode_b64_image(body)
        t_all = time.perf_counter()
        ds = str(body.get("dataset") or DEFAULT_DATASET_KEY)
        ident = self._get_ident(ds)

        # Step 1: L1/L2 Vision (DINOv3 dual-view + retrieval) -> emit Top-5 immediately!
        vpred = ident.predict(img, top_k=5)
        kb = self._get_kb()
        vis_cands_ui, vcands, refs = self._build_candidates_and_refs(ident, vpred, kb, include_refs=True)
        emit({
            "event": "l2_vision",
            "candidates": vis_cands_ui,
            "nearest_references": refs,
            "min_cosine_dist": vpred.min_cosine_dist,
            "ms": vpred.latency_ms,
        })

        # Step 2: Hospital-triage Fast Path vs Slow Path check
        use_vlm = bool(body.get("use_vlm", True))
        force_vlm = bool(body.get("force_vlm", False))
        top1_v = vis_cands_ui[0]["fused_prob"] if vis_cands_ui else 0.0
        top2_v = vis_cands_ui[1]["fused_prob"] if len(vis_cands_ui) > 1 else 0.0
        margin = top1_v - top2_v
        top1_info = kb.get_herb(vcands[0].herb_id) if vcands else None
        is_conf = kb.has_confusable_pair([c.herb_id for c in vcands[:3]])
        is_toxic = bool(top1_info and top1_info.risk_level == "TOXIC")

        can_fast = (
            not force_vlm and not is_toxic and not is_conf
            and top1_v >= ident.thresholds["l4_high_conf_min"]
            and margin >= ident.thresholds["l4_margin_min"]
        )
        need_vlm = (not can_fast) and (not is_toxic) and use_vlm and bool(self.vlm_url)
        triage_reasons = []
        if force_vlm: triage_reasons.append("已开启强制VLM演示")
        if is_toxic: triage_reasons.append("毒性饮片强制拦截")
        if is_conf: triage_reasons.append("命中药典易混对")
        if top1_v < ident.thresholds["l4_high_conf_min"]: triage_reasons.append(f"视觉置信度({top1_v:.2f})低于快通道线({ident.thresholds['l4_high_conf_min']:.2f})")
        if margin < ident.thresholds["l4_margin_min"]: triage_reasons.append(f"前两名分差({margin:.2f})小于快通道线({ident.thresholds['l4_margin_min']:.2f})")
        emit({
            "event": "triage",
            "need_vlm": need_vlm,
            "reason": "；".join(triage_reasons) if triage_reasons else "高置信且宽分差、非易混、非毒性",
        })

        # Step 3: On-demand VLM (Top-2 Differential Triptych when both refs exist, else pure-trait)
        pre_traits = None
        if need_vlm:
            t_vlm = time.perf_counter()
            vlm_cli = OpenAICompatibleVLMClient(self.vlm_url, self.vlm_key, self.vlm_model)
            top2_refs = self._resolve_top2_ref_images(ident, vcands, vpred, kb)
            if top2_refs is not None and len(vcands) >= 2:
                diff_traits = kb.get_pair_diff_traits(vcands[0].herb_id, vcands[1].herb_id)
                ta = {r.trait_key: r.expected_values for r in kb.get_traits(vcands[0].herb_id)}
                tb = {r.trait_key: r.expected_values for r in kb.get_traits(vcands[1].herb_id)}
                vres = vlm_cli.verify_differential(
                    query_image=img,
                    ref_a_image=top2_refs[0],
                    ref_b_image=top2_refs[1],
                    diff_traits=diff_traits,
                    cand_a_traits=ta,
                    cand_b_traits=tb,
                    timeout_ms=45000,
                )
            else:
                vres = vlm_cli.extract_traits(img, timeout_ms=45000)
            vlm_ms = round((time.perf_counter() - t_vlm) * 1000.0, 1)
            if vres.ok and vres.payload is not None:
                pre_traits = vres.payload
            emit({
                "event": "vlm_done",
                "ok": vres.ok,
                "mode": vres.mode,
                "extracted_traits": vres.payload,
                "fallback_reason": vres.fallback_reason,
                "ms": vlm_ms,
            })

        # Step 4: L3 KB + L4 Decision Fusion
        engine = R0FusionEngine(
            kb=kb, vlm_client=None, high_conf_min=0.80, margin_min=0.45,
            fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
            fast_path_margin_min=ident.thresholds["l4_margin_min"],
        )
        dec = engine.decide(vcands, image_path=img, force_vlm=force_vlm, pre_extracted_traits=pre_traits)
        emit({
            "event": "final",
            "dataset": ds,
            "route": dec.route,
            "decision_state": dec.decision_state.value,
            "reason": dec.reason,
            "vlm_called": need_vlm,
            "extracted_traits": pre_traits,
            "candidates": self._format_final_candidates(dec, vcands),
            "nearest_references": refs,
            "vision_latency_ms": vpred.latency_ms,
            "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
        })

    def feedback(self, body: Dict[str, Any]) -> Dict[str, Any]:
        entry = {"timestamp": datetime.datetime.now().isoformat(), **body}
        self.feedback_log.parent.mkdir(parents=True, exist_ok=True)
        with self.feedback_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return {"status": "saved"}


def make_handler(svc: HerbIDService):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            p = urlparse(self.path)
            if p.path in {"/", "/index.html"}:
                raw = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p.path.startswith("/assets/"):
                rel = p.path[len("/assets/"):]
                assets_dir = (STATIC_DIR / "assets").resolve()
                target = (assets_dir / rel).resolve()
                if assets_dir not in target.parents or not target.is_file():
                    self._json(404, {"error": "Asset not found"})
                    return
                ext = target.suffix.lower()
                ctype = {
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                    ".svg": "image/svg+xml",
                    ".css": "text/css; charset=utf-8",
                    ".js": "application/javascript; charset=utf-8",
                }.get(ext, "application/octet-stream")
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p.path.startswith("/atlas-img/"):
                rel = unquote(p.path[len("/atlas-img/"):])
                img_dir = svc.atlas_img_dir.resolve()
                target = (img_dir / rel).resolve()
                if img_dir not in target.parents or not target.is_file():
                    self._json(404, {"error": "Atlas image not found"})
                    return
                ext = target.suffix.lower()
                ctype = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}.get(ext, "application/octet-stream")
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p.path == "/v1/health":
                self._json(200, {**svc.health(), "vlm_enabled": bool(svc.vlm_url)})
            elif p.path == "/v1/kb/search":
                qs = parse_qs(p.query)
                show_all = qs.get("all", ["0"])[0] in {"1", "true", "yes"}
                dedup = qs.get("dedup", ["0"])[0] in {"1", "true", "yes"}
                page = int(qs.get("page", ["1"])[0])
                page_size = int(qs.get("page_size", qs.get("limit", ["60"]))[0])
                self._json(
                    200,
                    svc.search_kb(
                        q=qs.get("q", [""])[0],
                        part_code=qs.get("part_code", [""])[0],
                        risk_level=qs.get("risk_level", [""])[0],
                        page=page,
                        page_size=page_size,
                        show_all=show_all,
                        dedup=dedup,
                    ),
                )
            else:
                self._json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            p = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if p.path == "/v1/identify_stream":
                    # 先确认模型包可正常加载，再发送 200 流式响应头
                    svc._get_ident(str(body.get("dataset") or DEFAULT_DATASET_KEY))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def emit(ev: Dict[str, Any]) -> None:
                        line = (json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    try:
                        svc.identify_stream(body, emit)
                    except Exception as stream_exc:
                        emit({"event": "error", "error": f"{type(stream_exc).__name__}: {stream_exc}"})
                    return
                elif p.path == "/v1/identify":
                    self._json(200, svc.identify(body))
                elif p.path == "/v1/feedback":
                    self._json(200, svc.feedback(body))
                else:
                    self._json(404, {"error": "Not found"})
            except Exception as exc:
                self._json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vlm-url", default=os.environ.get("HERBID_VLM_BASE_URL", "http://127.0.0.1:11434/v1"))
    ap.add_argument("--vlm-model", default=os.environ.get("HERBID_VLM_MODEL", "qwen3.8:27b"))
    args = ap.parse_args()
    svc = HerbIDService(args.vlm_url, args.vlm_model)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(svc))
    print(f"HerbID 演示系统已启动：http://{args.host}:{args.port}（按 Ctrl+C 正常停止）", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nHerbID 服务已正常停止。", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
