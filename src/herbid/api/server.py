"""HerbID 本地单图演示服务（单文件零依赖版，对接 src/herbid/api/static/index.html）"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import re
import subprocess
import tempfile
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

from PIL import Image

from herbid.config import PROJECT_ROOT
from herbid.decision.fusion import R0FusionEngine, VisionCandidate
from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.vision.single_image import DEFAULT_BUNDLE_DIR, SingleImageHerbIdentifier
from herbid.vlm.client import OpenAICompatibleVLMClient

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DATASET_KEY = "v5_1_dinov3_320_r16_lora_wise70"

_CANONICAL_EXACT = {
    "虫草": "冬虫夏草",
    "人参切片": "人参",
    "北沙参块": "北沙参",
    "天麻块": "天麻",
    "当归尾": "当归",
    "黑顺片": "附子",
    "白附片": "附子",
    "生附子": "附子",
    "生半夏": "半夏",
    "姜半夏": "半夏",
    "法半夏": "半夏",
    "清半夏": "半夏",
    "生天南星": "天南星",
    "制天南星": "天南星",
    "生川乌": "川乌",
    "制川乌": "川乌",
    "生草乌": "草乌",
    "制草乌": "草乌",
    "生白附子": "白附子",
    "制白附子": "白附子",
    "生狼毒": "狼毒",
    "生甘遂": "甘遂",
    "醋甘遂": "甘遂",
    "炮姜": "干姜",
    "生地黄": "地黄",
    "熟地黄": "地黄",
    "酒苁蓉": "肉苁蓉",
    "山萸肉": "山茱萸",
    "白蔻": "豆蔻",
    "枯矾": "白矾",
    "侧柏炭": "侧柏叶",
    "槐米": "槐花",
    "盐益智仁": "益智仁",
    "蕤仁rui": "蕤仁",
    "生藤黄": "藤黄",
    "炒白芥子": "白芥子",
    "炒莱菔子": "莱菔子",
    "炒六神曲": "六神曲",
    "焦六神曲": "六神曲",
    "千金子霜": "千金子",
    "巴豆霜": "巴豆",
    "燀桃仁": "桃仁",
    "燀苦杏仁": "苦杏仁",
    "煅牡蛎": "牡蛎",
    "煅龙骨": "龙骨",
    "烫水蛭": "水蛭",
    "蜜麻黄": "麻黄",
}
_CANONICAL_PREFIXES = ("麸炒", "土炒", "米炒", "清炒", "炒焦", "炒黄", "熟", "炒", "炙", "酒", "醋", "盐", "姜", "蜜", "制", "煅", "烫", "燀", "焦")
_CANONICAL_PROTECTED = {
    "生姜", "姜黄", "青皮", "清风藤", "白附子", "甜杏仁", "苦杏仁", "桃仁",
    "郁李仁", "酸枣仁", "柏子仁", "薏苡仁", "砂仁", "益智仁", "麻黄根",
    "桑白皮", "地骨皮", "牡丹皮", "五加皮", "陈皮", "厚朴", "黄柏", "杜仲", "肉桂", "桂枝",
}
_PURE_TYPO_ALIASES = {"蕤仁rui", "虫草"}
_RISK_RANK = {"TOXIC": 3, "HIGH": 2, "NORMAL": 1}


def _canonical_name(name_zh: str, all_names: set) -> str:
    if name_zh in _CANONICAL_EXACT:
        return _CANONICAL_EXACT[name_zh]
    if name_zh in _CANONICAL_PROTECTED:
        return name_zh
    for pre in _CANONICAL_PREFIXES:
        if name_zh.startswith(pre) and len(name_zh) > len(pre) + 1:
            cand = name_zh[len(pre):]
            if cand in all_names:
                return cand
    if name_zh.endswith("炭") and len(name_zh) > 2:
        cand = name_zh[:-1]
        if cand in all_names:
            return cand
    return name_zh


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
        self.atlas_index_path = PROJECT_ROOT / "data" / "atlas_oxr" / "atlas_index.json"
        self.atlas_extras_path = PROJECT_ROOT / "data" / "atlas_oxr" / "atlas_extras.json"
        self.atlas_img_dir = PROJECT_ROOT / "data" / "atlas_oxr" / "images"
        self._atlas_cache: Dict[str, Any] = {}
        self._atlas_mtime: float = -1.0
        self._extras_cache: List[Dict[str, Any]] = []
        self._extras_mtime: float = -1.0
        self.feedback_log = PROJECT_ROOT / "experiments" / "feedback_log.jsonl"
        self._idents: Dict[str, SingleImageHerbIdentifier] = {}

        kb = PharmacopoeiaKB(self.kb_path)
        if kb.conn.execute("SELECT COUNT(*) FROM herbs").fetchone()[0] == 0:
            kb.seed_all()
        kb.close()

    def list_bundles(self) -> List[Dict[str, Any]]:
        items = []
        if DEFAULT_BUNDLE_DIR.is_dir():
            for p in sorted(DEFAULT_BUNDLE_DIR.glob("*_dinov2_single_image.pkl")):
                ds = p.name.replace("_dinov2_single_image.pkl", "")
                items.append({"dataset": ds, "filename": p.name, "size_mb": round(p.stat().st_size / 1048576, 2)})
        # 优先把最强的 V5.1 主力模型排在最前面
        priority = {
            DEFAULT_DATASET_KEY: 0,
            "v5_dinov3_base_lora_wise100": 1,
            "unified_all_base_lora": 2,
            "unified_all_base": 3,
            "unified_all": 4,
        }
        items.sort(key=lambda x: (priority.get(x["dataset"], 5), x["dataset"]))
        return items

    def _get_ident(self, dataset: str) -> SingleImageHerbIdentifier:
        if dataset not in self._idents:
            p = DEFAULT_BUNDLE_DIR / f"{dataset}_dinov2_single_image.pkl"
            if not p.is_file():
                raise FileNotFoundError(f"未找到模型包：{p.name}")
            self._idents[dataset] = SingleImageHerbIdentifier(p)
        return self._idents[dataset]

    def _get_atlas_index(self) -> Dict[str, Any]:
        if not self.atlas_index_path.is_file():
            return {}
        try:
            mtime = self.atlas_index_path.stat().st_mtime
            if mtime != self._atlas_mtime:
                self._atlas_cache = json.loads(self.atlas_index_path.read_text(encoding="utf-8"))
                self._atlas_mtime = mtime
            return self._atlas_cache
        except Exception:
            return self._atlas_cache

    def _get_atlas_extras(self) -> List[Dict[str, Any]]:
        if not self.atlas_extras_path.is_file():
            return []
        try:
            mtime = self.atlas_extras_path.stat().st_mtime
            if mtime != self._extras_mtime:
                self._extras_cache = json.loads(self.atlas_extras_path.read_text(encoding="utf-8"))
                self._extras_mtime = mtime
            return self._extras_cache
        except Exception:
            return self._extras_cache

    def health(self) -> Dict[str, Any]:
        kb = PharmacopoeiaKB(self.kb_path)
        c = kb.conn.cursor()
        has_book = c.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='book_monographs'"
        ).fetchone() is not None
        if has_book:
            total_herbs = c.execute("SELECT COUNT(*) FROM book_monographs").fetchone()[0]
            toxic_herbs = c.execute("SELECT COUNT(*) FROM book_monographs WHERE risk_level = 'TOXIC'").fetchone()[0]
            atlas_with_img = c.execute(
                "SELECT COUNT(*) FROM book_monographs WHERE plate_img IS NOT NULL OR decoction_img IS NOT NULL"
            ).fetchone()[0]
        else:
            atlas = self._get_atlas_index()
            total_herbs = c.execute("SELECT COUNT(*) FROM herbs").fetchone()[0]
            toxic_herbs = c.execute("SELECT COUNT(*) FROM herbs WHERE risk_level = 'TOXIC'").fetchone()[0]
            atlas_with_img = sum(1 for v in atlas.values() if v.get("decoction_img") or v.get("plate_img"))
        stats = {
            "total_herbs": total_herbs,
            "total_traits": c.execute("SELECT COUNT(*) FROM herb_traits").fetchone()[0],
            "total_confusable_pairs": c.execute("SELECT COUNT(*) FROM confusable_pairs").fetchone()[0],
            "toxic_herbs": toxic_herbs,
            "atlas_with_images": atlas_with_img,
        }
        kb.close()
        return {
            "status": "ok",
            "schema_standard": "HerbID-STD-00 v1.0",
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
        kb = PharmacopoeiaKB(self.kb_path)
        where = " WHERE 1=1"
        params: List[Any] = []
        if q.strip():
            like = f"%{q.strip()}%"
            where += (
                " AND (name_zh LIKE ? OR herb_id LIKE ? OR processing_method LIKE ?"
                " OR herb_id IN (SELECT herb_id FROM herb_traits WHERE expected_values LIKE ?))"
            )
            params.extend([like, like, like, like])
        if part_code.strip():
            where += " AND part_code = ?"
            params.append(part_code.strip())
        if risk_level.strip():
            where += " AND risk_level = ?"
            params.append(risk_level.strip())

        total = kb.conn.execute("SELECT COUNT(*) FROM herbs" + where, params).fetchone()[0]
        page = max(1, page)
        page_size = max(1, min(page_size, 1000))

        if show_all:
            rows = kb.conn.execute("SELECT * FROM herbs" + where + " ORDER BY herb_id", params).fetchall()
            total_pages = 1
            page = 1
        else:
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = min(page, total_pages)
            offset = (page - 1) * page_size
            rows = kb.conn.execute(
                "SELECT * FROM herbs" + where + " ORDER BY herb_id LIMIT ? OFFSET ?",
                params + [page_size, offset],
            ).fetchall()

        id_set = [r["herb_id"] for r in rows]
        traits_map: Dict[str, Dict[str, List[str]]] = {hid: {} for hid in id_set}
        conf_map: Dict[str, List[str]] = {hid: [] for hid in id_set}
        if id_set:
            placeholders = ",".join("?" for _ in id_set)
            for tr in kb.conn.execute(
                f"SELECT herb_id, trait_key, expected_values FROM herb_traits WHERE herb_id IN ({placeholders})",
                id_set,
            ).fetchall():
                if tr["trait_key"] == "part_category":
                    continue
                vals = json.loads(tr["expected_values"]) if tr["expected_values"] else []
                traits_map[tr["herb_id"]][tr["trait_key"]] = vals

            name_by_id = {
                r["herb_id"]: r["name_zh"]
                for r in kb.conn.execute("SELECT herb_id, name_zh FROM herbs").fetchall()
            }
            for cp in kb.conn.execute("SELECT herb_a, herb_b FROM confusable_pairs").fetchall():
                a, b = cp["herb_a"], cp["herb_b"]
                if a in conf_map:
                    conf_map[a].append(name_by_id.get(b, b))
                if b in conf_map:
                    conf_map[b].append(name_by_id.get(a, a))

        all_names = {r["name_zh"] for r in kb.conn.execute("SELECT name_zh FROM herbs").fetchall()}
        atlas_map = self._get_atlas_index()
        atlas_ver = int(self._atlas_mtime) if self._atlas_mtime > 0 else 0

        def build_atlas_info(hid: str) -> Optional[Dict[str, Any]]:
            a_raw = atlas_map.get(hid)
            if not a_raw:
                return None
            dec = a_raw.get("decoction_img")
            plt = a_raw.get("plate_img")
            return {
                "atlas_name": a_raw.get("atlas_name", ""),
                "match_mode": a_raw.get("match_mode", ""),
                "latin_name": a_raw.get("latin_name", ""),
                "vol": a_raw.get("vol"),
                "text_page": a_raw.get("text_page"),
                "plate_page": a_raw.get("plate_page"),
                "decoction_img": f"/atlas-img/{quote(dec)}?v={atlas_ver}" if dec else None,
                "decoction_label": a_raw.get("decoction_label") or "",
                "plate_img": f"/atlas-img/{quote(plt)}?v={atlas_ver}" if plt else None,
                "plate_label": a_raw.get("plate_label") or "",
                "sections": a_raw.get("sections") or {},
            }

        raw_items = []
        for r in rows:
            hid = r["herb_id"]
            raw_items.append({
                "herb_id": hid,
                "name_zh": r["name_zh"],
                "part_code": r["part_code"],
                "part_category": r["part_category"],
                "processing_method": r["processing_method"],
                "risk_level": r["risk_level"],
                "traits": traits_map.get(hid, {}),
                "confusable_with": conf_map.get(hid, []),
                "atlas": build_atlas_info(hid),
            })

        if dedup and show_all:
            has_book = kb.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='book_monographs'"
            ).fetchone() is not None
            if has_book:
                brows = kb.conn.execute(
                    "SELECT * FROM book_monographs ORDER BY group_code, book_id"
                ).fetchall()
                kb_ver = int(self.kb_path.stat().st_mtime) if self.kb_path.is_file() else atlas_ver
                items = []
                for br in brows:
                    dec = br["decoction_img"]
                    plt = br["plate_img"]
                    traits = json.loads(br["traits_json"] or "{}")
                    sections = json.loads(br["sections_json"] or "{}")
                    kb_ids = json.loads(br["kb_herb_ids_json"] or "[]")
                    aliases = json.loads(br["aliases_json"] or "[]")
                    confs = json.loads(br["confusable_json"] or "[]")
                    extras_raw = json.loads(br["extra_images_json"] or "[]") if "extra_images_json" in br.keys() else []
                    extra_images = [
                        {
                            "slot": e.get("slot", "decoction"),
                            "label": e.get("label") or Path(e["img"]).stem,
                            "url": f"/atlas-img/{quote(e['img'])}?v={kb_ver}",
                        }
                        for e in extras_raw
                        if e.get("img")
                    ]
                    bid = br["book_id"]
                    items.append({
                        "herb_id": bid,
                        "alias_ids": [bid, *kb_ids],
                        "name_zh": br["name_zh"],
                        "aliases": aliases,
                        "part_code": br["part_code"],
                        "part_category": br["part_category"],
                        "medicinal_part": br["medicinal_part"] or br["part_category"],
                        "dimensions_text": br["dimensions_text"] or "",
                        "toxicity_note": br["toxicity_note"] or "",
                        "processing_method": br["processing_method"],
                        "processing_summary": br["processing_method"],
                        "risk_level": br["risk_level"],
                        "traits": traits,
                        "specs": [{
                            "herb_id": bid,
                            "name_zh": br["name_zh"],
                            "processing_method": br["processing_method"],
                            "risk_level": br["risk_level"],
                            "traits": traits,
                        }],
                        "confusable_with": confs,
                        "atlas": {
                            "atlas_name": br["name_zh"],
                            "match_mode": "book_synced",
                            "latin_name": br["latin_name"],
                            "vol": br["vol"],
                            "text_page": br["text_page"],
                            "plate_page": br["plate_page"],
                            "decoction_img": f"/atlas-img/{quote(dec)}?v={kb_ver}" if dec else None,
                            "decoction_label": br["decoction_label"] or "",
                            "plate_img": f"/atlas-img/{quote(plt)}?v={kb_ver}" if plt else None,
                            "plate_label": br["plate_label"] or "",
                            "extra_images": extra_images,
                            "sections": sections,
                        },
                    })
                kb.close()
                return {
                    "total": len(items),
                    "raw_total": len(items),
                    "page": 1,
                    "page_size": len(items),
                    "total_pages": 1,
                    "count": len(items),
                    "items": items,
                }
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for it in raw_items:
                cname = _canonical_name(it["name_zh"], all_names)
                grouped.setdefault(cname, []).append(it)

            items = []
            for cname, members in grouped.items():
                # Choose primary member: prefer exact canonical name, then mid=0, then has atlas, then herb_id
                def _pri(m: Dict[str, Any]) -> tuple:
                    mid = m["herb_id"].split("-")[2] if len(m["herb_id"].split("-")) >= 4 else "9"
                    return (
                        0 if m["name_zh"] == cname else 1,
                        0 if mid == "0" else 1,
                        0 if m["atlas"] else 1,
                        m["herb_id"],
                    )
                members.sort(key=_pri)
                primary = members[0]
                best_risk = max((m["risk_level"] for m in members), key=lambda rl: _RISK_RANK.get(rl, 0))
                best_atlas = next((m["atlas"] for m in members if m["atlas"] and (m["atlas"].get("plate_img") or m["atlas"].get("decoction_img"))), None) or next((m["atlas"] for m in members if m["atlas"]), None)

                # Merge confusable names (canonicalized & deduplicated, excluding self)
                conf_seen: List[str] = []
                for m in members:
                    for cn in m["confusable_with"]:
                        cc = _canonical_name(cn, all_names)
                        if cc != cname and cc not in conf_seen:
                            conf_seen.append(cc)

                # Distinct specs (skip pure typo/alias duplicates like 蕤仁rui / 虫草)
                specs = []
                spec_seen = set()
                for m in members:
                    if m["name_zh"] in _PURE_TYPO_ALIASES:
                        continue
                    key = (m["name_zh"], m["processing_method"])
                    if key in spec_seen:
                        continue
                    spec_seen.add(key)
                    specs.append({
                        "herb_id": m["herb_id"],
                        "name_zh": m["name_zh"],
                        "processing_method": m["processing_method"] or "",
                        "risk_level": m["risk_level"],
                        "traits": m["traits"],
                    })

                alias_ids = [m["herb_id"] for m in members]
                alias_names = [m["name_zh"] for m in members if m["name_zh"] != cname]
                pm_summary = " / ".join(dict.fromkeys(s["processing_method"] for s in specs if s["processing_method"]))
                items.append({
                    "herb_id": primary["herb_id"],
                    "alias_ids": alias_ids,
                    "name_zh": cname,
                    "aliases": alias_names,
                    "part_code": primary["part_code"],
                    "part_category": primary["part_category"],
                    "processing_method": primary["processing_method"],
                    "processing_summary": pm_summary,
                    "risk_level": best_risk,
                    "traits": primary["traits"],
                    "specs": specs,
                    "confusable_with": conf_seen,
                    "atlas": best_atlas,
                })
            # Merge extra herbs from the 6-volume atlas (not in SQLite KB)
            existing_names = {x["name_zh"] for x in items}
            for ex in self._get_atlas_extras():
                ename = ex.get("atlas_name", "")
                if not ename or ename in existing_names:
                    continue
                existing_names.add(ename)
                dec = ex.get("decoction_img")
                plt = ex.get("plate_img")
                items.append({
                    "herb_id": ex["herb_id"],
                    "alias_ids": [ex["herb_id"]],
                    "name_zh": ename,
                    "aliases": [],
                    "part_code": ex.get("part_code", "03"),
                    "part_category": ex.get("part_category", "全草类"),
                    "processing_method": "药典图鉴收录",
                    "processing_summary": ex.get("part_category", "药典图鉴收录"),
                    "risk_level": "NORMAL",
                    "traits": {},
                    "specs": [{
                        "herb_id": ex["herb_id"],
                        "name_zh": ename,
                        "processing_method": "药典图鉴收录",
                        "risk_level": "NORMAL",
                        "traits": {},
                    }],
                    "confusable_with": [],
                    "atlas": {
                        "atlas_name": ename,
                        "match_mode": "atlas_only",
                        "latin_name": ex.get("latin_name", ""),
                        "vol": ex.get("vol"),
                        "text_page": ex.get("text_page"),
                        "plate_page": ex.get("plate_page"),
                        "decoction_img": f"/atlas-img/{quote(dec)}?v={atlas_ver}" if dec else None,
                        "decoction_label": ex.get("decoction_label") or "",
                        "plate_img": f"/atlas-img/{quote(plt)}?v={atlas_ver}" if plt else None,
                        "plate_label": ex.get("plate_label") or "",
                        "sections": ex.get("sections") or {},
                    },
                })
            items.sort(key=lambda x: (x["part_code"], x["herb_id"]))
            kb.close()
            return {
                "total": len(items),
                "raw_total": total,
                "page": 1,
                "page_size": len(items),
                "total_pages": 1,
                "count": len(items),
                "items": items,
            }

        items = raw_items
        kb.close()
        return {
            "total": total,
            "raw_total": total,
            "page": page,
            "page_size": len(items) if show_all else page_size,
            "total_pages": total_pages,
            "count": len(items),
            "items": items,
        }

    def identify(self, body: Dict[str, Any]) -> Dict[str, Any]:
        b64 = str(body.get("image_b64", ""))
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        suffix = Path(str(body.get("filename", "upload.jpg"))).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            suffix = ".jpg"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(raw)
            tmp = Path(tf.name)

        t0 = time.perf_counter()
        try:
            ds = str(body.get("dataset") or DEFAULT_DATASET_KEY)
            ident = self._get_ident(ds)
            vpred = ident.predict(tmp, run_qc=bool(body.get("run_qc", True)), top_k=5)
            if vpred.decision_state == "RETAKE_IMAGE":
                return {
                    "dataset": ds, "route": "L0_QC_REJECT", "decision_state": "RETAKE_IMAGE",
                    "reason": vpred.reason, "vlm_called": False, "vlm_fallback_reason": None,
                    "extracted_traits": None, "candidates": [], "nearest_references": [],
                    "vision_latency_ms": vpred.latency_ms,
                    "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

            kb = PharmacopoeiaKB(self.kb_path)
            vcands = []
            for c in vpred.candidates:
                h = kb.get_herb_by_latin_or_name(c["name"])
                vcands.append(VisionCandidate(
                    herb_id=h.herb_id if h else c["name"],
                    name_zh=h.name_zh if h else c["name"],
                    vision_prob=float(c["classifier_prob"]),
                    retrieval_sim=float(c["retrieval_prob"]),
                    min_cosine_dist=float(vpred.min_cosine_dist),
                    fused_vision_prob=float(c["fused_prob"]),
                ))

            use_vlm = bool(body.get("use_vlm", True))
            vlm = OpenAICompatibleVLMClient(self.vlm_url, self.vlm_key, self.vlm_model) if (use_vlm and self.vlm_url) else None
            engine = R0FusionEngine(
                kb=kb, vlm_client=vlm, high_conf_min=0.80, margin_min=0.45,
                fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
                fast_path_margin_min=ident.thresholds["l4_margin_min"],
                ood_dist_max=ident.thresholds["l4_ood_distance_max"],
            )
            dec = engine.decide(vcands, image_path=tmp, force_vlm=bool(body.get("force_vlm", False)))

            vc_map = {c.herb_id: c for c in vcands}
            refs = []
            if bool(body.get("include_refs", True)):
                for ref in vpred.nearest_references[:3]:
                    h_ref = kb.get_herb_by_latin_or_name(ref["label"])
                    refs.append({
                        "label": h_ref.name_zh if h_ref else ref["label"],
                        "similarity": ref["similarity"],
                        "thumbnail": _thumb_data_url(ident.dataset_root / ref["rel_path"]),
                    })
            kb.close()

            return {
                "dataset": ds, "route": dec.route, "decision_state": dec.decision_state.value,
                "reason": dec.reason, "vlm_called": dec.vlm_called,
                "vlm_fallback_reason": dec.vlm_fallback_reason,
                "extracted_traits": dec.extracted_traits,
                "min_cosine_dist": vpred.min_cosine_dist,
                "candidates": [
                    {
                        "herb_id": r.herb_id, "name_zh": r.name_zh, "part_category": r.part_category,
                        "fused_score": r.fused_score,
                        "vision_prob": vc_map[r.herb_id].vision_prob if r.herb_id in vc_map else 0.0,
                        "retrieval_prob": vc_map[r.herb_id].retrieval_sim if r.herb_id in vc_map else 0.0,
                        "evidence_breakdown": r.evidence_breakdown,
                        "conflicts": r.conflicts, "risk_level": r.risk_level,
                    }
                    for r in dec.candidates
                ],
                "nearest_references": refs,
                "vision_latency_ms": vpred.latency_ms,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        finally:
            tmp.unlink(missing_ok=True)

    def identify_stream(self, body: Dict[str, Any], emit) -> None:
        """Stream step-by-step NDJSON events so the frontend updates live at every layer."""
        b64 = str(body.get("image_b64", ""))
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        raw = base64.b64decode(b64)
        suffix = Path(str(body.get("filename", "upload.jpg"))).suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            suffix = ".jpg"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(raw)
            tmp = Path(tf.name)

        t_all = time.perf_counter()
        try:
            ds = str(body.get("dataset") or DEFAULT_DATASET_KEY)
            ident = self._get_ident(ds)
            run_qc = bool(body.get("run_qc", True))

            # Step 1: L0 QC
            t0 = time.perf_counter()
            from herbid.preprocess.qc import evaluate_image_qc
            qc = evaluate_image_qc(tmp) if run_qc else None
            qc_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if qc is not None and not qc.passed:
                reason = f"图像质控未通过：{', '.join(qc.flags)}"
                emit({"event": "l0_qc", "passed": False, "blur_score": qc.blur_score, "reason": reason, "ms": qc_ms})
                emit({
                    "event": "final", "dataset": ds, "route": "L0_QC_REJECT",
                    "decision_state": "RETAKE_IMAGE", "reason": reason,
                    "vlm_called": False, "candidates": [], "nearest_references": [],
                    "vision_latency_ms": 0.0, "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
                })
                return
            emit({"event": "l0_qc", "passed": True, "blur_score": qc.blur_score if qc else 999.0, "ms": qc_ms})

            # Step 2: L1/L2 Vision (DINOv2 dual-view + retrieval) -> emit Top-5 immediately!
            vpred = ident.predict(tmp, run_qc=False, top_k=5)
            kb = PharmacopoeiaKB(self.kb_path)
            vis_cands_ui = []
            vcands = []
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

            refs = []
            for ref in vpred.nearest_references[:3]:
                h_ref = kb.get_herb_by_latin_or_name(ref["label"])
                refs.append({
                    "label": h_ref.name_zh if h_ref else ref["label"],
                    "similarity": ref["similarity"],
                    "thumbnail": _thumb_data_url(ident.dataset_root / ref["rel_path"]),
                })
            emit({
                "event": "l2_vision",
                "candidates": vis_cands_ui,
                "nearest_references": refs,
                "min_cosine_dist": vpred.min_cosine_dist,
                "ms": vpred.latency_ms,
            })

            # Step 3: Hospital-triage Fast Path vs Slow Path check
            use_vlm = bool(body.get("use_vlm", True))
            force_vlm = bool(body.get("force_vlm", False))
            top1_v = vis_cands_ui[0]["fused_prob"] if vis_cands_ui else 0.0
            top2_v = vis_cands_ui[1]["fused_prob"] if len(vis_cands_ui) > 1 else 0.0
            margin = top1_v - top2_v
            top1_info = kb.get_herb(vcands[0].herb_id) if vcands else None
            is_conf = kb.has_confusable_pair([c.herb_id for c in vcands[:3]])
            is_ood = vpred.min_cosine_dist > ident.thresholds["l4_ood_distance_max"]
            is_toxic = bool(top1_info and top1_info.risk_level == "TOXIC")

            can_fast = (
                not force_vlm and not is_ood and not is_toxic and not is_conf
                and top1_v >= ident.thresholds["l4_high_conf_min"]
                and margin >= ident.thresholds["l4_margin_min"]
            )
            need_vlm = (not can_fast) and (not is_ood) and (not is_toxic) and use_vlm and bool(self.vlm_url)
            triage_reasons = []
            if force_vlm: triage_reasons.append("已开启强制VLM演示")
            if is_ood: triage_reasons.append(f"距离偏大({vpred.min_cosine_dist:.2f})触发OOD拒识")
            if is_toxic: triage_reasons.append("毒性饮片强制拦截")
            if is_conf: triage_reasons.append("命中药典易混对")
            if top1_v < ident.thresholds["l4_high_conf_min"]: triage_reasons.append(f"视觉置信度({top1_v:.2f})低于快通道线({ident.thresholds['l4_high_conf_min']:.2f})")
            if margin < ident.thresholds["l4_margin_min"]: triage_reasons.append(f"前两名分差({margin:.2f})小于快通道线({ident.thresholds['l4_margin_min']:.2f})")
            emit({
                "event": "triage",
                "need_vlm": need_vlm,
                "reason": "；".join(triage_reasons) if triage_reasons else "高置信且宽分差、非易混、非毒性",
            })

            # Step 4: On-demand Pure-Trait VLM (only when Slow Path triggers!)
            pre_traits = None
            if need_vlm:
                t_vlm = time.perf_counter()
                vlm_cli = OpenAICompatibleVLMClient(self.vlm_url, self.vlm_key, self.vlm_model)
                vres = vlm_cli.extract_traits(tmp, timeout_ms=45000)
                vlm_ms = round((time.perf_counter() - t_vlm) * 1000.0, 1)
                if vres.ok and vres.payload is not None:
                    pre_traits = vres.payload
                emit({
                    "event": "vlm_done",
                    "ok": vres.ok,
                    "extracted_traits": vres.payload,
                    "fallback_reason": vres.fallback_reason,
                    "ms": vlm_ms,
                })

            # Step 5: L3 641-herb KB + L4 Decision Fusion
            engine = R0FusionEngine(
                kb=kb, vlm_client=None, high_conf_min=0.80, margin_min=0.45,
                fast_path_conf_min=ident.thresholds["l4_high_conf_min"],
                fast_path_margin_min=ident.thresholds["l4_margin_min"],
                ood_dist_max=ident.thresholds["l4_ood_distance_max"],
            )
            dec = engine.decide(vcands, image_path=tmp, force_vlm=force_vlm, pre_extracted_traits=pre_traits)
            vc_map = {c.herb_id: c for c in vcands}
            kb.close()

            emit({
                "event": "final",
                "dataset": ds,
                "route": dec.route,
                "decision_state": dec.decision_state.value,
                "reason": dec.reason,
                "vlm_called": need_vlm,
                "extracted_traits": pre_traits,
                "candidates": [
                    {
                        "herb_id": r.herb_id, "name_zh": r.name_zh, "part_category": r.part_category,
                        "fused_score": r.fused_score,
                        "vision_prob": vc_map[r.herb_id].vision_prob if r.herb_id in vc_map else 0.0,
                        "retrieval_prob": vc_map[r.herb_id].retrieval_sim if r.herb_id in vc_map else 0.0,
                        "evidence_breakdown": r.evidence_breakdown,
                        "conflicts": r.conflicts, "risk_level": r.risk_level,
                    }
                    for r in dec.candidates
                ],
                "nearest_references": refs,
                "vision_latency_ms": vpred.latency_ms,
                "total_latency_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
            })
        finally:
            tmp.unlink(missing_ok=True)

    def feedback(self, body: Dict[str, Any]) -> Dict[str, Any]:
        entry = {"timestamp": datetime.datetime.now().isoformat(), **body}
        self.feedback_log.parent.mkdir(parents=True, exist_ok=True)
        with self.feedback_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return {"status": "saved"}

    @property
    def review_state_path(self) -> Path:
        return PROJECT_ROOT / "data" / "atlas_oxr" / "review_state.json"

    def _load_review_state(self) -> Dict[str, Dict[str, Any]]:
        if not self.review_state_path.is_file():
            return {}
        try:
            return json.loads(self.review_state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_review_state(self, state: Dict[str, Dict[str, Any]]) -> None:
        self.review_state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.review_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.review_state_path)

    def review_list(self) -> Dict[str, Any]:
        kb = PharmacopoeiaKB(self.kb_path)
        rows = kb.conn.execute(
            """SELECT book_id, name_zh, group_code, group_name, origin_species,
                      vol, text_page, plate_page, plate_img, plate_label,
                      decoction_img, decoction_label, extra_images_json
               FROM book_monographs ORDER BY vol, text_page, book_id"""
        ).fetchall()
        kb.close()
        state = self._load_review_state()
        ver = int(self.kb_path.stat().st_mtime) if self.kb_path.is_file() else 0
        all_images = sorted(p.name for p in self.atlas_img_dir.glob("*.jpg")) if self.atlas_img_dir.is_dir() else []
        items = []
        for r in rows:
            bid = r["book_id"]
            st = state.get(bid) or {}
            plt = r["plate_img"]
            dec = r["decoction_img"]
            items.append({
                "book_id": bid,
                "name_zh": r["name_zh"],
                "group_code": r["group_code"],
                "group_name": r["group_name"],
                "origin_species": r["origin_species"] or "",
                "vol": r["vol"],
                "text_page": r["text_page"],
                "plate_page": r["plate_page"],
                "plate_img": plt,
                "plate_url": f"/atlas-img/{quote(plt)}?v={ver}" if plt else None,
                "plate_label": r["plate_label"] or "",
                "decoction_img": dec,
                "decoction_url": f"/atlas-img/{quote(dec)}?v={ver}" if dec else None,
                "decoction_label": r["decoction_label"] or "",
                "status": st.get("status", "pending"),
                "note": st.get("note", ""),
            })
        return {"total": len(items), "items": items, "all_images": all_images, "ver": ver}

    def review_action(self, body: Dict[str, Any]) -> Dict[str, Any]:
        action = str(body.get("action") or "")
        bid = str(body.get("book_id") or "")
        if not bid:
            raise ValueError("Missing book_id")

        if action == "status":
            state = self._load_review_state()
            st = str(body.get("status") or "pending")
            note = str(body.get("note") or "").strip()
            if st == "pending" and not note:
                state.pop(bid, None)
            else:
                state[bid] = {"status": st, "note": note, "updated_at": datetime.datetime.now().isoformat()}
            self._save_review_state(state)
            return {"ok": True, "book_id": bid, "status": st, "note": note}

        kb = PharmacopoeiaKB(self.kb_path)
        try:
            row = kb.conn.execute("SELECT * FROM book_monographs WHERE book_id = ?", (bid,)).fetchone()
            if not row:
                raise ValueError(f"Unknown book_id: {bid}")

            if action == "clear":
                slot = str(body.get("slot") or "")
                extra_idx = body.get("extra_idx")
                if extra_idx is not None:
                    extras = json.loads(row["extra_images_json"] or "[]")
                    ei = int(extra_idx)
                    if 0 <= ei < len(extras):
                        extras.pop(ei)
                        kb.conn.execute("UPDATE book_monographs SET extra_images_json = ? WHERE book_id = ?", (json.dumps(extras, ensure_ascii=False), bid))
                elif slot == "plate":
                    kb.conn.execute("UPDATE book_monographs SET plate_img = NULL, plate_label = '' WHERE book_id = ?", (bid,))
                elif slot == "decoction":
                    kb.conn.execute("UPDATE book_monographs SET decoction_img = NULL, decoction_label = '' WHERE book_id = ?", (bid,))
                else:
                    raise ValueError(f"Invalid slot: {slot}")
            elif action == "swap":
                kb.conn.execute(
                    """UPDATE book_monographs
                       SET plate_img = ?, plate_label = ?, decoction_img = ?, decoction_label = ?
                       WHERE book_id = ?""",
                    (row["decoction_img"], row["decoction_label"], row["plate_img"], row["plate_label"], bid),
                )
            elif action == "assign":
                slot = str(body.get("slot") or "")
                fn = Path(str(body.get("filename") or "")).name
                if not fn or not (self.atlas_img_dir / fn).is_file():
                    raise ValueError(f"Image not found: {fn}")
                lbl = Path(fn).stem
                if slot == "plate":
                    kb.conn.execute("UPDATE book_monographs SET plate_img = ?, plate_label = ? WHERE book_id = ?", (fn, lbl, bid))
                elif slot == "decoction":
                    kb.conn.execute("UPDATE book_monographs SET decoction_img = ?, decoction_label = ? WHERE book_id = ?", (fn, lbl, bid))
                else:
                    raise ValueError(f"Invalid slot: {slot}")
            elif action == "rename":
                slot = str(body.get("slot") or "")
                extra_idx = body.get("extra_idx")
                raw_lbl = str(body.get("new_label") or "").strip()
                clean_lbl = "".join(ch for ch in raw_lbl if ch not in '/\\:*?"<>|【】[]').strip()
                if not clean_lbl:
                    raise ValueError("名称不能为空")
                extras = json.loads(row["extra_images_json"] or "[]")
                if extra_idx is not None:
                    ei = int(extra_idx)
                    if not (0 <= ei < len(extras)):
                        raise ValueError("无效的附加图索引")
                    old_fn = extras[ei].get("img")
                else:
                    old_fn = row["plate_img"] if slot == "plate" else row["decoction_img"]
                if not old_fn:
                    raise ValueError("当前槽位无图片")
                old_path = self.atlas_img_dir / old_fn
                new_fn = f"{clean_lbl}.jpg"
                new_path = self.atlas_img_dir / new_fn
                if new_fn != old_fn:
                    if new_path.exists():
                        raise ValueError(f"目标文件名已存在：{new_fn}")
                    if old_path.is_file():
                        old_path.rename(new_path)
                    kb.conn.execute("UPDATE book_monographs SET plate_img = ?, plate_label = ? WHERE plate_img = ?", (new_fn, clean_lbl, old_fn))
                    kb.conn.execute("UPDATE book_monographs SET decoction_img = ?, decoction_label = ? WHERE decoction_img = ?", (new_fn, clean_lbl, old_fn))
                    if extra_idx is not None:
                        extras[int(extra_idx)]["img"] = new_fn
                        extras[int(extra_idx)]["label"] = clean_lbl
                        kb.conn.execute("UPDATE book_monographs SET extra_images_json = ? WHERE book_id = ?", (json.dumps(extras, ensure_ascii=False), bid))
                else:
                    if extra_idx is not None:
                        extras[int(extra_idx)]["label"] = clean_lbl
                        kb.conn.execute("UPDATE book_monographs SET extra_images_json = ? WHERE book_id = ?", (json.dumps(extras, ensure_ascii=False), bid))
                    elif slot == "plate":
                        kb.conn.execute("UPDATE book_monographs SET plate_label = ? WHERE book_id = ?", (clean_lbl, bid))
                    else:
                        kb.conn.execute("UPDATE book_monographs SET decoction_label = ? WHERE book_id = ?", (clean_lbl, bid))
            elif action == "add_image":
                slot = str(body.get("slot") or "decoction")
                mode = str(body.get("mode") or "append")
                raw_lbl = str(body.get("new_label") or "").strip()
                clean_lbl = "".join(ch for ch in raw_lbl if ch not in '/\\:*?"<>|【】[]').strip()
                if not clean_lbl:
                    raise ValueError("图片名称不能为空")
                self.atlas_img_dir.mkdir(parents=True, exist_ok=True)
                cur_fn = row["plate_img"] if slot == "plate" else row["decoction_img"]
                new_fn = f"{clean_lbl}.jpg"
                out_path = self.atlas_img_dir / new_fn
                # Avoid clobbering existing files (unless explicitly replacing same filename)
                if out_path.exists() and not (mode == "replace" and new_fn == cur_fn):
                    seq = 2
                    while (self.atlas_img_dir / f"{clean_lbl}_{seq}.jpg").exists():
                        seq += 1
                    new_fn = f"{clean_lbl}_{seq}.jpg"
                    out_path = self.atlas_img_dir / new_fn

                if body.get("pdf_crop"):
                    pc = body["pdf_crop"]
                    vol = int(pc["vol"])
                    page = int(pc["page"])
                    bb = [float(x) for x in pc["bbox"]]
                    raw_jpg = self.render_pdf_page(vol, page)
                    with Image.open(io.BytesIO(raw_jpg)) as im:
                        w, h = im.size
                        x1 = max(0, min(w - 2, int(round(bb[0] * w))))
                        y1 = max(0, min(h - 2, int(round(bb[1] * h))))
                        x2 = max(x1 + 4, min(w, int(round(bb[2] * w))))
                        y2 = max(y1 + 4, min(h, int(round(bb[3] * h))))
                        im.crop((x1, y1, x2, y2)).convert("RGB").save(out_path, format="JPEG", quality=90)
                elif body.get("image_b64"):
                    b64 = str(body["image_b64"])
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64)
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        im.convert("RGB").save(out_path, format="JPEG", quality=90)
                else:
                    raise ValueError("请提供原书框选区域或本地图片")

                if mode == "append" and cur_fn:
                    extras = json.loads(row["extra_images_json"] or "[]")
                    extras.append({"slot": slot, "img": new_fn, "label": clean_lbl})
                    kb.conn.execute("UPDATE book_monographs SET extra_images_json = ? WHERE book_id = ?", (json.dumps(extras, ensure_ascii=False), bid))
                elif slot == "plate":
                    kb.conn.execute("UPDATE book_monographs SET plate_img = ?, plate_label = ? WHERE book_id = ?", (new_fn, clean_lbl, bid))
                elif slot == "decoction":
                    kb.conn.execute("UPDATE book_monographs SET decoction_img = ?, decoction_label = ? WHERE book_id = ?", (new_fn, clean_lbl, bid))
                else:
                    raise ValueError(f"Invalid slot: {slot}")
            else:
                raise ValueError(f"Unknown action: {action}")

            kb.conn.commit()
            updated = dict(kb.conn.execute(
                "SELECT book_id, plate_img, plate_label, decoction_img, decoction_label FROM book_monographs WHERE book_id = ?",
                (bid,),
            ).fetchone())
            ver = int(self.kb_path.stat().st_mtime)
            updated["plate_url"] = f"/atlas-img/{quote(updated['plate_img'])}?v={ver}" if updated["plate_img"] else None
            updated["decoction_url"] = f"/atlas-img/{quote(updated['decoction_img'])}?v={ver}" if updated["decoction_img"] else None
            return {"ok": True, "item": updated}
        finally:
            kb.close()

    def _pdf_volume_map(self) -> Dict[int, Path]:
        pdf_dir = PROJECT_ROOT / "中国药典中药材及饮片彩色图鉴共6卷"
        out: Dict[int, Path] = {}
        if not pdf_dir.is_dir():
            return out
        for idx, p in enumerate(sorted(x for x in pdf_dir.iterdir() if x.suffix.lower() == ".pdf"), start=1):
            m = re.search(r"第(\d+)卷", p.name)
            vol = int(m.group(1)) if m else idx
            out[vol] = p
        return out

    def render_pdf_page(self, vol: int, page: int) -> bytes:
        vols = self._pdf_volume_map()
        pdf_path = vols.get(vol)
        if not pdf_path or not pdf_path.is_file():
            raise FileNotFoundError(f"PDF Volume {vol} not found")
        if page < 1:
            raise ValueError("Page must be >= 1")
        cache_dir = Path("/tmp/herbid_pdf_cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_jpg = cache_dir / f"v{vol}_p{page}.jpg"
        if out_jpg.is_file() and out_jpg.stat().st_size > 1000:
            return out_jpg.read_bytes()
        bin_path = Path("/tmp/herbid_pdf_page")
        if not bin_path.is_file():
            swift_src = PROJECT_ROOT / "scripts" / "render_pdf_page.swift"
            Path("/tmp/swift-cache").mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["swiftc", "-O", "-module-cache-path", "/tmp/swift-cache", str(swift_src), "-o", str(bin_path)],
                check=True,
            )
        subprocess.run([str(bin_path), str(pdf_path), str(page), str(out_jpg), "1150"], check=True)
        return out_jpg.read_bytes()

    def rename_items(self) -> Dict[str, Any]:
        kb = PharmacopoeiaKB(self.kb_path)
        rows = kb.conn.execute(
            """SELECT book_id, name_zh, group_code, group_name, origin_species,
                      vol, text_page, plate_page, plate_img, plate_label,
                      decoction_img, decoction_label, extra_images_json
               FROM book_monographs ORDER BY vol, text_page, book_id"""
        ).fetchall()
        kb.close()
        state = self._load_review_state()
        ver = int(self.kb_path.stat().st_mtime) if self.kb_path.is_file() else 0
        # Build flat list of (plate + decoction) image tasks ordered by (vol, target_page, slot)
        items: List[Dict[str, Any]] = []
        for r in rows:
            bid = r["book_id"]
            vol = r["vol"] or 1
            tp = r["text_page"]
            pp = r["plate_page"]
            if r["plate_img"]:
                tpage = pp or tp or 1
                key = f"{bid}:plate"
                st = state.get(key) or {}
                fn = r["plate_img"]
                items.append({
                    "key": key,
                    "book_id": bid,
                    "name_zh": r["name_zh"],
                    "group_name": r["group_name"],
                    "origin_species": r["origin_species"] or "",
                    "slot": "plate",
                    "slot_zh": "来源图",
                    "filename": fn,
                    "label": r["plate_label"] or Path(fn).stem,
                    "img_url": f"/atlas-img/{quote(fn)}?v={ver}",
                    "vol": vol,
                    "target_page": tpage,
                    "text_page": tp,
                    "plate_page": pp,
                    "done": st.get("status") == "ok",
                })
            if r["decoction_img"]:
                # Decoction photos live on text_page when text_page exists, otherwise plate_page
                tpage = tp or pp or 1
                key = f"{bid}:decoction"
                st = state.get(key) or {}
                fn = r["decoction_img"]
                items.append({
                    "key": key,
                    "book_id": bid,
                    "name_zh": r["name_zh"],
                    "group_name": r["group_name"],
                    "origin_species": r["origin_species"] or "",
                    "slot": "decoction",
                    "slot_zh": "饮片图",
                    "extra_idx": None,
                    "filename": fn,
                    "label": r["decoction_label"] or Path(fn).stem,
                    "img_url": f"/atlas-img/{quote(fn)}?v={ver}",
                    "vol": vol,
                    "target_page": tpage,
                    "text_page": tp,
                    "plate_page": pp,
                    "done": st.get("status") == "ok",
                })
            extras = json.loads(r["extra_images_json"] or "[]") if r["extra_images_json"] else []
            for eidx, ex in enumerate(extras):
                fn = ex.get("img")
                if not fn:
                    continue
                eslot = ex.get("slot", "decoction")
                tpage = (pp or tp or 1) if eslot == "plate" else (tp or pp or 1)
                key = f"{bid}:extra:{eidx}"
                st = state.get(key) or {}
                items.append({
                    "key": key,
                    "book_id": bid,
                    "name_zh": r["name_zh"],
                    "group_name": r["group_name"],
                    "origin_species": r["origin_species"] or "",
                    "slot": eslot,
                    "slot_zh": ("来源图" if eslot == "plate" else "饮片图") + f" #{eidx + 2}",
                    "extra_idx": eidx,
                    "filename": fn,
                    "label": ex.get("label") or Path(fn).stem,
                    "img_url": f"/atlas-img/{quote(fn)}?v={ver}",
                    "vol": vol,
                    "target_page": tpage,
                    "text_page": tp,
                    "plate_page": pp,
                    "done": st.get("status") == "ok",
                })
        all_herbs = [
            {
                "book_id": r["book_id"],
                "name_zh": r["name_zh"],
                "vol": r["vol"] or 1,
                "text_page": r["text_page"],
                "plate_page": r["plate_page"],
                "has_plate": bool(r["plate_img"]),
                "has_dec": bool(r["decoction_img"]),
            }
            for r in rows
        ]
        items.sort(key=lambda x: (x["vol"], x["target_page"], 0 if x["slot"] == "decoction" else 1, x["book_id"]))
        return {"total": len(items), "items": items, "all_herbs": all_herbs}


def make_handler(svc: HerbIDService):
    class Handler(BaseHTTPRequestHandler):
        def _vlm_enabled(self) -> bool:
            # Caddy sets X-Forwarded-Host on relayed requests, including requests from the public site.
            return (
                bool(svc.vlm_url)
                and self.client_address[0] in {"127.0.0.1", "::1"}
                and "X-Forwarded-Host" not in self.headers
            )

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
            elif p.path in {"/review", "/review.html"}:
                raw = (STATIC_DIR / "review.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p.path in {"/rename", "/rename.html"}:
                raw = (STATIC_DIR / "rename.html").read_bytes()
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
                self._json(200, {**svc.health(), "vlm_enabled": self._vlm_enabled()})
            elif p.path == "/v1/review/list":
                self._json(200, svc.review_list())
            elif p.path == "/v1/rename/items":
                self._json(200, svc.rename_items())
            elif p.path == "/v1/pdf/page":
                qs = parse_qs(p.query)
                try:
                    vol = int(qs.get("vol", ["1"])[0])
                    pg = int(qs.get("page", ["1"])[0])
                    raw = svc.render_pdf_page(vol, pg)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._json(404, {"error": f"{type(exc).__name__}: {exc}"})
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
                if p.path in {"/v1/identify", "/v1/identify_stream"} and not self._vlm_enabled():
                    body.update(use_vlm=False, force_vlm=False)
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
                elif p.path == "/v1/review/action":
                    self._json(200, svc.review_action(body))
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
