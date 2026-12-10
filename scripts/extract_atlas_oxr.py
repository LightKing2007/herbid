#!/usr/bin/env python3
"""Extract structured herb monographs and specimen/botanical images from the
6-volume《中国药典中药材及饮片彩色图鉴》PDFs using SoMark OXR API.

Pipeline:
  1. Split each PDF volume into <=8 MB chunks (max 25 pages/chunk) via macOS PDFKit.
  2. Submit each uncached chunk sequentially to https://free-oxr.somark.ai/api/v1/parse/async
     and cache raw JSON to data/atlas_oxr/raw_chunks/vol{v}/p{start}_{end}.json.
  3. Incrementally parse cached OXR JSON blocks into structured herb entries,
     crop high-res decoction & botanical plate images from local PDFs using OXR bboxes,
     match against data/herbid_kb.sqlite3, and write data/atlas_oxr/atlas_index.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_ROOT / "中国药典中药材及饮片彩色图鉴共6卷"
OUT_DIR = PROJECT_ROOT / "data" / "atlas_oxr"
RAW_DIR = OUT_DIR / "raw_chunks"
IMG_DIR = OUT_DIR / "images"
CHUNK_DIR = Path("/tmp/herbid_oxr_chunks")
SWIFT_CACHE = Path("/tmp/swift-cache")
KB_PATH = PROJECT_ROOT / "data" / "herbid_kb.sqlite3"
INDEX_PATH = OUT_DIR / "atlas_index.json"
EXTRAS_PATH = OUT_DIR / "atlas_extras.json"
MANIFEST_PATH = OUT_DIR / "parse_manifest.json"

OXR_BASE = "https://free-oxr.somark.ai/api/v1"

SECTION_TITLES = {
    "来源": "source",
    "植物形态": "plant_morphology",
    "动物形态": "plant_morphology",
    "性状特征": "appearance",
    "性味归经": "nature_flavor",
    "功能主治": "functions",
    "化学成分": "chemistry",
    "含测指标": "assay",
    "药理作用": "pharmacology",
    "用量用法": "dosage",
    "用法用量": "dosage",
    "贮藏": "storage",
    "注意": "caution",
}

PROC_PREFIXES = ("生", "熟", "炒", "炙", "酒", "醋", "盐", "姜", "蜜", "制", "法", "清", "燀", "煅", "煨", "蒸", "煮", "烫", "麸炒", "土炒", "米炒", "清炒", "焦", "炒焦", "炒黄")
PROC_SUFFIXES = ("切片", "饮片", "片", "炭", "段", "丝", "块", "粉", "霜", "尾", "仁", "肉", "皮", "根", "子", "叶", "花")

# Known OXR rare-character OCR normalizations -> canonical Chinese Pharmacopoeia name
ATLAS_OCR_FIXES = {
    "草鸟": "草乌",
    "白蘚": "白蔹",
    "粉草磷": "粉萆薢",
    "绵葦蘚": "绵萆薢",
    "稀盐草": "豨莶草",
    "篇蓄": "萹蓄",
    "菜蔵子": "莱菔子",
    "青箱子": "青葙子",
    "華澄茄": "毕澄茄",
    "萃芨": "荜茇",
    "斑蛰": "斑蝥",
    "桑螺蛸": "桑螵蛸",
    "海螺蛸": "海螵蛸",
    "土鳖萤虫": "土鳖虫",
    "艾片左旋龙脑": "艾片",
    "冰片合成龙脑": "冰片",
    "莞蔚子": "茺蔚子",
    "芫蔚子": "茺蔚子",
    "薪莫": "菥蓂",
    "千姜": "干姜",
    "山柰": "山奈",
    "白鼓": "白蔹",
    "绵華蘇": "绵萆薢",
    "词子": "诃子",
    "革菱": "荜茇",
    "革澄茄": "毕澄茄",
    "莱颠子": "莱菔子",
    "独一无二": "独一味",
    "川棟": "川楝",
    "苦参饮": "苦参",
}

# Source plant/animal name -> canonical monograph name when OXR drops the white-on-green banner
SOURCE_PLANT_TO_HERB = {
    "锡生藤": "亚乎奴",
    "青椒": "花椒",
    "阳春砂": "砂仁",
    "白花前胡": "前胡",
    "新疆紫草": "紫草",
    "马尾松": "松花粉",
    "银杏": "白果",
    "薏苡": "薏苡仁",
    "颠茄": "颠茄草",
}

# Canonical pharmacopoeia aliases / processed variants -> base atlas entry name
KB_ALIAS_MAP = {
    "山萸肉": "山茱萸",
    "白蔻": "豆蔻",
    "酒苁蓉": "肉苁蓉",
    "黑顺片": "附子",
    "白附片": "附子",
    "炮姜": "干姜",
    "虫草": "冬虫夏草",
    "枯矾": "白矾",
    "蕤仁rui": "蕤仁",
    "槐米": "槐花",
    "侧柏炭": "侧柏叶",
    "代赭石": "赭石",
    "白芥子": "芥子",
    "炒白芥子": "芥子",
    "盐益智仁": "益智",
}


def _clean_section_text(txt: str) -> str:
    s = txt
    s = re.sub(r"\\(?:mathrm|text|rm|bf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$([^$]+)\$", lambda m: re.sub(r"[_^{}\\]", "", m.group(1)), s)
    s = s.replace("\\%", "%").replace("\\_", "_").replace("\\ ", " ")
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    return s.strip()


def list_pdf_volumes() -> List[Tuple[int, Path]]:
    pdfs = sorted(p for p in PDF_DIR.iterdir() if p.suffix.lower() == ".pdf")
    vols: List[Tuple[int, Path]] = []
    for idx, p in enumerate(pdfs, start=1):
        m = re.search(r"第(\d+)卷", p.name)
        vol = int(m.group(1)) if m else idx
        vols.append((vol, p))
    vols.sort(key=lambda x: x[0])
    return vols


def split_pdfs_with_swift(vols: List[Tuple[int, Path]], max_pages: int = 25, max_mb: float = 8.0) -> List[Dict[str, Any]]:
    """Split PDFs into chunks guaranteed <= max_pages and <= max_mb using PDFKit."""
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    SWIFT_CACHE.mkdir(parents=True, exist_ok=True)
    spec = [{"vol": v, "path": str(p)} for v, p in vols]
    spec_file = CHUNK_DIR / "split_spec.json"
    out_file = CHUNK_DIR / "chunks_plan.json"
    spec_file.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")

    swift_code = r"""
import Foundation
import PDFKit

let args = CommandLine.arguments
let specPath = args[1]
let chunkDir = args[2]
let outPath = args[3]
let maxPages = Int(args[4]) ?? 25
let maxBytes = Int((Double(args[5]) ?? 8.0) * 1024.0 * 1024.0)

let data = try Data(contentsOf: URL(fileURLWithPath: specPath))
let vols = try JSONSerialization.jsonObject(with: data) as! [[String: Any]]
var plan: [[String: Any]] = []

for item in vols {
    let vol = item["vol"] as! Int
    let path = item["path"] as! String
    guard let doc = PDFDocument(url: URL(fileURLWithPath: path)) else { continue }
    let total = doc.pageCount
    var start = 0
    while start < total {
        var step = min(maxPages, total - start)
        var savedPath = ""
        var fileSize = 0
        while step >= 5 {
            let end = start + step
            let outPdf = "\(chunkDir)/vol\(vol)_p\(start + 1)_\(end).pdf"
            if FileManager.default.fileExists(atPath: outPdf),
               let attrs = try? FileManager.default.attributesOfItem(atPath: outPdf),
               let sz = attrs[.size] as? Int, sz > 0 && sz <= maxBytes {
                savedPath = outPdf
                fileSize = sz
                break
            }
            let sub = PDFDocument()
            for i in start..<end {
                if let p = doc.page(at: i) { sub.insert(p, at: sub.pageCount) }
            }
            sub.write(toFile: outPdf)
            let attrs = try FileManager.default.attributesOfItem(atPath: outPdf)
            let sz = attrs[.size] as? Int ?? 0
            if sz <= maxBytes || step == 5 {
                savedPath = outPdf
                fileSize = sz
                break
            }
            try? FileManager.default.removeItem(atPath: outPdf)
            step = max(5, step - 5)
        }
        plan.append([
            "vol": vol,
            "start": start + 1,
            "end": start + step,
            "pages": step,
            "pdf_path": savedPath,
            "size_mb": Double(fileSize) / 1048576.0
        ])
        start += step
    }
}
let outData = try JSONSerialization.data(withJSONObject: plan, options: [.prettyPrinted])
try outData.write(to: URL(fileURLWithPath: outPath))
print("SPLIT_OK chunks=\(plan.count)")
"""
    script_path = CHUNK_DIR / "split_pdfs.swift"
    script_path.write_text(swift_code, encoding="utf-8")
    subprocess.run(
        [
            "swift", "-module-cache-path", str(SWIFT_CACHE),
            str(script_path), str(spec_file), str(CHUNK_DIR), str(out_file),
            str(max_pages), str(max_mb),
        ],
        check=True,
    )
    return json.loads(out_file.read_text(encoding="utf-8"))


def oxr_parse_chunk(pdf_path: Path, timeout_sec: int = 360) -> Dict[str, Any]:
    """Submit a single PDF chunk to OXR async API and poll until completion."""
    for attempt in range(1, 5):
        try:
            submit_raw = subprocess.check_output(
                [
                    "curl", "-sS", "--max-time", "180",
                    "-X", "POST", f"{OXR_BASE}/parse/async",
                    "-F", f"file=@{pdf_path}",
                    "-F", "output_formats=json",
                ],
                text=True,
            )
            submit = json.loads(submit_raw)
        except Exception as exc:
            if attempt < 4:
                wait = 15 * attempt
                print(f"  [OXR] Submit error ({exc}), retrying in {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
        code = submit.get("code")
        if code == 0:
            tid = submit["data"]["task_id"]
            break
        msg = str(submit.get("message", ""))
        if "already in progress" in msg.lower() and attempt < 4:
            wait = 20 * attempt
            print(f"  [OXR] Busy ({msg}), waiting {wait}s...", flush=True)
            time.sleep(wait)
            continue
        raise RuntimeError(f"OXR submit failed: code={code} msg={msg}")
    else:
        raise RuntimeError("OXR submit exhausted retries")

    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        time.sleep(4)
        chk_raw = subprocess.check_output(
            [
                "curl", "-sS", "--max-time", "60",
                "-X", "POST", f"{OXR_BASE}/parse/async_check",
                "-F", f"task_id={tid}",
            ],
            text=True,
        )
        chk = json.loads(chk_raw)
        if chk.get("code") != 0:
            raise RuntimeError(f"OXR check failed: {chk}")
        data = chk.get("data") or {}
        status = data.get("status")
        if status == "SUCCESS":
            return chk
        if status in ("FAILED", "ERROR"):
            raise RuntimeError(f"OXR task failed: {data.get('error')}")
    raise TimeoutError(f"OXR task {tid} timed out after {timeout_sec}s")


def clean_herb_title(raw: str) -> str:
    s = (raw or "").strip()
    # Cut off after '>' or Latin name if joined on one line (e.g. "半夏>PINELLIAE RHIZOMA")
    s = re.split(r"[>›»]|[A-Za-z]{3,}", s, maxsplit=1)[0]
    s = re.sub(r"[^\u4e00-\u9fff]+", "", s).strip()
    return ATLAS_OCR_FIXES.get(s, s)


_BRACKET_CAP_RE = re.compile(r"【([^】]{1,28})】")


def _clean_caption_label(raw: str) -> str:
    """Clean a 【...】 caption into a canonical Chinese filename stem."""
    s = (raw or "").strip()
    s = re.sub(r"[【】\[\]|｜\s/\\:*?\"<>]+", "", s)
    s = re.sub(r"[^\u4e00-\u9fff0-9A-Za-z（）()·\-]+", "", s)
    if s.endswith("饮片"):
        base = clean_herb_title(s[:-2])
        return f"{base}饮片" if base else s
    fixed = ATLAS_OCR_FIXES.get(s)
    if fixed:
        return fixed
    # Also fix rare-char prefix if clean_herb_title normalizes it
    pure = re.sub(r"[^\u4e00-\u9fff]+", "", s)
    if pure in ATLAS_OCR_FIXES:
        return ATLAS_OCR_FIXES[pure]
    return s


def _extract_page_captions(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract all 【...】 captions with their bboxes from a page's OXR blocks."""
    out: List[Dict[str, Any]] = []
    for b in blocks:
        if b.get("type") == "Picture" or not b.get("bbox"):
            continue
        txt = (b.get("content") or "").strip()
        if not txt or any(k in txt for k in ("书名=", "图鉴", "编后语", "图书在版编目")):
            continue
        matches = _BRACKET_CAP_RE.findall(txt)
        if matches:
            for m in matches:
                lbl = _clean_caption_label(m)
                if lbl and len(lbl) <= 20:
                    out.append({"label": lbl, "bbox": b["bbox"], "is_dec": lbl.endswith("饮片")})
        elif "饮片" in txt and (b.get("type") == "Caption" or "【" in txt or "】" in txt) and len(txt) <= 22:
            lbl = _clean_caption_label(txt)
            if lbl and len(lbl) <= 20:
                out.append({"label": lbl, "bbox": b["bbox"], "is_dec": True})
    return out


def _bbox_edge_dist(a: List[float], b: List[float], pw: float, ph: float) -> float:
    """Normalized edge-to-edge Euclidean distance between two bboxes (works above, below, left, right)."""
    dx = max(0.0, a[0] - b[2], b[0] - a[2]) / pw
    dy = max(0.0, a[1] - b[3], b[1] - a[3]) / ph
    return (dx * dx + dy * dy) ** 0.5


def _infer_plate_label_from_source(ent: Dict[str, Any], fallback: str) -> str:
    """When OXR swallowed the 【...】 caption inside a full-page Picture bbox,
    recover the exact species name printed beside the figure from 来源."""
    src = (ent.get("sections") or {}).get("source") or ""
    m = re.search(r"(?:植物|动物|真菌|藻类)([\u4e00-\u9fff]{2,6})(?=[A-Za-z（(、或的])", src)
    if m:
        sp = m.group(1).strip()
        if is_valid_herb_name(sp):
            return sp
    return fallback
def _nearest_caption(pic_bb: List[float], caps: List[Dict[str, Any]], pw: float, ph: float, want_dec: Optional[bool] = None, max_dist: float = 0.40) -> Optional[Dict[str, Any]]:
    cands = [c for c in caps if want_dec is None or c["is_dec"] == want_dec]
    if not cands:
        return None
    best = min(cands, key=lambda c: _bbox_edge_dist(pic_bb, c["bbox"], pw, ph))
    if _bbox_edge_dist(pic_bb, best["bbox"], pw, ph) <= max_dist:
        return best
    return None


def is_valid_herb_name(s: str) -> bool:
    if not s or len(s) < 1 or len(s) > 10:
        return False
    if s in SECTION_TITLES or s in {"卷", "序", "目录", "索引", "前言", "正文", "附录"}:
        return False
    if any(k in s for k in ("笔画", "目录", "索引", "药典", "图鉴", "凡例", "附录", "编委会")):
        return False
    return bool(re.fullmatch(r"[\u4e00-\u9fff]+", s))


def _load_kb_herbs() -> List[Dict[str, Any]]:
    conn = sqlite3.connect(KB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT herb_id, name_zh, part_code, processing_method FROM herbs").fetchall()]
    conn.close()
    return rows


def _infer_part_from_source(name: str, src: str) -> Tuple[str, str]:
    s = (src or "")[:120]
    if any(k in s for k in ("动物", "昆虫", "贝壳", "胆结石", "鳞片", "分泌物", "胎盘", "输卵管", "卵鞘", "体", "蛇")) or any(k in name for k in ("牛黄", "麝香", "穿山甲", "海龙", "蛤蟆油", "紫河车", "珍珠", "蜂蜜", "蜂蜡", "蜂胶")):
        if any(k in name for k in ("蜂蜜", "蜂蜡", "蜂胶")):
            return "08", "菌藻树脂及其他"
        return "09", "动物类"
    if any(k in s for k in ("矿物", "硫酸盐", "硫化物", "碳酸盐", "氧化物")) or any(k in name for k in ("皂矾", "西瓜霜")):
        return "10", "矿物类"
    if any(k in s for k in ("树脂", "真菌", "子实体", "菌核", "藻", "加工品")) or any(k in name for k in ("云芝", "枫香脂", "苏合香", "阿魏")):
        return "08", "菌藻树脂及其他"
    if any(k in s for k in ("树皮", "根皮", "干皮", "枝皮")) or name.endswith("皮"):
        return "06", "皮类"
    if any(k in s for k in ("干燥花", "花蕾", "花序", "花柱", "花粉")) or name.endswith(("花", "蕊")):
        return "04", "花类"
    if any(k in s for k in ("干燥叶", "叶片")) or name.endswith("叶"):
        return "05", "叶类"
    if any(k in s for k in ("藤茎", "带叶茎枝", "心材", "枝", "木部", "干燥茎")) or name.endswith(("藤", "枝", "木", "茎")):
        return "07", "茎木类"
    if any(k in s for k in ("果实", "种子", "果穗", "果皮", "种仁", "果核", "成熟果")) or name.endswith(("子", "果", "仁", "枣", "角", "核")):
        return "02", "果实种子类"
    if any(k in s for k in ("全草", "地上部分", "全株")) or name.endswith(("草", "莲")):
        return "03", "全草类"
    if any(k in s for k in ("根茎", "干燥根", "块根", "块茎", "鳞茎", "球茎")) or name.endswith(("参", "根", "连", "乌", "母", "术", "黄", "芪", "菖蒲", "山药")):
        return "01", "根及根茎类"
    return "03", "全草类"


def parse_all_cached_chunks() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Parse all cached OXR JSON chunks into structured herb entries + crop jobs."""
    entries: Dict[str, Dict[str, Any]] = {}
    crop_jobs: List[Dict[str, Any]] = []

    if not RAW_DIR.is_dir():
        return entries, [], crop_jobs

    kb_herbs = _load_kb_herbs()
    kb_names = {h["name_zh"] for h in kb_herbs}

    vol_dirs = sorted(RAW_DIR.glob("vol*"), key=lambda p: int(re.sub(r"\D", "", p.name) or "0"))
    for vdir in vol_dirs:
        vol = int(re.sub(r"\D", "", vdir.name) or "0")
        chunks = sorted(
            vdir.glob("p*_*.json"),
            key=lambda p: int(re.search(r"p(\d+)_", p.name).group(1)),
        )
        # Flatten pages in volume order
        pages: List[Tuple[int, Dict[str, Any]]] = []
        for cp in chunks:
            m = re.search(r"p(\d+)_(\d+)\.json$", cp.name)
            if not m:
                continue
            start_p = int(m.group(1))
            try:
                raw = json.loads(cp.read_text(encoding="utf-8"))
            except Exception:
                continue
            oxr_pages = raw.get("data", {}).get("result", {}).get("outputs", {}).get("json", {}).get("pages", [])
            for idx, pg in enumerate(oxr_pages):
                pages.append((start_p + idx, pg))

        last_herb: Optional[str] = None
        last_text_page: Optional[int] = None
        prev_page: Optional[int] = None
        text_page_to_herb: Dict[int, str] = {}

        for p_idx, (page_num, pg) in enumerate(pages):
            if prev_page is not None and page_num != prev_page + 1:
                last_herb = None
                last_text_page = None
            prev_page = page_num

            blocks = pg.get("blocks") or []
            ps = pg.get("page_size") or {"w": 1000, "h": 1400}
            pw = float(ps.get("w") or 1000)
            ph = float(ps.get("h") or 1400)

            section_names = [clean_herb_title(b.get("content", "")) for b in blocks if b.get("type") in ("Title", "Text")]
            section_hits = sum(1 for s in section_names if s in SECTION_TITLES)
            has_source = "来源" in section_names

            title_cand = ""
            latin_cand = ""
            for b in blocks:
                bb = b.get("bbox") or [0, 0, 0, 0]
                ny1 = bb[1] / ph
                nx1 = bb[0] / pw
                txt = (b.get("content") or "").strip()
                if ny1 < 0.20 and nx1 < 0.48 and b.get("type") in ("Title", "Text"):
                    c = clean_herb_title(txt)
                    if is_valid_herb_name(c) and not title_cand:
                        title_cand = c
                if ny1 < 0.22 and re.search(r"[A-Z]{4,}", txt) and not latin_cand:
                    latin_cand = re.sub(r"[^A-Z\s\-]", "", txt).strip()

            # Fallback title recovery when OXR missed the white-on-dark-green banner on a monograph page
            if has_source and not title_cand:
                # 1) Same-page 【XXX饮片】 caption
                for b in blocks:
                    txt = (b.get("content") or "").strip()
                    if "饮片" in txt and ("【" in txt or "】" in txt or b.get("type") == "Caption"):
                        c = clean_herb_title(txt.replace("饮片", ""))
                        if is_valid_herb_name(c):
                            title_cand = c
                            break
                # 2) Next page's 【XXX饮片】 or 【XXX】 caption (if consecutive page)
                if not title_cand and p_idx + 1 < len(pages) and pages[p_idx + 1][0] == page_num + 1:
                    nxt_blocks = pages[p_idx + 1][1].get("blocks") or []
                    for nb in nxt_blocks:
                        ntxt = (nb.get("content") or "").strip()
                        if "饮片" in ntxt:
                            c = clean_herb_title(ntxt.replace("饮片", ""))
                            if is_valid_herb_name(c):
                                title_cand = c
                                break
                    if not title_cand:
                        for nb in nxt_blocks:
                            ntxt = (nb.get("content") or "").strip()
                            if "【" in ntxt or "】" in ntxt:
                                c = clean_herb_title(ntxt)
                                if is_valid_herb_name(c) and c in kb_names:
                                    title_cand = c
                                    break
                # 3) Match known KB herb name inside the 来源 text ("本品为...植物XXX...")
                if not title_cand:
                    src_txt = ""
                    for bi, b in enumerate(blocks):
                        if clean_herb_title(b.get("content", "")) == "来源" and bi + 1 < len(blocks):
                            src_txt = blocks[bi + 1].get("content", "")
                            break
                    m_plant = re.search(r"(?:植物|动物|真菌|矿物)([\u4e00-\u9fff]{1,6})", src_txt)
                    if m_plant:
                        cand_p = m_plant.group(1)
                        # Check explicit source-plant -> herb map first
                        mapped = ""
                        for sp, hn in SOURCE_PLANT_TO_HERB.items():
                            if cand_p.startswith(sp) and len(sp) > len(mapped):
                                mapped = hn
                        if mapped:
                            title_cand = mapped
                        else:
                            # Prefer longest KB herb prefix match
                            best_m = ""
                            for kn in kb_names:
                                if cand_p.startswith(kn) and len(kn) > len(best_m):
                                    best_m = kn
                            if best_m:
                                title_cand = best_m

            # A new monograph page always has '来源' (except synthetic chemicals like 冰片(合成龙脑) which start with 性状特征)
            is_monograph = has_source or (title_cand == "冰片" and section_hits >= 3)

            if is_monograph:
                if not title_cand:
                    # Unidentified new monograph page: NEVER attach to previous herb!
                    last_herb = None
                    last_text_page = None
                    continue

                last_herb = title_cand
                last_text_page = page_num
                text_page_to_herb[page_num] = title_cand
                ent = entries.setdefault(title_cand, {
                    "name": title_cand,
                    "latin_name": "",
                    "vol": vol,
                    "text_page": page_num,
                    "plate_page": None,
                    "sections": {},
                    "decoction_bbox": None,
                    "decoction_page": None,
                    "decoction_label": None,
                    "plate_bbox": None,
                    "plate_label": None,
                    "plate_page_size": None,
                })
                if latin_cand and not ent["latin_name"]:
                    ent["latin_name"] = latin_cand

                cur_sec: Optional[str] = None
                for b in blocks:
                    txt = (b.get("content") or "").strip()
                    if not txt or b.get("type") == "Picture":
                        continue
                    c = clean_herb_title(txt)
                    if c in SECTION_TITLES:
                        cur_sec = SECTION_TITLES[c]
                        continue
                    if cur_sec and b.get("type") in ("Text", "Title"):
                        if "笔画" in txt and len(txt) <= 5:
                            continue
                        if re.fullmatch(r"【[^】]{1,16}】", txt):
                            continue
                        txt_clean = _clean_section_text(txt)
                        prev = ent["sections"].get(cur_sec, "")
                        ent["sections"][cur_sec] = (prev + "\n" + txt_clean).strip() if prev else txt_clean

                # Some text pages ALSO contain embedded 【XXX饮片】 (and occasionally source) Picture(s)!
                page_caps = _extract_page_captions(blocks)
                pics = [
                    b for b in blocks
                    if b.get("type") == "Picture" and b.get("bbox")
                    and b["bbox"][1] / ph > 0.16
                    and (b["bbox"][2] - b["bbox"][0]) / pw > 0.15
                    and (b["bbox"][3] - b["bbox"][1]) / ph > 0.10
                ]
                dec_caps = [c for c in page_caps if c["is_dec"]]
                non_dec_caps = [c for c in page_caps if not c["is_dec"]]
                dec_cap_obj = dec_caps[0] if dec_caps else None
                self_cap_obj = next((c for c in non_dec_caps if clean_herb_title(c["label"]) == title_cand), None)

                if len(pics) >= 2:
                    if dec_cap_obj is not None:
                        dec_p = min(pics, key=lambda p: _bbox_edge_dist(p["bbox"], dec_cap_obj["bbox"], pw, ph))
                        dec_lbl = dec_cap_obj["label"]
                    else:
                        # Stacked 2 pictures in right column without separate OXR captions (e.g. 马齿苋 V1 P133): bottom = decoction, top = source
                        pics_by_y = sorted(pics, key=lambda p: p["bbox"][1])
                        dec_p = pics_by_y[-1]
                        dec_lbl = f"{title_cand}饮片"
                    bb = dec_p["bbox"]
                    ent["decoction_bbox"] = [bb[0] / pw, bb[1] / ph, bb[2] / pw, bb[3] / ph]
                    ent["decoction_page"] = page_num
                    ent["decoction_vol"] = vol
                    ent["decoction_label"] = dec_lbl
                    other_p = next((p for p in pics if p is not dec_p), None)
                    if other_p is not None and not ent.get("plate_bbox"):
                        obb = other_p["bbox"]
                        nc = _nearest_caption(obb, non_dec_caps, pw, ph)
                        ent["plate_bbox"] = [obb[0] / pw, obb[1] / ph, obb[2] / pw, obb[3] / ph]
                        ent["plate_page"] = page_num
                        ent["plate_vol"] = vol
                        ent["plate_label"] = nc["label"] if nc else title_cand
                elif len(pics) == 1:
                    bb = pics[0]["bbox"]
                    nc = _nearest_caption(bb, page_caps, pw, ph)
                    ent["decoction_bbox"] = [bb[0] / pw, bb[1] / ph, bb[2] / pw, bb[3] / ph]
                    ent["decoction_page"] = page_num
                    ent["decoction_vol"] = vol
                    ent["decoction_label"] = nc["label"] if nc else f"{title_cand}饮片"
                elif dec_cap_obj is not None:
                    # OXR emitted 【XXX饮片】 caption on text page without a Picture block (e.g. 太子参 V2 P14)
                    cy1, cy2 = dec_cap_obj["bbox"][1] / ph, dec_cap_obj["bbox"][3] / ph
                    if cy2 < 0.80:
                        ent["decoction_bbox"] = [0.52, min(cy2, 0.77), 0.95, 0.96]
                    else:
                        ent["decoction_bbox"] = [0.52, 0.68, 0.95, max(cy1, 0.88)]
                    ent["decoction_page"] = page_num
                    ent["decoction_vol"] = vol
                    ent["decoction_label"] = dec_cap_obj["label"]
                elif self_cap_obj is not None and self_cap_obj["bbox"][1] / ph > 0.70:
                    # OXR emitted 【<herb>】 caption on text page without a Picture block (e.g. 藏菖蒲 V6 P161)
                    cy1 = self_cap_obj["bbox"][1] / ph
                    ent["plate_bbox"] = [0.52, 0.68, 0.95, min(cy1, 0.94)]
                    ent["plate_page"] = page_num
                    ent["plate_vol"] = vol
                    ent["plate_label"] = self_cap_obj["label"]
            else:
                # Color Plate page (or continuation+plate page paired with immediately preceding monograph)
                page_txt_all = " ".join((b.get("content") or "") for b in blocks)
                if any(k in page_txt_all for k in ("书名=", "编后语", "中药在我国有数千年的悠久历史", "图书在版编目")):
                    continue
                pics = [b for b in blocks if b.get("type") == "Picture" and b.get("bbox")]
                captions = [b for b in blocks if b.get("type") in ("Caption", "Text", "Title") and b.get("bbox")]
                decoction_cap_bb = None
                dec_herb_name = None
                plate_herb_names: List[str] = []
                for cap in captions:
                    txt = (cap.get("content") or "").strip()
                    if "书名=" in txt or "图鉴" in txt:
                        continue
                    if "饮片" in txt:
                        decoction_cap_bb = cap["bbox"]
                        c = clean_herb_title(txt.replace("饮片", ""))
                        if is_valid_herb_name(c):
                            dec_herb_name = c
                    elif "【" in txt or "】" in txt:
                        c = clean_herb_title(txt)
                        if is_valid_herb_name(c) and c not in plate_herb_names:
                            plate_herb_names.append(c)

                plate_herb_name = plate_herb_names[0] if plate_herb_names else None
                # Fallback when OXR omits the full-page Picture block on a pure botanical plate page
                if not pics and page_num >= 5 and (dec_herb_name or plate_herb_name):
                    pics = [{"type": "Picture", "bbox": [0.04 * pw, 0.04 * ph, 0.96 * pw, 0.94 * ph]}]
                if not pics:
                    continue

                # Pair plate page with its corresponding monograph text_page.
                # Note: In the scanned PDFs, Vol 4 (p8..p136) and Vol 5 (p83..p111) have plates shifted by +3 pages
                # relative to their monograph text_page; everywhere else plates follow immediately (+1 page).
                is_shift3 = (vol == 4 and 8 <= page_num <= 136) or (vol == 5 and 83 <= page_num <= 111)
                expected_tp = page_num - 3 if is_shift3 else page_num - 1
                paired = text_page_to_herb.get(expected_tp)
                cap_name = dec_herb_name or plate_herb_name
                paired_src = (entries.get(paired, {}).get("sections", {}).get("source") or "") if paired else ""

                def _is_distinct_herb(a: str, b: str) -> bool:
                    return a != b and (a not in b) and (b not in a)

                # Sanity check for shifted plate pages (e.g. Vol 4/5):
                target_herb = None
                if dec_herb_name and (dec_herb_name in kb_names or dec_herb_name in entries):
                    if not paired or _is_distinct_herb(paired, dec_herb_name):
                        target_herb = dec_herb_name
                if not target_herb and plate_herb_names:
                    for phn in plate_herb_names:
                        if (phn in kb_names or phn in entries) and (not paired or (_is_distinct_herb(paired, phn) and phn not in paired_src)):
                            target_herb = phn
                            break
                if not target_herb and plate_herb_names:
                    # Match botanical source caption (e.g. 【草珊瑚】->肿节风, 【羊踯躅】->闹羊花, 【北乌头】->草乌, 【金乌贼】->海螵蛸)
                    # against recent monographs in the same volume (within 4 pages)
                    if not (paired and any(phn in paired_src for phn in plate_herb_names)):
                        recent_matches = []
                        for ename, eobj in entries.items():
                            tp = eobj.get("text_page")
                            if eobj.get("vol") == vol and tp is not None and 0 < page_num - tp <= 4:
                                esrc = eobj.get("sections", {}).get("source") or ""
                                if any(phn in esrc for phn in plate_herb_names):
                                    recent_matches.append((page_num - tp, ename))
                        if recent_matches:
                            recent_matches.sort()
                            target_herb = recent_matches[0][1]
                if not target_herb:
                    target_herb = paired or cap_name

                if not target_herb or not is_valid_herb_name(target_herb):
                    continue
                ent = entries.setdefault(target_herb, {
                    "name": target_herb,
                    "latin_name": "",
                    "vol": vol,
                    "text_page": None,
                    "plate_page": page_num,
                    "sections": {},
                    "decoction_bbox": None,
                    "decoction_page": None,
                    "decoction_label": None,
                    "plate_bbox": None,
                    "plate_label": None,
                })
                ent["plate_page"] = page_num
                ent["plate_vol"] = vol

                # If this continuation+plate page also has overflow sections (性味归经/功能主治/用量用法/贮藏), append them!
                if section_hits >= 1 and target_herb == paired:
                    cur_sec = None
                    for b in blocks:
                        txt = (b.get("content") or "").strip()
                        if not txt or b.get("type") == "Picture":
                            continue
                        c = clean_herb_title(txt)
                        if c in SECTION_TITLES:
                            cur_sec = SECTION_TITLES[c]
                            continue
                        if cur_sec and b.get("type") in ("Text", "Title"):
                            if "笔画" in txt and len(txt) <= 5:
                                continue
                            if re.fullmatch(r"【[^】]{1,16}】", txt):
                                continue
                            txt_clean = _clean_section_text(txt)
                            prev = ent["sections"].get(cur_sec, "")
                            if txt_clean and txt_clean not in prev:
                                ent["sections"][cur_sec] = (prev + "\n" + txt_clean).strip() if prev else txt_clean

                valid_pics = [
                    b for b in pics
                    if (b["bbox"][2] - b["bbox"][0]) / pw > 0.18
                    and (b["bbox"][3] - b["bbox"][1]) / ph > 0.12
                ]
                if not valid_pics:
                    continue

                page_caps = _extract_page_captions(blocks)
                dec_cap_list = [c for c in page_caps if c["is_dec"]]
                non_dec_cap_list = [c for c in page_caps if not c["is_dec"]]

                dec_pic = None
                if decoction_cap_bb is not None and len(valid_pics) >= 1:
                    # A framed decoction inset is never a full-page botanical plate (height < 0.55 * ph)
                    cands_dec = [b for b in valid_pics if (b["bbox"][3] - b["bbox"][1]) / ph < 0.55]
                    if len(valid_pics) >= 2 and cands_dec:
                        by_area = sorted(valid_pics, key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))
                        smaller = [b for b in by_area[:-1] if (b["bbox"][3] - b["bbox"][1]) / ph < 0.55]
                        if smaller:
                            cands_dec = smaller
                    if cands_dec:
                        dec_pic = min(cands_dec, key=lambda p: _bbox_edge_dist(p["bbox"], decoction_cap_bb, pw, ph))
                elif len(valid_pics) >= 2 and not ent.get("decoction_bbox"):
                    areas = sorted(valid_pics, key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))
                    if (areas[0]["bbox"][3] - areas[0]["bbox"][1]) / ph < 0.45:
                        dec_pic = areas[0]

                if dec_pic is not None:
                    bb = dec_pic["bbox"]
                    nc = _nearest_caption(bb, dec_cap_list, pw, ph) or (dec_cap_list[0] if dec_cap_list else None)
                    ent["decoction_bbox"] = [bb[0] / pw, bb[1] / ph, bb[2] / pw, bb[3] / ph]
                    ent["decoction_page"] = page_num
                    ent["decoction_vol"] = vol
                    ent["decoction_label"] = nc["label"] if nc else f"{target_herb}饮片"
                elif decoction_cap_bb is not None and len(valid_pics) == 1 and not ent.get("decoction_bbox"):
                    # Single picture on a page explicitly captioned 【XXX饮片】 (e.g. 冰片/苦参/草豆蔻)
                    bb = valid_pics[0]["bbox"]
                    if (bb[3] - bb[1]) / ph < 0.65:
                        nc = _nearest_caption(bb, dec_cap_list, pw, ph) or (dec_cap_list[0] if dec_cap_list else None)
                        ent["decoction_bbox"] = [bb[0] / pw, bb[1] / ph, bb[2] / pw, bb[3] / ph]
                        ent["decoction_page"] = page_num
                        ent["decoction_vol"] = vol
                        ent["decoction_label"] = nc["label"] if nc else f"{target_herb}饮片"
                    elif dec_cap_list:
                        # Save the 【XXX饮片】 label for inset-cropping from this merged plate
                        ent["inset_decoction_label"] = dec_cap_list[0]["label"]

                rem = [p for p in valid_pics if p is not dec_pic] or valid_pics
                main_pic = max(rem, key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))
                if main_pic is not dec_pic or len(valid_pics) == 1:
                    bb = main_pic["bbox"]
                    nc = _nearest_caption(bb, non_dec_cap_list, pw, ph) or (non_dec_cap_list[0] if non_dec_cap_list else None)
                    ent["plate_bbox"] = [bb[0] / pw, bb[1] / ph, bb[2] / pw, bb[3] / ph]
                    ent["plate_page"] = page_num
                    ent["plate_vol"] = vol
                    ent["plate_label"] = nc["label"] if nc else _infer_plate_label_from_source(ent, target_herb)

    # Explicit monograph refinement: 【三角帆蚌】 plate (V4 P106) belongs to 珍珠母, while 珍珠 displays its decoction image (【珍珠饮片】)
    if "珍珠" in entries and "珍珠母" in entries and entries["珍珠"].get("plate_label") == "三角帆蚌":
        entries["珍珠母"]["plate_bbox"] = entries["珍珠"]["plate_bbox"]
        entries["珍珠母"]["plate_page"] = entries["珍珠"]["plate_page"]
        entries["珍珠母"]["plate_vol"] = entries["珍珠"].get("plate_vol", entries["珍珠"]["vol"])
        entries["珍珠母"]["plate_label"] = entries["珍珠"]["plate_label"]
        entries["珍珠"]["plate_bbox"] = None
        entries["珍珠"]["plate_page"] = None
        entries["珍珠"]["plate_label"] = None

    # Match against SQLite KB (already loaded above)

    by_exact = {k: v for k, v in entries.items()}

    def find_atlas_match(name_zh: str) -> Tuple[Optional[Dict[str, Any]], str]:
        if name_zh in by_exact:
            return by_exact[name_zh], "exact"
        if name_zh in KB_ALIAS_MAP and KB_ALIAS_MAP[name_zh] in by_exact:
            base = KB_ALIAS_MAP[name_zh]
            return by_exact[base], ("exact" if name_zh == "蕤仁rui" else f"base:{base}")
        # Strip processing prefixes
        for pre in sorted(PROC_PREFIXES, key=len, reverse=True):
            if name_zh.startswith(pre) and len(name_zh) > len(pre):
                cand = name_zh[len(pre):]
                if cand in by_exact:
                    return by_exact[cand], f"base:{cand}"
                if cand in KB_ALIAS_MAP and KB_ALIAS_MAP[cand] in by_exact:
                    base = KB_ALIAS_MAP[cand]
                    return by_exact[base], f"base:{base}"
        # Strip processing suffixes
        for suf in sorted(PROC_SUFFIXES, key=len, reverse=True):
            if name_zh.endswith(suf) and len(name_zh) > len(suf):
                cand = name_zh[:-len(suf)]
                if cand in by_exact:
                    return by_exact[cand], f"base:{cand}"
        return None, ""

    # Allocate unique human-readable filenames based on 【...】 caption labels
    # Keyed by (vol, page, kind, bbox_key) so multiple KB variants sharing the same atlas picture reuse the same file
    key_to_fname: Dict[Tuple[int, int, str, Tuple[int, ...]], str] = {}
    used_fnames: set[str] = set()

    def _alloc_fname(vol: int, page: int, kind: str, bbox: List[float], label: str) -> str:
        bkey = tuple(int(round(x * 100)) for x in bbox)
        ukey = (vol, page, kind, bkey)
        if ukey in key_to_fname:
            return key_to_fname[ukey]
        stem = _clean_caption_label(label) or f"v{vol}_p{page}_{kind}"
        cand = f"{stem}.jpg"
        seq = 2
        while cand in used_fnames:
            cand = f"{stem}_{seq}.jpg"
            seq += 1
        used_fnames.add(cand)
        key_to_fname[ukey] = cand
        return cand

    atlas_index: Dict[str, Any] = {}
    matched_atlas_names = set()
    for h in kb_herbs:
        hid = h["herb_id"]
        match, mode = find_atlas_match(h["name_zh"])
        if not match:
            continue
        matched_atlas_names.add(match["name"])
        item: Dict[str, Any] = {
            "herb_id": hid,
            "atlas_name": match["name"],
            "match_mode": mode,
            "latin_name": match.get("latin_name", ""),
            "vol": match.get("vol"),
            "text_page": match.get("text_page"),
            "plate_page": match.get("plate_page"),
            "sections": match.get("sections", {}),
            "decoction_img": None,
            "decoction_label": None,
            "plate_img": None,
            "plate_label": None,
        }
        if match.get("inset_decoction_label"):
            item["inset_decoction_label"] = match["inset_decoction_label"]
        if match.get("decoction_bbox") and match.get("decoction_page"):
            dvol = match.get("decoction_vol", match["vol"])
            dlbl = match.get("decoction_label") or f"{match['name']}饮片"
            fname = _alloc_fname(dvol, match["decoction_page"], "dec", match["decoction_bbox"], dlbl)
            item["decoction_img"] = fname
            item["decoction_label"] = dlbl
            crop_jobs.append({
                "vol": dvol,
                "page": match["decoction_page"],
                "bbox": match["decoction_bbox"],
                "out": str(IMG_DIR / fname),
                "max_side": 760,
            })
        if match.get("plate_bbox") and match.get("plate_page"):
            pvol = match.get("plate_vol", match["vol"])
            plbl = match.get("plate_label") or match["name"]
            fname = _alloc_fname(pvol, match["plate_page"], "plate", match["plate_bbox"], plbl)
            item["plate_img"] = fname
            item["plate_label"] = plbl
            crop_jobs.append({
                "vol": pvol,
                "page": match["plate_page"],
                "bbox": match["plate_bbox"],
                "out": str(IMG_DIR / fname),
                "max_side": 920,
            })
        atlas_index[hid] = item

    # Also collect extra herbs from the 6-volume atlas that aren't in SQLite KB
    atlas_extras: List[Dict[str, Any]] = []
    extra_seq = 0
    for name, ent in sorted(entries.items(), key=lambda kv: (kv[1].get("vol") or 99, kv[1].get("text_page") or 999)):
        if name in matched_atlas_names:
            continue
        if not ent.get("text_page") or not ent.get("sections", {}).get("source"):
            continue
        extra_seq += 1
        pcode, pcat = _infer_part_from_source(name, ent["sections"].get("source", ""))
        eid = f"AT-{pcode}-{extra_seq:03d}"
        eitem: Dict[str, Any] = {
            "herb_id": eid,
            "atlas_name": name,
            "part_code": pcode,
            "part_category": pcat,
            "latin_name": ent.get("latin_name", ""),
            "vol": ent.get("vol"),
            "text_page": ent.get("text_page"),
            "plate_page": ent.get("plate_page"),
            "sections": ent.get("sections", {}),
            "decoction_img": None,
            "decoction_label": None,
            "plate_img": None,
            "plate_label": None,
        }
        if ent.get("inset_decoction_label"):
            eitem["inset_decoction_label"] = ent["inset_decoction_label"]
        if ent.get("decoction_bbox") and ent.get("decoction_page"):
            dvol = ent.get("decoction_vol", ent["vol"])
            dlbl = ent.get("decoction_label") or f"{name}饮片"
            fname = _alloc_fname(dvol, ent["decoction_page"], "dec", ent["decoction_bbox"], dlbl)
            eitem["decoction_img"] = fname
            eitem["decoction_label"] = dlbl
            crop_jobs.append({
                "vol": dvol,
                "page": ent["decoction_page"],
                "bbox": ent["decoction_bbox"],
                "out": str(IMG_DIR / fname),
                "max_side": 760,
            })
        if ent.get("plate_bbox") and ent.get("plate_page"):
            pvol = ent.get("plate_vol", ent["vol"])
            plbl = ent.get("plate_label") or name
            fname = _alloc_fname(pvol, ent["plate_page"], "plate", ent["plate_bbox"], plbl)
            eitem["plate_img"] = fname
            eitem["plate_label"] = plbl
            crop_jobs.append({
                "vol": pvol,
                "page": ent["plate_page"],
                "bbox": ent["plate_bbox"],
                "out": str(IMG_DIR / fname),
                "max_side": 920,
            })
        atlas_extras.append(eitem)

    # Deduplicate crop_jobs by output path
    uniq_jobs = list({j["out"]: j for j in crop_jobs}.values())
    return atlas_index, atlas_extras, uniq_jobs


def run_swift_cropper(vols: List[Tuple[int, Path]], jobs: List[Dict[str, Any]]) -> int:
    """Crop high-res images directly from local PDFs using OXR normalized bboxes."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not Path(j["out"]).is_file()]
    if not pending:
        return 0

    vol_map = {str(v): str(p) for v, p in vols}
    payload = {"vols": vol_map, "jobs": pending}
    job_file = CHUNK_DIR / "crop_jobs.json"
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    swift_code = r"""
import Foundation
import PDFKit
import AppKit

let jobPath = CommandLine.arguments[1]
let data = try Data(contentsOf: URL(fileURLWithPath: jobPath))
let root = try JSONSerialization.jsonObject(with: data) as! [String: Any]
let volMap = root["vols"] as! [String: String]
let jobs = root["jobs"] as! [[String: Any]]

// Group jobs by vol+page to render each PDF page only once
var byVol: [Int: [Int: [[String: Any]]]] = [:]
for j in jobs {
    let v = j["vol"] as! Int
    let p = j["page"] as! Int
    byVol[v, default: [:]][p, default: []].append(j)
}

var saved = 0
for (vol, pageMap) in byVol.sorted(by: { $0.key < $1.key }) {
    guard let pdfPath = volMap[String(vol)],
          let doc = PDFDocument(url: URL(fileURLWithPath: pdfPath)) else { continue }
    for (pageNum, pJobs) in pageMap.sorted(by: { $0.key < $1.key }) {
        guard let page = doc.page(at: pageNum - 1) else { continue }
        let b = page.bounds(for: .mediaBox)
        let scale: CGFloat = 2.0
        let rw = b.width * scale
        let rh = b.height * scale
        let img = page.thumbnail(of: CGSize(width: rw, height: rh), for: .mediaBox)
        guard let tiff = img.tiffRepresentation,
              let fullRep = NSBitmapImageRep(data: tiff),
              let fullCG = fullRep.cgImage else { continue }
        let cw = CGFloat(fullCG.width)
        let ch = CGFloat(fullCG.height)

        for j in pJobs {
            let bb = j["bbox"] as! [Double]
            let outPath = j["out"] as! String
            let maxSide = CGFloat((j["max_side"] as? Int) ?? 800)
            let x1 = max(0, min(cw - 1, CGFloat(bb[0]) * cw))
            let y1 = max(0, min(ch - 1, CGFloat(bb[1]) * ch))
            let x2 = max(x1 + 10, min(cw, CGFloat(bb[2]) * cw))
            let y2 = max(y1 + 10, min(ch, CGFloat(bb[3]) * ch))
            let rect = CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
            guard let cropped = fullCG.cropping(to: rect) else { continue }

            let ow = CGFloat(cropped.width)
            let oh = CGFloat(cropped.height)
            let s = min(1.0, maxSide / max(ow, oh))
            let tw = max(1, Int((ow * s).rounded()))
            let th = max(1, Int((oh * s).rounded()))

            let rep = NSBitmapImageRep(
                bitmapDataPlanes: nil, pixelsWide: tw, pixelsHigh: th,
                bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
            )!
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
            NSGraphicsContext.current?.imageInterpolation = .high
            NSColor.white.setFill()
            NSRect(x: 0, y: 0, width: tw, height: th).fill()
            NSImage(cgImage: cropped, size: NSSize(width: tw, height: th))
                .draw(in: NSRect(x: 0, y: 0, width: tw, height: th))
            NSGraphicsContext.restoreGraphicsState()

            if let jpg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.86]) {
                try? jpg.write(to: URL(fileURLWithPath: outPath))
                saved += 1
            }
        }
    }
}
print("CROPPED_OK count=\(saved)")
"""
    script_path = CHUNK_DIR / "crop_atlas.swift"
    script_path.write_text(swift_code, encoding="utf-8")
    subprocess.run(
        ["swift", "-module-cache-path", str(SWIFT_CACHE), str(script_path), str(job_file)],
        check=True,
    )
    return len(pending)


def _find_inset_rect(img_path: Path) -> Optional[Tuple[int, int, int, int]]:
    """Detect the thin tan/olive rectangular frame of a 【XXX饮片】 inset box inside a merged plate."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(Image.open(img_path).convert("RGB"))
    h, w, _ = arr.shape
    mx = arr.max(axis=2).astype(np.int16)
    mn = arr.min(axis=2).astype(np.int16)
    non_white = (mn < 248) & ((mx - mn) < 85)

    min_w, max_w = int(w * 0.24), int(w * 0.85)
    min_h, max_h = int(h * 0.14), int(h * 0.56)

    row_m = non_white.copy()
    for d in (1, 2):
        row_m[d:] |= non_white[:-d]
        row_m[:-d] |= non_white[d:]
    col_m = non_white.copy()
    for d in (1, 2):
        col_m[:, d:] |= non_white[:, :-d]
        col_m[:, :-d] |= non_white[:, d:]

    col_cs = np.pad(col_m.astype(np.int32), ((1, 0), (0, 0))).cumsum(axis=0)
    row_cs = np.pad(row_m.astype(np.int32), ((0, 0), (1, 0))).cumsum(axis=1)

    h_segs: List[Tuple[int, int, int]] = []
    for y in range(h):
        r = row_m[y]
        if r.sum() < min_w * 0.75:
            continue
        idx = np.where(r)[0]
        if len(idx) < 2:
            continue
        breaks = np.where(np.diff(idx) > 12)[0]
        starts = np.concatenate(([idx[0]], idx[breaks + 1]))
        ends = np.concatenate((idx[breaks], [idx[-1]]))
        for x1, x2 in zip(starts, ends):
            bw = int(x2 - x1)
            if min_w <= bw <= max_w and (row_cs[y, x2] - row_cs[y, x1]) / bw >= 0.82:
                h_segs.append((y, int(x1), int(x2)))

    kept: List[Tuple[int, int, int]] = []
    for seg in h_segs:
        if not kept or abs(seg[0] - kept[-1][0]) > 4 or abs(seg[1] - kept[-1][1]) > 18:
            kept.append(seg)

    best = None
    best_score = 0.0
    for i in range(len(kept)):
        y1, x1a, x2a = kept[i]
        for j in range(i + 1, len(kept)):
            y2, x1b, x2b = kept[j]
            bh = y2 - y1
            if bh < min_h or bh > max_h:
                continue
            x1 = max(x1a, x1b)
            x2 = min(x2a, x2b)
            bw = x2 - x1
            if bw < min_w or bw > max_w:
                continue
            l_cov = 1.0 if x1 <= 6 else (col_cs[y2, max(0, x1 - 3):min(w, x1 + 4)] - col_cs[y1, max(0, x1 - 3):min(w, x1 + 4)]).max() / bh
            r_cov = 1.0 if x2 >= w - 7 else (col_cs[y2, max(0, x2 - 4):min(w, x2 + 3)] - col_cs[y1, max(0, x2 - 4):min(w, x2 + 3)]).max() / bh
            t_cov = 1.0 if y1 <= 6 else (row_cs[y1, x2] - row_cs[y1, x1]) / bw
            b_cov = 1.0 if y2 >= h - 7 else (row_cs[y2, x2] - row_cs[y2, x1]) / bw
            min_edge = min(l_cov, r_cov, t_cov, b_cov)
            if min_edge >= 0.72:
                inner = arr[y1 + 4:y2 - 4, x1 + 4:x2 - 4]
                white_ratio = float((inner.min(axis=2) > 235).mean()) if inner.size else 0.0
                if 0.15 <= white_ratio <= 0.96:
                    score = min_edge * (bw * bh)
                    if score > best_score:
                        best_score = score
                        best = (x1, y1, x2, y2)
    return best


def _extract_inset_decoctions(atlas_index: Dict[str, Any]) -> int:
    """For plate-only entries whose plate contains a framed 【XXX饮片】 inset, crop the inset as decoction_img."""
    from PIL import Image

    extracted = 0
    cache: Dict[str, Optional[Tuple[str, str]]] = {}
    used_names = {
        fn
        for it in atlas_index.values()
        for fn in (it.get("decoction_img"), it.get("plate_img"))
        if fn
    }
    for item in atlas_index.values():
        if item.get("decoction_img") or not item.get("plate_img"):
            continue
        p_fn = item["plate_img"]
        if p_fn not in cache:
            p_path = IMG_DIR / p_fn
            dlbl = item.get("inset_decoction_label") or f"{item.get('atlas_name') or Path(p_fn).stem}饮片"
            stem = _clean_caption_label(dlbl) or f"{Path(p_fn).stem}饮片"
            d_fn = f"{stem}.jpg"
            seq = 2
            while d_fn in used_names:
                d_fn = f"{stem}_{seq}.jpg"
                seq += 1
            d_path = IMG_DIR / d_fn
            rect = _find_inset_rect(p_path) if p_path.is_file() else None
            if rect:
                with Image.open(p_path) as im:
                    crop = im.crop(rect)
                    crop.save(d_path, format="JPEG", quality=88)
                used_names.add(d_fn)
                cache[p_fn] = (d_fn, dlbl)
                extracted += 1
            else:
                cache[p_fn] = None
        if cache[p_fn]:
            item["decoction_img"], item["decoction_label"] = cache[p_fn]
        item.pop("inset_decoction_label", None)
    for item in atlas_index.values():
        item.pop("inset_decoction_label", None)
    return extracted


def rebuild_index(vols: List[Tuple[int, Path]]) -> Tuple[int, int]:
    atlas_index, atlas_extras, jobs = parse_all_cached_chunks()
    run_swift_cropper(vols, jobs)
    all_items = list(atlas_index.values()) + atlas_extras
    for item in all_items:
        if item["decoction_img"] and not (IMG_DIR / item["decoction_img"]).is_file():
            item["decoction_img"] = None
        if item["plate_img"] and not (IMG_DIR / item["plate_img"]).is_file():
            item["plate_img"] = None
    # Run inset cropping across both KB-matched and extra atlas entries
    n_insets = _extract_inset_decoctions({str(i): it for i, it in enumerate(all_items)})
    if n_insets:
        print(f"INSET_CROPPED_OK count={n_insets}", flush=True)
    with_img = sum(1 for item in atlas_index.values() if item["decoction_img"] or item["plate_img"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(atlas_index, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(INDEX_PATH)
    tmp_ex = EXTRAS_PATH.with_suffix(".tmp")
    tmp_ex.write_text(json.dumps(atlas_extras, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_ex.replace(EXTRAS_PATH)
    print(f"Saved atlas_extras.json: {len(atlas_extras)} extra herbs ({sum(1 for e in atlas_extras if e['decoction_img'] or e['plate_img'])} with images).", flush=True)
    return len(atlas_index), with_img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--rebuild-only", action="store_true")
    ap.add_argument("--max-pages", type=int, default=15)
    ap.add_argument("--max-mb", type=float, default=3.8)
    ap.add_argument("--limit-chunks", type=int, default=0, help="Process at most N uncached chunks (0=all)")
    args = ap.parse_args()

    vols = list_pdf_volumes()
    print(f"Found {len(vols)} PDF volumes.", flush=True)

    if args.rebuild_only:
        n_matched, n_img = rebuild_index(vols)
        print(f"Rebuilt atlas_index.json: {n_matched} KB herbs matched, {n_img} with images.", flush=True)
        return

    plan = split_pdfs_with_swift(vols, max_pages=args.max_pages, max_mb=args.max_mb)
    if args.split_only:
        print(f"Split complete: {len(plan)} chunks.", flush=True)
        return

    t_start = time.time()
    processed = 0
    manifest_chunks = []
    ok_cnt = cached_cnt = fail_cnt = 0

    for idx, ch in enumerate(plan, start=1):
        vol, start, end = ch["vol"], ch["start"], ch["end"]
        vdir = RAW_DIR / f"vol{vol}"
        vdir.mkdir(parents=True, exist_ok=True)
        out_json = vdir / f"p{start}_{end}.json"

        if out_json.is_file() and out_json.stat().st_size > 200:
            cached_cnt += 1
            manifest_chunks.append({"vol": vol, "start": start, "end": end, "status": "cached"})
            continue

        if args.limit_chunks and processed >= args.limit_chunks:
            manifest_chunks.append({"vol": vol, "start": start, "end": end, "status": "pending"})
            continue

        print(f"[{idx}/{len(plan)}] OXR parsing Vol {vol} p{start}-{end} ({ch['size_mb']:.2f} MB)...", flush=True)
        t0 = time.time()
        try:
            res = oxr_parse_chunk(Path(ch["pdf_path"]))
            out_json.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            pages_n = len(res.get("data", {}).get("result", {}).get("outputs", {}).get("json", {}).get("pages", []))
            ok_cnt += 1
            processed += 1
            manifest_chunks.append({"vol": vol, "start": start, "end": end, "status": "ok", "pages": pages_n})
            print(f"  OK in {time.time() - t0:.1f}s ({pages_n} pages). Updating atlas index...", flush=True)
            n_matched, n_img = rebuild_index(vols)
            print(f"  Atlas index now: {n_matched} herbs matched, {n_img} with images.", flush=True)
            time.sleep(2)
        except Exception as exc:
            fail_cnt += 1
            manifest_chunks.append({"vol": vol, "start": start, "end": end, "status": "failed", "error": str(exc)})
            print(f"  FAILED: {exc}", flush=True)
            time.sleep(10)

        MANIFEST_PATH.write_text(
            json.dumps({
                "total_chunks": len(plan),
                "ok": ok_cnt, "cached": cached_cnt, "failed": fail_cnt,
                "elapsed_sec": round(time.time() - t_start, 1),
                "chunks": manifest_chunks,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    n_matched, n_img = rebuild_index(vols)
    print(f"Done! ok={ok_cnt} cached={cached_cnt} failed={fail_cnt} | matched={n_matched} with_img={n_img}", flush=True)


if __name__ == "__main__":
    main()
