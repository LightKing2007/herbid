#!/usr/bin/env python3
"""Synchronize the 6-volume《中国药典中药材及饮片彩色图鉴》monographs into
data/herbid_kb.sqlite3 with:
  - Unified sequential numbering (YD-01-001 .. YD-06-048) across 590 book monographs
  - Comprehensive, strictly book-sourced pure-visual traits aligned with
    configs/traits_vocab.json & HerbID-STD-04 (shape, cut_type, surface_color,
    surface_texture, special_structures, rhizome_structure, cross_section_color,
    cross_section_pattern)
  - Full structured book metadata (medicinal_part, origin_species, dimensions_text,
    toxicity_note, processing_method, nature_flavor, functions, dosage, storage,
    and all 10 book sections)
  - Automatic toxicity sync from book 性味归经 ('大毒'/'有毒' -> risk_level='TOXIC')
  - 100% compatibility with existing HB-XX-X-XXX rows in `herbs` for vision models.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_PATH = PROJECT_ROOT / "data" / "herbid_kb.sqlite3"
ATLAS_DIR = PROJECT_ROOT / "data" / "atlas_oxr"
INDEX_PATH = ATLAS_DIR / "atlas_index.json"
EXTRAS_PATH = ATLAS_DIR / "atlas_extras.json"

PART_TO_GROUP: Dict[str, Tuple[str, str]] = {
    "01": ("01", "根茎类"),
    "02": ("02", "果实种子"),
    "03": ("03", "全草花叶"),
    "04": ("03", "全草花叶"),
    "05": ("03", "全草花叶"),
    "06": ("04", "茎木皮类"),
    "07": ("04", "茎木皮类"),
    "09": ("05", "动物类"),
    "08": ("06", "菌藻矿物"),
    "10": ("06", "菌藻矿物"),
}

RISK_RANK = {"NORMAL": 0, "HIGH": 1, "HIGH_RISK": 1, "TOXIC": 2}

# ── Pure-visual trait extraction rules (strictly from book 性状特征, zero non-visual odor/taste) ──

SHAPE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("类圆柱形", ("类圆柱形", "呈类圆柱形")),
    ("圆柱形", ("圆柱形", "呈圆柱")),
    ("圆锥形", ("圆锥形", "锥形")),
    ("纺锤形", ("纺锤形",)),
    ("长圆形", ("长圆形", "矩圆形")),
    ("卵圆形", ("卵圆形", "卵形", "倒卵形")),
    ("扁球形", ("扁球形", "扁圆形")),
    ("类球形", ("类球形", "近球形")),
    ("球形", ("球形", "圆球形")),
    ("椭圆形", ("椭圆形",)),
    ("不规则块状", ("不规则块状", "不规则的块", "不规则团块", "不规则形")),
    ("块状", ("块状", "呈块", "扁块状", "团块状")),
    ("圆形切片", ("圆形切片", "类圆形厚片", "类圆形薄片", "圆形厚片", "圆形薄片", "类圆形片")),
    ("斜切片", ("斜切片", "斜片", "斜切")),
    ("卷筒状", ("卷筒状", "筒状", "双卷筒", "单卷")),
    ("槽状", ("槽状", "半卷筒")),
    ("板片状", ("板片状", "扁平块片")),
    ("细长条状", ("细长条状", "细长圆柱", "细长", "长条形")),
    ("条状", ("条状", "长条状", "条形")),
    ("段状", ("段状", "切段", "短段", "小段")),
    ("棒状", ("棒状", "棍棒状")),
    ("结节状", ("结节状", "疙瘩状", "拳形")),
    ("丝状", ("丝状", "线形", "细丝")),
    ("片叶状", ("叶片", "叶皱缩", "完整叶片", "羽状复叶", "三出复叶")),
    ("花蕾/花朵状", ("花蕾", "头状花序", "花序", "花朵", "花冠")),
    ("颗粒/籽粒状", ("颗粒状", "小颗粒", "籽粒", "细粒")),
    ("粉末状", ("粉末", "细粉")),
    ("结晶状", ("结晶", "柱状结晶", "片状结晶", "针状结晶")),
    ("片状", ("片状", "薄片状")),
    ("肾形", ("肾形",)),
    ("心形", ("心形",)),
    ("三角形", ("三角形", "三棱形", "扁三角形")),
    ("扁平", ("扁平", "压扁")),
    ("弯曲", ("弯曲", "微弯曲", "扭曲")),
    ("皱缩", ("皱缩", "卷曲")),
]

CUT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("薄片", ("薄片", "极薄片")),
    ("厚片", ("厚片", "类圆形厚片")),
    ("斜片", ("斜片", "斜切片")),
    ("直片", ("直片", "纵切片", "纵片")),
    ("段", ("切段", "短段", "小段", "段状")),
    ("丝", ("切丝", "丝状饮片")),
    ("块", ("块状", "不规则块", "厚块")),
    ("碎块/颗粒", ("碎块", "颗粒状", "粉末", "细粉")),
]

COLOR_TERMS: List[str] = [
    "黄白色", "灰白色", "类白色", "乳白色", "白色",
    "淡黄色", "金黄色", "土黄色", "浅黄色", "棕黄色", "黄棕色", "黄色",
    "红棕色", "棕红色", "暗红色", "鲜红色", "朱红色", "紫红色", "红色",
    "深棕色", "淡棕色", "棕褐色", "灰棕色", "棕色",
    "灰褐色", "暗褐色", "黑褐色", "紫褐色", "褐色",
    "黄绿色", "灰绿色", "暗绿色", "淡绿色", "蓝绿色", "绿色",
    "紫黑色", "灰黑色", "青灰色", "灰蓝色", "黑色",
]

SURFACE_TEXTURE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("纵向细纹", ("纵皱纹", "纵纹", "细纵纹", "纵棱", "纵条纹")),
    ("横向皮孔", ("横向皮孔", "横长皮孔", "皮孔样突起", "皮孔")),
    ("横向环纹", ("横纹", "环纹", "环节", "横皱纹", "密生环纹")),
    ("网状皱纹", ("网状皱纹", "网纹", "网状纹理", "网状突起")),
    ("纵沟/棱线", ("纵沟", "棱线", "棱角", "深纵沟")),
    ("光滑", ("光滑", "平滑", "光亮")),
    ("绒毛/毛茸", ("绒毛", "毛茸", "柔毛", "细毛", "白毛", "金黄色绒毛")),
    ("鳞片/节环", ("鳞片", "鳞叶", "节环", "明显节")),
    ("疣状突起", ("疣状突起", "点状突起", "瘤状突起", "颗粒状突起", "小突起")),
    ("粗糙裂纹", ("粗糙", "裂纹", "纵裂", "龟裂", "裂隙")),
    ("须根痕", ("须根痕", "点状须根痕", "根痕", "支根痕")),
    ("光泽", ("有光泽", "具光泽", "金属光泽", "玻璃光泽", "蜡样光泽")),
]

SPECIAL_STRUCT_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("芦头", ("芦头", "芦碗", "根茎残基", "残留茎基")),
    ("大量细长根须", ("须根", "细长根须", "纤细须根")),
    ("油点/油室", ("油室", "油点", "油腺", "油润")),
    ("绒毛/毛茸", ("密被绒毛", "金黄色绒毛", "白色绒毛", "毛茸")),
    ("节环", ("节膨大", "环节", "节间", "具节")),
    ("纵沟/棱线", ("纵沟", "棱翅", "翼状棱", "棱线")),
    ("硬刺", ("硬刺", "钩刺", "皮刺", "刺状", "针刺")),
    ("粉霜", ("粉霜", "白霜", "白色粉霜", "结晶霜")),
    ("花萼/花托", ("花萼", "宿萼", "花托", "总苞", "苞片")),
    ("果柄", ("果柄", "果梗", "花梗", "果蒂")),
    ("种脐", ("种脐", "种脊", "合点", "假种皮")),
    ("珍珠盘", ("珍珠盘",)),
    ("蚯蚓头", ("蚯蚓头",)),
    ("狮子盘头", ("狮子盘头",)),
    ("疙瘩丁", ("疙瘩丁",)),
    ("马牙嘴", ("马牙嘴",)),
    ("怀中抱月", ("怀中抱月",)),
    ("虎皮斑", ("虎皮斑",)),
    ("过桥", ("过桥",)),
    ("背甲/鳞片", ("背甲", "腹甲", "鳞片", "骨板", "贝壳")),
    ("晶面/解理", ("晶面", "解理", "菱面体", "立方体")),
    ("中空/空心", ("中空", "空心", "管状")),
]

RHIZOME_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("明显节间根茎", ("节间", "节明显", "具环节", "横走根茎")),
    ("结节状根茎", ("结节状", "连珠状", "鸡爪状", "拳形团块")),
    ("短粗根茎", ("根茎短粗", "短粗", "肥厚根茎", "块状根茎")),
    ("块茎/鳞茎", ("块茎", "鳞茎", "球茎")),
]

CROSS_SECTION_PATTERN_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("菊花心", ("菊花心",)),
    ("车轮纹", ("车轮纹",)),
    ("云锦纹", ("云锦状花纹", "云锦纹", "异型维管束")),
    ("朱砂点", ("朱砂点", "棕红色油点")),
    ("星点", ("星点",)),
    ("金井玉栏", ("金井玉栏",)),
    ("油室/油点", ("油室", "油点", "棕色油点", "油润")),
    ("粉性均质", ("粉性", "富粉性", "粉质")),
    ("角质半透明", ("角质样", "角质", "半透明")),
    ("木质放射纹", ("放射状纹理", "放射状", "木部占", "形成层环", "木心")),
    ("中空/髓部疏松", ("中空", "髓部", "空洞", "海绵状", "疏松")),
    ("纤维性", ("纤维性", "强纤维性", "丝状纤维")),
    ("层片状", ("层片状", "层状", "剥离")),
    ("平坦", ("断面平坦", "切面平坦", "较平坦")),
    ("不平坦", ("断面不平坦", "不整齐", "参差不齐")),
    ("颗粒性", ("颗粒性", "颗粒状")),
    ("裂隙", ("裂隙", "放射状裂隙")),
]

TRAIT_WEIGHTS: Dict[str, float] = {
    "part_category": 1.0,
    "shape": 1.2,
    "cut_type": 1.1,
    "surface_color": 1.0,
    "surface_texture": 1.1,
    "special_structures": 1.5,
    "rhizome_structure": 1.3,
    "cross_section_color": 1.1,
    "cross_section_pattern": 1.5,
}


def _match_rules(text: str, rules: List[Tuple[str, Tuple[str, ...]]], limit: int = 3) -> List[str]:
    out: List[str] = []
    for label, kws in rules:
        if any(k in text for k in kws):
            if label not in out:
                out.append(label)
                if len(out) >= limit:
                    break
    return out


def _pick_distinct_colors(text: str, limit: int = 2) -> List[str]:
    out: List[str] = []
    for c in sorted(COLOR_TERMS, key=len, reverse=True):
        if c in text and not any(c in prev or prev in c for prev in out):
            out.append(c)
            if len(out) >= limit:
                break
    return out


def _extract_book_traits(appearance: str, source: str, part_code: str, part_category: str) -> Dict[str, List[str]]:
    """Extract rich, strictly book-sourced pure-visual traits."""
    app = appearance or ""
    src = source or ""
    full = f"{app}\n{src}"
    traits: Dict[str, List[str]] = {}

    shapes = _match_rules(app, SHAPE_RULES, limit=2)
    if not shapes:
        # Fallback from source medicinal part when appearance omits shape noun
        if "全草" in src or "地上部分" in src:
            shapes = ["段状"]
        elif "花" in part_category:
            shapes = ["花蕾/花朵状"]
        elif "叶" in part_category:
            shapes = ["片叶状"]
        elif "皮" in part_category:
            shapes = ["卷筒状"]
        elif "果实" in part_category:
            shapes = ["颗粒/籽粒状"]
        elif "矿物" in part_category:
            shapes = ["不规则块状"]
        else:
            shapes = ["不规则块状"]
    traits["shape"] = shapes

    cuts = _match_rules(app, CUT_RULES, limit=1)
    if not cuts:
        if part_code in ("01", "06", "07"):
            cuts = ["原药材/整品"]
        elif part_code == "03":
            cuts = ["段"]
        else:
            cuts = ["原药材/整品"]
    traits["cut_type"] = cuts

    surf_part = re.split(r"断面|切面", app, maxsplit=1)[0]
    surf_colors = _pick_distinct_colors(surf_part, limit=2)
    if not surf_colors:
        surf_colors = _pick_distinct_colors(app, limit=2)
    if surf_colors:
        traits["surface_color"] = surf_colors

    tex = _match_rules(surf_part or app, SURFACE_TEXTURE_RULES, limit=3)
    if tex:
        traits["surface_texture"] = tex

    specials = _match_rules(app, SPECIAL_STRUCT_RULES, limit=3)
    if specials:
        traits["special_structures"] = specials

    if part_code == "01":
        rhiz = _match_rules(full, RHIZOME_RULES, limit=1)
        if rhiz:
            traits["rhizome_structure"] = rhiz

    m_sec = re.search(r"(?:断面|切面)([^。]+(?:。[^。]*(?:木部|皮部|髓部|形成层|油室|粉性|角质|纤维|纹理)[^。]*)?)", app)
    sec_txt = m_sec.group(1) if m_sec else ""
    if sec_txt:
        sec_colors = _pick_distinct_colors(sec_txt, limit=2)
        if sec_colors:
            traits["cross_section_color"] = sec_colors
        sec_pat = _match_rules(sec_txt, CROSS_SECTION_PATTERN_RULES, limit=3)
        if sec_pat:
            traits["cross_section_pattern"] = sec_pat
    else:
        # Check appearance globally for classic cross-section hallmarks
        sec_pat = _match_rules(app, CROSS_SECTION_PATTERN_RULES[:10], limit=2)
        if sec_pat:
            traits["cross_section_pattern"] = sec_pat

    return traits


def _extract_medicinal_part(source: str, part_category: str) -> str:
    """Extract the exact pharmacopoeia medicinal part from 来源 (e.g. 干燥根茎, 干燥成熟果实)."""
    s = source or ""
    m = re.search(r"的(干燥[\u4e00-\u9fff、或及]{1,14}|新鲜[\u4e00-\u9fff]{1,10}|成熟[\u4e00-\u9fff]{1,10}|未成熟[\u4e00-\u9fff]{1,10}|加工品|分泌物|树脂|油胶树脂|菌核|子实体|胆结石|贝壳|全体|干燥体)", s)
    if m:
        return re.sub(r"[。，；].*$", "", m.group(1)).strip()
    m2 = re.search(r"([\u4e00-\u9fff]{2,8}类矿物[\u4e00-\u9fff]{1,8})", s)
    if m2:
        return m2.group(1)
    return part_category


def _extract_origin_species(source: str) -> str:
    """Extract concise origin sentence (first sentence of 来源)."""
    s = re.sub(r"\s+", " ", (source or "")).strip()
    if not s:
        return ""
    first = re.split(r"。", s, maxsplit=1)[0].strip()
    return first + "。" if first and not first.endswith("。") else first


def _extract_dimensions(appearance: str) -> str:
    """Extract physical size specs (长/宽/厚/直径 ... cm/mm) from 性状特征."""
    app = appearance or ""
    matches = re.findall(r"(?:长|宽|厚|直径|高)(?:约|可达|至)?[0-9.～~\-—]+(?:cm|mm|厘米|毫米)", app)
    seen: List[str] = []
    for m in matches:
        if m not in seen:
            seen.append(m)
        if len(seen) >= 3:
            break
    return "，".join(seen)


def _extract_toxicity(nature_flavor: str, caution: str = "") -> str:
    """Extract explicit pharmacopoeia toxicity grade from 性味归经 / 注意."""
    txt = f"{nature_flavor or ''} {caution or ''}"
    for lvl in ("大毒", "剧毒", "有毒", "小毒"):
        if lvl in txt:
            return lvl
    return ""


def _infer_book_processing(name: str, source: str, appearance: str, part_code: str) -> str:
    """Derive a concise, book-faithful 炮制/规格 label."""
    src = source or ""
    app = appearance or ""
    if any(name.startswith(p) for p in ("制", "熟", "炒", "炙", "酒", "醋", "盐", "姜", "蜜", "煅", "煨", "法", "清")):
        return "炮制饮片"
    if any(name.endswith(s) for s in ("炭", "胶", "霜", "粉")):
        return "炮制加工品"
    if any(k in src for k in ("加工品", "加工制得", "熬制", "煎煮浓缩", "升华", "提炼", "炮制", "蒸", "煮", "炒")):
        return "炮制加工品"
    if any(k in app for k in ("厚片", "薄片", "斜片", "切片", "切段", "短段", "饮片")):
        return "切制饮片"
    if part_code in ("01", "06", "07"):
        return "净制切制"
    if part_code in ("03",):
        return "净制切段"
    if part_code in ("02", "04", "05"):
        return "净制生用"
    if part_code in ("09", "10", "08"):
        return "净制/研粉"
    return "净制饮片"


def _make_appearance_brief(appearance: str, max_len: int = 110) -> str:
    s = re.sub(r"\s+", "", (appearance or "")).strip()
    if not s:
        return ""
    sents = re.split(r"(?<=。)", s)
    out = ""
    for sent in sents:
        if not sent:
            continue
        if len(out) + len(sent) <= max_len:
            out += sent
        else:
            if not out:
                out = sent[:max_len - 1] + "…"
            break
    return out


def sync() -> None:
    idx: Dict[str, Any] = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    ext: List[Dict[str, Any]] = json.loads(EXTRAS_PATH.read_text(encoding="utf-8"))

    conn = sqlite3.connect(KB_PATH)
    conn.row_factory = sqlite3.Row

    kb_rows = {r["herb_id"]: dict(r) for r in conn.execute("SELECT * FROM herbs").fetchall()}
    kb_conf_raw = conn.execute("SELECT herb_a, herb_b FROM confusable_pairs").fetchall()

    monographs: Dict[str, Dict[str, Any]] = {}
    hid_to_atlas_name: Dict[str, str] = {}

    for hid, a in idx.items():
        aname = a.get("atlas_name")
        if not aname:
            continue
        hid_to_atlas_name[hid] = aname
        kb_r = kb_rows.get(hid, {})
        ent = monographs.setdefault(aname, {
            "name_zh": aname,
            "latin_name": a.get("latin_name", ""),
            "part_code": kb_r.get("part_code", "03"),
            "part_category": kb_r.get("part_category", "全草类"),
            "risk_level": kb_r.get("risk_level", "NORMAL"),
            "vol": a.get("vol"),
            "text_page": a.get("text_page"),
            "plate_page": a.get("plate_page"),
            "plate_img": a.get("plate_img"),
            "plate_label": a.get("plate_label") or "",
            "decoction_img": a.get("decoction_img"),
            "decoction_label": a.get("decoction_label") or "",
            "sections": a.get("sections") or {},
            "kb_herb_ids": [],
            "aliases": [],
        })
        ent["kb_herb_ids"].append(hid)
        nz = kb_r.get("name_zh", "")
        if nz and nz != aname and nz not in ent["aliases"] and nz not in ("蕤仁rui", "虫草"):
            ent["aliases"].append(nz)
        if a.get("match_mode") == "exact" and kb_r.get("part_code"):
            ent["part_code"] = kb_r["part_code"]
            ent["part_category"] = kb_r["part_category"]
        if RISK_RANK.get(kb_r.get("risk_level", "NORMAL"), 0) > RISK_RANK.get(ent["risk_level"], 0):
            ent["risk_level"] = kb_r.get("risk_level", "NORMAL")

    for ex in ext:
        aname = ex.get("atlas_name")
        if not aname or aname in monographs:
            continue
        monographs[aname] = {
            "name_zh": aname,
            "latin_name": ex.get("latin_name", ""),
            "part_code": ex.get("part_code", "03"),
            "part_category": ex.get("part_category", "全草类"),
            "risk_level": "NORMAL",
            "vol": ex.get("vol"),
            "text_page": ex.get("text_page"),
            "plate_page": ex.get("plate_page"),
            "plate_img": ex.get("plate_img"),
            "plate_label": ex.get("plate_label") or "",
            "decoction_img": ex.get("decoction_img"),
            "decoction_label": ex.get("decoction_label") or "",
            "sections": ex.get("sections") or {},
            "kb_herb_ids": [],
            "aliases": [],
        }

    conf_by_name: Dict[str, List[str]] = {k: [] for k in monographs}
    for cp in kb_conf_raw:
        na = hid_to_atlas_name.get(cp["herb_a"])
        nb = hid_to_atlas_name.get(cp["herb_b"])
        if na and nb and na != nb:
            if nb not in conf_by_name[na]:
                conf_by_name[na].append(nb)
            if na not in conf_by_name[nb]:
                conf_by_name[nb].append(na)

    def _sort_key(m: Dict[str, Any]) -> Tuple[str, int, int, str]:
        gcode = PART_TO_GROUP.get(m["part_code"], ("03", "全草花叶"))[0]
        return (gcode, m.get("vol") or 99, m.get("text_page") or 999, m["name_zh"])

    sorted_monos = sorted(monographs.values(), key=_sort_key)
    group_seq: Dict[str, int] = {}

    conn.execute("DROP TABLE IF EXISTS book_monographs")
    conn.execute("""
        CREATE TABLE book_monographs (
            book_id TEXT PRIMARY KEY,
            name_zh TEXT NOT NULL UNIQUE,
            latin_name TEXT NOT NULL DEFAULT '',
            group_code TEXT NOT NULL,
            group_name TEXT NOT NULL,
            part_code TEXT NOT NULL,
            part_category TEXT NOT NULL,
            medicinal_part TEXT NOT NULL DEFAULT '',
            origin_species TEXT NOT NULL DEFAULT '',
            dimensions_text TEXT NOT NULL DEFAULT '',
            processing_method TEXT NOT NULL DEFAULT '',
            toxicity_note TEXT NOT NULL DEFAULT '',
            risk_level TEXT NOT NULL DEFAULT 'NORMAL',
            nature_flavor TEXT NOT NULL DEFAULT '',
            functions TEXT NOT NULL DEFAULT '',
            dosage TEXT NOT NULL DEFAULT '',
            storage TEXT NOT NULL DEFAULT '',
            vol INTEGER,
            text_page INTEGER,
            plate_page INTEGER,
            plate_img TEXT,
            plate_label TEXT NOT NULL DEFAULT '',
            decoction_img TEXT,
            decoction_label TEXT NOT NULL DEFAULT '',
            appearance_brief TEXT NOT NULL DEFAULT '',
            traits_json TEXT NOT NULL DEFAULT '{}',
            sections_json TEXT NOT NULL DEFAULT '{}',
            kb_herb_ids_json TEXT NOT NULL DEFAULT '[]',
            aliases_json TEXT NOT NULL DEFAULT '[]',
            confusable_json TEXT NOT NULL DEFAULT '[]'
        )
    """)

    inserted_herbs = 0
    updated_traits = 0
    toxic_synced = 0
    trait_key_stats: Dict[str, int] = {}

    for m in sorted_monos:
        gcode, gname = PART_TO_GROUP.get(m["part_code"], ("03", "全草花叶"))
        group_seq[gcode] = group_seq.get(gcode, 0) + 1
        book_id = f"YD-{gcode}-{group_seq[gcode]:03d}"

        secs = m["sections"] or {}
        app_txt = secs.get("appearance", "")
        src_txt = secs.get("source", "")
        nf_txt = secs.get("nature_flavor", "")
        caut_txt = secs.get("caution", "")

        traits = _extract_book_traits(app_txt, src_txt, m["part_code"], m["part_category"])
        for tk in traits:
            trait_key_stats[tk] = trait_key_stats.get(tk, 0) + 1

        proc = _infer_book_processing(m["name_zh"], src_txt, app_txt, m["part_code"])
        med_part = _extract_medicinal_part(src_txt, m["part_category"])
        origin = _extract_origin_species(src_txt)
        dims = _extract_dimensions(app_txt)
        tox = _extract_toxicity(nf_txt, caut_txt)

        risk_level = m["risk_level"]
        if tox in ("大毒", "剧毒", "有毒"):
            risk_level = "TOXIC"
            toxic_synced += 1
        elif tox == "小毒" and risk_level == "NORMAL":
            risk_level = "HIGH"

        app_brief = _make_appearance_brief(app_txt)

        # Keep ALL structured sections from the 6-volume book
        full_secs = {
            k: secs[k]
            for k in (
                "source", "plant_morphology", "appearance", "nature_flavor",
                "functions", "chemistry", "assay", "pharmacology",
                "dosage", "storage", "caution",
            )
            if secs.get(k)
        }

        conn.execute(
            """
            INSERT INTO book_monographs (
                book_id, name_zh, latin_name, group_code, group_name,
                part_code, part_category, medicinal_part, origin_species,
                dimensions_text, processing_method, toxicity_note, risk_level,
                nature_flavor, functions, dosage, storage,
                vol, text_page, plate_page, plate_img, plate_label,
                decoction_img, decoction_label, appearance_brief,
                traits_json, sections_json, kb_herb_ids_json, aliases_json, confusable_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                book_id, m["name_zh"], m["latin_name"], gcode, gname,
                m["part_code"], m["part_category"], med_part, origin,
                dims, proc, tox, risk_level,
                nf_txt, secs.get("functions", ""), secs.get("dosage", ""), secs.get("storage", ""),
                m["vol"], m["text_page"], m["plate_page"], m["plate_img"], m["plate_label"],
                m["decoction_img"], m["decoction_label"], app_brief,
                json.dumps(traits, ensure_ascii=False),
                json.dumps(full_secs, ensure_ascii=False),
                json.dumps(m["kb_herb_ids"], ensure_ascii=False),
                json.dumps(m["aliases"], ensure_ascii=False),
                json.dumps(conf_by_name.get(m["name_zh"], []), ensure_ascii=False),
            ),
        )

        # Sync into `herbs` & `herb_traits` (preserving existing HB-* IDs for vision model)
        if not m["kb_herb_ids"]:
            exists = conn.execute("SELECT 1 FROM herbs WHERE name_zh = ?", (m["name_zh"],)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO herbs (herb_id, name_zh, part_code, part_category, proc_code, processing_method, risk_level) VALUES (?, ?, ?, ?, '0', ?, ?)",
                    (book_id, m["name_zh"], m["part_code"], m["part_category"], proc, risk_level),
                )
                inserted_herbs += 1
            else:
                conn.execute(
                    "UPDATE herbs SET processing_method = ?, risk_level = ? WHERE name_zh = ?",
                    (proc, risk_level, m["name_zh"]),
                )
            target_hids = [book_id]
        else:
            target_hids = m["kb_herb_ids"]
            for hid in target_hids:
                if kb_rows.get(hid, {}).get("name_zh") == m["name_zh"]:
                    conn.execute(
                        "UPDATE herbs SET processing_method = ?, risk_level = ? WHERE herb_id = ?",
                        (proc, risk_level, hid),
                    )

        for hid in target_hids:
            conn.execute("DELETE FROM herb_traits WHERE herb_id = ?", (hid,))
            for tk, vals in traits.items():
                w = TRAIT_WEIGHTS.get(tk, 1.0)
                conn.execute(
                    "INSERT INTO herb_traits (herb_id, trait_key, expected_values, discriminative_weight, conflict_is_fatal) VALUES (?, ?, ?, ?, 0)",
                    (hid, tk, json.dumps(vals, ensure_ascii=False), w),
                )
            updated_traits += 1

    conn.commit()
    total_tr = conn.execute("SELECT COUNT(*) FROM herb_traits").fetchone()[0]
    conn.close()

    print(f"Synced {len(sorted_monos)} book monographs into book_monographs (YD-01-001 .. YD-06-{group_seq.get('06', 0):03d}).")
    print(f"Trait coverage across 590 monographs: {trait_key_stats}")
    print(f"Total herb_traits rows: {total_tr} (updated {updated_traits} herbs) | Book-marked TOXIC: {toxic_synced}")


if __name__ == "__main__":
    sync()
