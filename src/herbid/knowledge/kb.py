"""L3 Pharmacopoeia Knowledge Base (SQLite, strictly compliant with HerbID-STD-02 & HerbID-STD-03).

Standardized Schema (v2.0 — Pure Visual, Zero Redundant Columns):
  - herbs:            herb_id (HB-XX-X-XXX), name_zh, part_code, part_category,
                      proc_code, processing_method, risk_level
  - herb_traits:      id, herb_id, trait_key, expected_values, discriminative_weight, conflict_is_fatal
  - confusable_pairs: pair_id (PAIR-H/N-XXX), herb_a, herb_b, key_diff_traits, risk_flag
  - dataset_aliases:  dataset_name, raw_label, herb_id  (isolates external dataset raw labels)
  - standard_images:  img_id, herb_id, image_path, batch_id, split, view_type, embedding_id

Removed per HerbID-STD-01 & HerbID-STD-03:
  - No `latin_name` column on `herbs`
  - No non-visual traits (`odor`, `taste`, `texture_feel`) or `requires_non_visual`
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from herbid.config import PROJECT_ROOT, load_core40_herbs

DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "herbid_kb.sqlite3"

# HerbID-STD-02: 10 official Chinese Pharmacopoeia medicinal part codes
PART_CATEGORY_TO_CODE: Dict[str, str] = {
    "根及根茎类": "01",
    "果实种子类": "02",
    "全草类": "03",
    "花类": "04",
    "叶类": "05",
    "皮类": "06",
    "茎木类": "07",
    "菌藻树脂及其他": "08",
    "动物类": "09",
    "矿物类": "10",
}

FORBIDDEN_NON_VISUAL_TRAITS = frozenset({"odor", "taste", "texture_feel"})


def infer_proc_code(processing_method: str, name_zh: str = "") -> str:
    """Classify processing method into HerbID-STD-02 1-digit proc_code ('0'-'3')."""
    text = f"{processing_method} {name_zh}"
    if any(k in text for k in ("酒炙", "酒炖", "醋炙", "醋蒸", "醋淬", "盐炙", "蜜炙", "姜炙", "油炙", "炙")):
        return "2"
    if any(k in text for k in ("清炒", "麸炒", "炒焦", "炒炭", "炒")):
        return "1"
    if any(k in text for k in ("黑豆汁制", "姜矾制", "甘草水制", "盐胆水", "砂烫", "烫", "燀", "煅", "熏制", "发酵", "炮制", "蒸制", "烘烤", "去胶", "制")):
        if not any(k in processing_method for k in ("净制", "切制", "生品", "常规")):
            return "3"
    return "0"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS herbs (
    herb_id TEXT PRIMARY KEY,
    name_zh TEXT NOT NULL UNIQUE,
    part_code TEXT NOT NULL,
    part_category TEXT NOT NULL,
    proc_code TEXT NOT NULL,
    processing_method TEXT NOT NULL DEFAULT '生品/常规饮片',
    risk_level TEXT NOT NULL DEFAULT 'NORMAL'
);

CREATE TABLE IF NOT EXISTS herb_traits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    herb_id TEXT NOT NULL,
    trait_key TEXT NOT NULL,
    expected_values TEXT NOT NULL,
    discriminative_weight REAL NOT NULL DEFAULT 1.0,
    conflict_is_fatal INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (herb_id) REFERENCES herbs(herb_id)
);

CREATE TABLE IF NOT EXISTS confusable_pairs (
    pair_id TEXT PRIMARY KEY,
    herb_a TEXT NOT NULL,
    herb_b TEXT NOT NULL,
    key_diff_traits TEXT NOT NULL,
    risk_flag TEXT NOT NULL DEFAULT 'NORMAL',
    FOREIGN KEY (herb_a) REFERENCES herbs(herb_id),
    FOREIGN KEY (herb_b) REFERENCES herbs(herb_id)
);

CREATE TABLE IF NOT EXISTS dataset_aliases (
    dataset_name TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    herb_id TEXT NOT NULL,
    PRIMARY KEY (dataset_name, raw_label),
    FOREIGN KEY (herb_id) REFERENCES herbs(herb_id)
);

CREATE TABLE IF NOT EXISTS standard_images (
    img_id TEXT PRIMARY KEY,
    herb_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    batch_id TEXT DEFAULT 'public',
    split TEXT NOT NULL DEFAULT 'train',
    view_type TEXT NOT NULL DEFAULT 'MAIN',
    embedding_id INTEGER,
    FOREIGN KEY (herb_id) REFERENCES herbs(herb_id)
);
"""

# Core-40 pure-visual pharmacopoeia trait profiles (zero non-visual odor/taste/texture_feel)
SEED_VISUAL_TRAITS: Dict[str, List[Tuple[str, List[str], float, int]]] = {
    # (trait_key, expected_values, discriminative_weight, conflict_is_fatal)
    "细辛": [
        ("shape", ["细长条状", "段状"], 1.1, 0),
        ("surface_color", ["灰黄色", "灰棕色"], 1.0, 0),
        ("surface_texture", ["纵向细纹"], 1.0, 0),
        ("special_structures", ["大量细长根须"], 1.6, 0),
        ("rhizome_structure", ["明显节间根茎"], 1.3, 0),
        ("cross_section_color", ["黄白色", "白色"], 1.0, 0),
    ],
    "柴胡": [
        ("shape", ["细长条状", "段状", "斜切片"], 1.1, 0),
        ("surface_color", ["暗褐色", "灰棕色"], 1.1, 0),
        ("surface_texture", ["纵向细纹", "粗糙裂纹"], 1.0, 0),
        ("rhizome_structure", ["短粗根茎", "无明显根茎"], 1.2, 0),
        ("cross_section_pattern", ["木质放射纹"], 1.4, 0),
    ],
    "白芍": [
        ("shape", ["圆形切片", "斜切片"], 1.1, 0),
        ("cut_type", ["薄片", "厚片"], 1.0, 0),
        ("cross_section_color", ["黄白色", "白色", "浅黄色"], 1.4, 1),
        ("cross_section_pattern", ["角质半透明", "木质放射纹"], 1.5, 0),
    ],
    "赤芍": [
        ("shape", ["圆形切片", "斜切片"], 1.1, 0),
        ("cut_type", ["薄片", "厚片"], 1.0, 0),
        ("surface_color", ["暗褐色", "红棕色"], 1.2, 0),
        ("cross_section_color", ["灰白色", "黄白色", "棕黄色"], 1.2, 0),
        ("cross_section_pattern", ["粉性均质", "木质放射纹"], 1.5, 0),
    ],
    "白术": [
        ("shape", ["不规则块状", "斜切片", "圆形切片"], 1.1, 0),
        ("cross_section_color", ["黄白色", "浅黄色"], 1.2, 0),
        ("cross_section_pattern", ["油室/油点", "木质放射纹"], 1.4, 0),
    ],
    "苍术": [
        ("shape", ["圆形切片", "不规则块状"], 1.1, 0),
        ("cross_section_color", ["黄白色", "灰白色"], 1.1, 0),
        ("cross_section_pattern", ["朱砂点", "油室/油点"], 1.8, 1),
        ("special_structures", ["粉霜", "油点/油室"], 1.6, 0),
    ],
    "苦杏仁": [
        ("shape", ["颗粒/籽粒状"], 1.2, 0),
        ("surface_color", ["灰黄色", "灰棕色", "红棕色"], 1.1, 0),
        ("surface_texture", ["纵向细纹", "光滑"], 1.1, 0),
        ("special_structures", ["种脐"], 1.2, 0),
    ],
    "桃仁": [
        ("shape", ["颗粒/籽粒状"], 1.2, 0),
        ("surface_color", ["红棕色", "灰棕色", "灰黄色"], 1.1, 0),
        ("surface_texture", ["纵向细纹", "粗糙裂纹"], 1.1, 0),
        ("special_structures", ["种脐"], 1.2, 0),
    ],
    "附子": [
        ("shape", ["圆形切片", "斜切片", "不规则块状"], 1.1, 0),
        ("surface_color", ["暗褐色", "灰棕色", "黄白色"], 1.1, 0),
        ("cross_section_pattern", ["角质半透明"], 1.4, 0),
    ],
    "黄柏": [
        ("shape", ["丝状", "不规则块状", "段状"], 1.2, 0),
        ("surface_color", ["金黄色", "灰黄色", "灰棕色"], 1.6, 1),
    ],
    "厚朴": [
        ("shape", ["卷筒状", "丝状", "段状"], 1.3, 0),
        ("surface_color", ["灰棕色", "暗褐色", "红棕色"], 1.3, 0),
    ],
    "五加皮": [
        ("shape", ["卷筒状", "段状"], 1.2, 0),
        ("surface_color", ["灰棕色", "灰黄色"], 1.2, 0),
        ("surface_texture", ["横向皮孔", "纵向细纹"], 1.4, 0),
    ],
    "党参": [
        ("shape", ["段状", "圆形切片", "斜切片"], 1.2, 0),
        ("surface_color", ["灰黄色", "灰棕色"], 1.2, 0),
        ("special_structures", ["芦头", "节环"], 1.5, 0),
        ("cross_section_pattern", ["菊花心", "金井玉栏"], 1.4, 0),
    ],
    "防风": [
        ("shape", ["圆形切片", "斜切片", "段状"], 1.2, 0),
        ("surface_color", ["灰棕色", "灰黄色"], 1.2, 0),
        ("special_structures", ["节环", "芦头"], 1.4, 0),
        ("cross_section_pattern", ["菊花心", "金井玉栏"], 1.5, 0),
    ],
    "麦冬": [
        ("shape", ["细长条状", "颗粒/籽粒状"], 1.2, 0),
        ("surface_color", ["黄白色", "灰黄色"], 1.2, 0),
        ("cross_section_pattern", ["角质半透明"], 1.5, 0),
    ],
    "天冬": [
        ("shape", ["细长条状", "斜切片"], 1.2, 0),
        ("surface_color", ["黄白色", "灰黄色"], 1.2, 0),
        ("cross_section_pattern", ["角质半透明"], 1.5, 0),
    ],
}


@dataclass
class HerbInfo:
    herb_id: str
    name_zh: str
    part_code: str
    part_category: str
    proc_code: str
    processing_method: str
    risk_level: str


@dataclass
class TraitRule:
    trait_key: str
    expected_values: List[str]
    discriminative_weight: float
    conflict_is_fatal: bool


@dataclass
class TraitEvidenceScore:
    visual_match_score: float       # F_i
    knowledge_match_score: float    # K_i
    supporting_traits: List[str]
    conflicts: List[str]
    fatal_conflicts: List[str]


class PharmacopoeiaKB:
    """SQLite-backed L3 pure-visual pharmacopoeia knowledge base (HerbID-STD-02/03)."""

    def __init__(self, db_path: Path = DEFAULT_KB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._ensure_v2_schema()

    def _ensure_v2_schema(self) -> None:
        """Initialize v2.0 schema; cleanly rebuild tables if an older v1 schema is detected."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(herbs)").fetchall()}
        if cols and ("latin_name" in cols or "part_code" not in cols):
            self.conn.executescript(
                """
                DROP TABLE IF EXISTS standard_images;
                DROP TABLE IF EXISTS dataset_aliases;
                DROP TABLE IF EXISTS confusable_pairs;
                DROP TABLE IF EXISTS herb_traits;
                DROP TABLE IF EXISTS herbs;
                """
            )
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _reset_and_write_canonical(
        self,
        herb_specs: Dict[str, Dict[str, Any]],
        pairs_specs: Sequence[Tuple[str, str, List[str], str]],
        alias_specs: Sequence[Tuple[str, str, str]],
    ) -> Dict[str, int]:
        """Assign deterministic HerbID-STD-02 codes (HB-XX-X-XXX & PAIR-H/N-XXX) and write to SQLite."""
        cur = self.conn.cursor()
        cur.execute("DELETE FROM standard_images")
        cur.execute("DELETE FROM dataset_aliases")
        cur.execute("DELETE FROM confusable_pairs")
        cur.execute("DELETE FROM herb_traits")
        cur.execute("DELETE FROM herbs")

        # Group by (part_code, proc_code) and sort by name_zh for 100% deterministic numbering
        buckets: Dict[Tuple[str, str], List[str]] = {}
        for name_zh, spec in herb_specs.items():
            pcode = PART_CATEGORY_TO_CODE.get(spec["part_category"], "08")
            prcode = infer_proc_code(spec["processing_method"], name_zh)
            spec["part_code"] = pcode
            spec["proc_code"] = prcode
            buckets.setdefault((pcode, prcode), []).append(name_zh)

        name_to_id: Dict[str, str] = {}
        for (pcode, prcode) in sorted(buckets.keys()):
            for seq, name_zh in enumerate(sorted(buckets[(pcode, prcode)]), start=1):
                hid = f"HB-{pcode}-{prcode}-{seq:03d}"
                name_to_id[name_zh] = hid
                spec = herb_specs[name_zh]
                cur.execute(
                    """
                    INSERT INTO herbs (herb_id, name_zh, part_code, part_category, proc_code, processing_method, risk_level)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hid,
                        name_zh,
                        pcode,
                        spec["part_category"],
                        prcode,
                        spec["processing_method"],
                        spec["risk_level"],
                    ),
                )
                # Ensure part_category rule is always present & no forbidden non-visual traits enter
                seen_keys = set()
                for trait_key, vals, weight, fatal in spec["traits"]:
                    if trait_key in FORBIDDEN_NON_VISUAL_TRAITS:
                        continue
                    seen_keys.add(trait_key)
                    cur.execute(
                        """
                        INSERT INTO herb_traits (herb_id, trait_key, expected_values, discriminative_weight, conflict_is_fatal)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (hid, trait_key, json.dumps(vals, ensure_ascii=False), float(weight), int(fatal)),
                    )
                if "part_category" not in seen_keys:
                    cur.execute(
                        """
                        INSERT INTO herb_traits (herb_id, trait_key, expected_values, discriminative_weight, conflict_is_fatal)
                        VALUES (?, 'part_category', ?, 1.0, 0)
                        """,
                        (hid, json.dumps([spec["part_category"]], ensure_ascii=False)),
                    )

        # Deduplicate & deterministically number confusable pairs: PAIR-H-XXX / PAIR-N-XXX
        unique_pairs: Dict[Tuple[str, str], Tuple[List[str], str]] = {}
        for ha_name, hb_name, diff_traits, rflag in pairs_specs:
            if ha_name not in name_to_id or hb_name not in name_to_id or ha_name == hb_name:
                continue
            a_id, b_id = sorted([name_to_id[ha_name], name_to_id[hb_name]])
            vis_diffs = [t for t in diff_traits if t not in FORBIDDEN_NON_VISUAL_TRAITS] or ["surface_color", "shape"]
            flag = "HIGH" if rflag == "HIGH" else "NORMAL"
            if (a_id, b_id) in unique_pairs:
                old_diffs, old_flag = unique_pairs[(a_id, b_id)]
                merged_diffs = list(dict.fromkeys(old_diffs + vis_diffs))
                merged_flag = "HIGH" if (old_flag == "HIGH" or flag == "HIGH") else "NORMAL"
                unique_pairs[(a_id, b_id)] = (merged_diffs, merged_flag)
            else:
                unique_pairs[(a_id, b_id)] = (vis_diffs, flag)

        h_seq, n_seq = 0, 0
        for (a_id, b_id) in sorted(unique_pairs.keys()):
            diffs, flag = unique_pairs[(a_id, b_id)]
            if flag == "HIGH":
                h_seq += 1
                pid = f"PAIR-H-{h_seq:03d}"
            else:
                n_seq += 1
                pid = f"PAIR-N-{n_seq:03d}"
            cur.execute(
                """
                INSERT INTO confusable_pairs (pair_id, herb_a, herb_b, key_diff_traits, risk_flag)
                VALUES (?, ?, ?, ?, ?)
                """,
                (pid, a_id, b_id, json.dumps(diffs, ensure_ascii=False), flag),
            )

        # Write external dataset label aliases (isolated from main herbs table)
        for ds_name, raw_label, name_zh in alias_specs:
            if name_zh in name_to_id:
                cur.execute(
                    """
                    INSERT OR REPLACE INTO dataset_aliases (dataset_name, raw_label, herb_id)
                    VALUES (?, ?, ?)
                    """,
                    (ds_name, raw_label, name_to_id[name_zh]),
                )

        self.conn.commit()
        return {
            "total_herbs": cur.execute("SELECT COUNT(*) FROM herbs").fetchone()[0],
            "total_traits": cur.execute("SELECT COUNT(*) FROM herb_traits").fetchone()[0],
            "total_confusable_pairs": cur.execute("SELECT COUNT(*) FROM confusable_pairs").fetchone()[0],
            "dataset_aliases": cur.execute("SELECT COUNT(*) FROM dataset_aliases").fetchone()[0],
            "toxic_herbs": cur.execute("SELECT COUNT(*) FROM herbs WHERE risk_level = 'TOXIC'").fetchone()[0],
            "high_risk_herbs": cur.execute("SELECT COUNT(*) FROM herbs WHERE risk_level = 'HIGH'").fetchone()[0],
        }

    def seed_all(self) -> Dict[str, int]:
        """Seed the complete standardized Chinese Pharmacopoeia KB (384 herbs, pure visual, HB-XX-X-XXX)."""
        from herbid.knowledge.chm100_traits import CHM100_CONFUSABLE_PAIRS, CHM100_META, CHM100_VISUAL_TRAITS
        from herbid.knowledge.nbtcm_traits import NBTCM20_META, NBTCM20_VISUAL_TRAITS
        from herbid.knowledge.pharmacopoeia_all import (
            PHARMACOPOEIA_CONFUSABLE_PAIRS,
            PHARMACOPOEIA_EXTENDED_HERBS,
            expand_traits_to_rules,
        )
        from herbid.knowledge.pharmacopoeia_chp600 import (
            PHARMACOPOEIA_CHP600_ADDITIONS,
            PHARMACOPOEIA_CHP600_CONFUSABLE_PAIRS,
        )

        herb_specs: Dict[str, Dict[str, Any]] = {}
        pairs_specs: List[Tuple[str, str, List[str], str]] = []
        alias_specs: List[Tuple[str, str, str]] = []

        # 1. Core-40 baseline
        cfg = load_core40_herbs()
        for h in cfg["herbs"]:
            name_zh = h["name_zh"]
            part_zh = h["part_category"]
            herb_specs[name_zh] = {
                "part_category": part_zh,
                "processing_method": "生品/常规饮片",
                "risk_level": h.get("risk_level", "NORMAL"),
                "traits": [("part_category", [part_zh], 1.0, 0)] + list(SEED_VISUAL_TRAITS.get(name_zh, [])),
            }
        for grp in cfg.get("confusable_groups", []):
            hs = grp["herbs"]
            rflag = "HIGH" if ("细辛" in hs or "苦杏仁" in hs) else "NORMAL"
            for i in range(len(hs)):
                for j in range(i + 1, len(hs)):
                    pairs_specs.append((hs[i], hs[j], ["cross_section_pattern", "special_structures", "surface_color"], rflag))

        # 2. CHM-100
        for _hid, name_zh, _latin, part_zh, risk_level in CHM100_META:
            vis_rules = [(k, v, w, f) for (k, v, w, _iv, f) in CHM100_VISUAL_TRAITS.get(name_zh, [])]
            herb_specs[name_zh] = {
                "part_category": part_zh,
                "processing_method": "生品/常规饮片",
                "risk_level": risk_level,
                "traits": vis_rules,
            }
        pairs_specs.extend(CHM100_CONFUSABLE_PAIRS)

        # 3. Extended Chinese Pharmacopoeia (CHM-315 + Zenodo-56)
        for name_zh, (part_zh, risk_level, proc_method, traits_dict) in PHARMACOPOEIA_EXTENDED_HERBS.items():
            vis_rules = [(k, v, w, f) for (k, v, w, _iv, f) in expand_traits_to_rules(part_zh, traits_dict)]
            herb_specs[name_zh] = {
                "part_category": part_zh,
                "processing_method": proc_method,
                "risk_level": risk_level,
                "traits": vis_rules,
            }
        pairs_specs.extend(PHARMACOPOEIA_CONFUSABLE_PAIRS)

        # 3b. Full Chinese Pharmacopoeia clinical expansion (600+ total + all 28 statutory toxic herbs)
        for name_zh, (part_zh, risk_level, proc_method, traits_dict) in PHARMACOPOEIA_CHP600_ADDITIONS.items():
            vis_rules = [(k, v, w, f) for (k, v, w, _iv, f) in expand_traits_to_rules(part_zh, traits_dict)]
            herb_specs[name_zh] = {
                "part_category": part_zh,
                "processing_method": proc_method,
                "risk_level": risk_level,
                "traits": vis_rules,
            }
        pairs_specs.extend(PHARMACOPOEIA_CHP600_CONFUSABLE_PAIRS)

        # 4. NB-TCM-20 (ensure visual traits + register Latin folder names in dataset_aliases only)
        for _hid, name_zh, latin_name, risk_level in NBTCM20_META:
            vis_rules = [(k, v, w, f) for (k, v, w, _iv, f) in NBTCM20_VISUAL_TRAITS.get(latin_name, [])]
            prev = herb_specs.get(name_zh)
            herb_specs[name_zh] = {
                "part_category": "果实种子类",
                "processing_method": prev["processing_method"] if prev else "生品/常规饮片",
                "risk_level": risk_level if (not prev or prev["risk_level"] == "NORMAL") else prev["risk_level"],
                "traits": vis_rules,
            }
            alias_specs.append(("nbtcm", latin_name, name_zh))

        return self._reset_and_write_canonical(herb_specs, pairs_specs, alias_specs)

    # Backwards-compatible convenience aliases
    def seed_core40(self) -> Dict[str, int]:
        return self.seed_all()

    def seed_nbtcm20(self) -> Dict[str, int]:
        return self.seed_all()

    def seed_chm100(self) -> Dict[str, int]:
        return self.seed_all()

    def get_herb(self, herb_id: str) -> Optional[HerbInfo]:
        row = self.conn.execute("SELECT * FROM herbs WHERE herb_id = ?", (herb_id,)).fetchone()
        if not row:
            return None
        return HerbInfo(
            herb_id=row["herb_id"],
            name_zh=row["name_zh"],
            part_code=row["part_code"],
            part_category=row["part_category"],
            proc_code=row["proc_code"],
            processing_method=row["processing_method"],
            risk_level=row["risk_level"],
        )

    def get_herb_by_name(self, name_zh: str) -> Optional[HerbInfo]:
        row = self.conn.execute("SELECT * FROM herbs WHERE name_zh = ?", (name_zh,)).fetchone()
        if not row:
            return None
        return self.get_herb(row["herb_id"])

    def get_herb_by_latin_or_name(self, key: str) -> Optional[HerbInfo]:
        """Resolve a herb by standardized herb_id, Chinese name, or external dataset alias."""
        row = self.conn.execute(
            "SELECT herb_id FROM herbs WHERE name_zh = ? OR herb_id = ?",
            (key, key),
        ).fetchone()
        if row:
            return self.get_herb(row["herb_id"])
        alias_row = self.conn.execute(
            "SELECT herb_id FROM dataset_aliases WHERE raw_label = ?",
            (key,),
        ).fetchone()
        if alias_row:
            return self.get_herb(alias_row["herb_id"])
        return None

    def get_traits(self, herb_id: str) -> List[TraitRule]:
        rows = self.conn.execute("SELECT * FROM herb_traits WHERE herb_id = ?", (herb_id,)).fetchall()
        return [
            TraitRule(
                trait_key=r["trait_key"],
                expected_values=json.loads(r["expected_values"]),
                discriminative_weight=float(r["discriminative_weight"]),
                conflict_is_fatal=bool(r["conflict_is_fatal"]),
            )
            for r in rows
        ]

    def has_confusable_pair(self, candidate_ids: Sequence[str]) -> bool:
        cset = set(candidate_ids)
        if len(cset) < 2:
            return False
        rows = self.conn.execute("SELECT herb_a, herb_b FROM confusable_pairs").fetchall()
        for r in rows:
            if r["herb_a"] in cset and r["herb_b"] in cset:
                return True
        return False

    def score_candidate_evidence(
        self,
        herb_id: str,
        visual_traits: Optional[Dict[str, Any]] = None,
        conditional_traits: Optional[Dict[str, Any]] = None,
    ) -> TraitEvidenceScore:
        """Compute pure-visual F_i (visual trait match), K_i (pharmacopoeia consistency), and conflicts."""
        rules = self.get_traits(herb_id)
        obs_vis: Dict[str, Any] = {}
        if visual_traits:
            obs_vis.update(visual_traits)
        if conditional_traits:
            obs_vis.update(conditional_traits)

        vis_num, vis_den = 0.0, 0.0
        disc_num, disc_den = 0.0, 0.0
        supporting: List[str] = []
        conflicts: List[str] = []
        fatal_conflicts: List[str] = []

        near_groups = [
            {"灰黄色", "黄白色", "浅黄色", "乳白色"},
            {"灰棕色", "暗褐色", "红棕色", "棕黄色"},
            {"灰绿色", "黄绿色"},
            {"暗褐色", "紫黑色"},
            {"圆形切片", "斜切片", "直片", "厚片", "薄片"},
            {"细长条状", "段状", "丝状"},
            {"不规则块状", "碎块/颗粒", "块"},
            {"纵向细纹", "粗糙裂纹", "网状皱纹"},
        ]

        def _is_near(obs_val: str, exp_vals: List[str]) -> bool:
            for grp in near_groups:
                if obs_val in grp and any(e in grp for e in exp_vals):
                    return True
            return False

        def _match_score(observed: Any, expected: List[str], is_fatal: bool) -> Optional[float]:
            if observed is None or observed == "unknown" or observed == []:
                return None
            if isinstance(observed, list):
                cleaned = [x for x in observed if x and x != "unknown"]
                if not cleaned:
                    return None
                if any(x in expected for x in cleaned):
                    return 1.0
                if not is_fatal and any(_is_near(str(x), expected) for x in cleaned):
                    return 0.65
                return 0.0
            if observed in expected:
                return 1.0
            if not is_fatal and _is_near(str(observed), expected):
                return 0.65
            return 0.0

        for rule in rules:
            ms = _match_score(obs_vis.get(rule.trait_key), rule.expected_values, rule.conflict_is_fatal)
            if ms is None:
                continue
            vis_den += rule.discriminative_weight
            is_high_disc = rule.discriminative_weight > 1.0 or rule.conflict_is_fatal
            if is_high_disc:
                disc_den += rule.discriminative_weight
            if ms > 0.0:
                vis_num += rule.discriminative_weight * ms
                if is_high_disc:
                    disc_num += rule.discriminative_weight * ms
                if ms >= 1.0:
                    supporting.append(f"{rule.trait_key}={obs_vis.get(rule.trait_key)}")
            else:
                msg = f"{rule.trait_key}观测值({obs_vis.get(rule.trait_key)})与标准({rule.expected_values})冲突"
                conflicts.append(msg)
                if rule.conflict_is_fatal:
                    fatal_conflicts.append(msg)

        # F_i: general visual trait overlap rate
        f_score = (vis_num / vis_den) if vis_den > 0 else 0.5
        # K_i: decoupled pharmacopoeia consistency emphasizing high-discriminative traits & conflict severity
        soft_conflict_count = max(0, len(conflicts) - len(fatal_conflicts))
        base_k = (disc_num / disc_den) if disc_den > 0 else f_score
        k_score = max(0.0, base_k - 0.06 * soft_conflict_count - 0.45 * len(fatal_conflicts))

        return TraitEvidenceScore(
            visual_match_score=round(f_score, 4),
            knowledge_match_score=round(k_score, 4),
            supporting_traits=supporting,
            conflicts=conflicts,
            fatal_conflicts=fatal_conflicts,
        )
