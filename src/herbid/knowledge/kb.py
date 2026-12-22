"""HB v3 统一药材、炮制规格、规则及图录查询。"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from herbid.config import PROJECT_ROOT
from herbid.knowledge.unified import PARTS, install, load_registry

DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "herbid_kb.sqlite3"

PART_CATEGORY_TO_CODE = {v[0]: k for k, v in PARTS.items()}

FORBIDDEN_NON_VISUAL_TRAITS = frozenset({"odor", "taste", "texture_feel"})


def infer_proc_code(processing_method: str, name_zh: str = "") -> str:
    """Classify processing method into HerbID-STD-02 1-digit proc_code ('0'-'3')."""
    text = f"{processing_method} {name_zh}"
    if any(
        k in text
        for k in (
            "酒炙",
            "酒炖",
            "醋炙",
            "醋蒸",
            "醋淬",
            "盐炙",
            "蜜炙",
            "姜炙",
            "油炙",
            "炙",
        )
    ):
        return "2"
    if any(k in text for k in ("清炒", "麸炒", "炒焦", "炒炭", "炒")):
        return "1"
    if any(
        k in text
        for k in (
            "黑豆汁制",
            "姜矾制",
            "甘草水制",
            "盐胆水",
            "砂烫",
            "烫",
            "燀",
            "煅",
            "熏制",
            "发酵",
            "炮制",
            "蒸制",
            "烘烤",
            "去胶",
            "制",
        )
    ):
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
    visual_match_score: float  # F_i
    knowledge_match_score: float  # K_i
    supporting_traits: List[str]
    conflicts: List[str]
    fatal_conflicts: List[str]


class PharmacopoeiaKB:
    """SQLite-backed L3 pure-visual pharmacopoeia knowledge base (HerbID-STD-02/03)."""

    def __init__(self, db_path: Path = DEFAULT_KB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._ensure_schema()
        self._old_ids: Dict[str, str] = {}
        self._cache_loaded: bool = False
        self._herb_by_id: Dict[str, HerbInfo] = {}
        self._herb_by_name: Dict[str, str] = {}
        self._alias_to_id: Dict[str, str] = {}
        self._traits_by_id: Dict[str, List[TraitRule]] = {}
        self._confusable_pairs: set[Tuple[str, str]] = set()
        self._pair_diff_traits: Dict[Tuple[str, str], List[str]] = {}
        self._atlas_ref_by_herb_id: Dict[str, str] = {}

    def invalidate_cache(self) -> None:
        self._cache_loaded = False

    def _ensure_cache(self) -> None:
        if self._cache_loaded:
            return
        self._herb_by_id = {}
        self._herb_by_name = {}
        for row in self.conn.execute("SELECT * FROM herbs").fetchall():
            info = HerbInfo(
                herb_id=row["herb_id"],
                name_zh=row["name_zh"],
                part_code=row["part_code"],
                part_category=row["part_category"],
                proc_code=row["proc_code"],
                processing_method=row["processing_method"],
                risk_level=row["risk_level"],
            )
            self._herb_by_id[info.herb_id] = info
            self._herb_by_name[info.name_zh] = info.herb_id

        self._alias_to_id = {
            r["raw_label"]: r["herb_id"]
            for r in self.conn.execute(
                "SELECT raw_label, herb_id FROM dataset_aliases"
            ).fetchall()
        }
        self._traits_by_id = {}
        for r in self.conn.execute("SELECT * FROM herb_traits").fetchall():
            self._traits_by_id.setdefault(r["herb_id"], []).append(
                TraitRule(
                    trait_key=r["trait_key"],
                    expected_values=json.loads(r["expected_values"]),
                    discriminative_weight=float(r["discriminative_weight"]),
                    conflict_is_fatal=bool(r["conflict_is_fatal"]),
                )
            )
        self._confusable_pairs = set()
        self._pair_diff_traits = {}
        for r in self.conn.execute(
            "SELECT herb_a, herb_b, key_diff_traits FROM confusable_pairs"
        ).fetchall():
            pair = (r["herb_a"], r["herb_b"])
            self._confusable_pairs.add(pair)
            diffs = json.loads(r["key_diff_traits"]) if r["key_diff_traits"] else []
            self._pair_diff_traits[pair] = diffs
            self._pair_diff_traits[(r["herb_b"], r["herb_a"])] = diffs

        self._atlas_ref_by_herb_id = {}
        self._old_ids = dict(
            self.conn.execute(
                "SELECT old_id,herb_id FROM historical_ids WHERE namespace='kb'"
            )
        )
        for row in self.conn.execute(
            "SELECT herb_id,title_override FROM monograph_details WHERE title_override IS NOT NULL"
        ):
            self._herb_by_name.setdefault(row["title_override"], row["herb_id"])
        for row in self.conn.execute("""
            SELECT h.herb_id, d.decoction_img, d.plate_img, d.provenance_json
            FROM herbs h JOIN monograph_details d ON d.herb_id=coalesce(h.parent_id,h.herb_id)
        """):
            # 外部基原照片和示意图不能作饮片参考。
            display_only = json.loads(row["provenance_json"] or "{}").get("plate")
            img = row["decoction_img"] or (None if display_only else row["plate_img"])
            if img:
                self._atlas_ref_by_herb_id[row["herb_id"]] = img
        self._cache_loaded = True

    def _ensure_schema(self) -> None:
        if self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='view' AND name='herb_catalog'"
        ).fetchone():
            return
        if self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='herbs'"
        ).fetchone():
            if self.conn.execute("SELECT 1 FROM herbs LIMIT 1").fetchone():
                self.conn.close()
                raise RuntimeError(
                    "旧版知识库需先备份并运行 scripts/unify_hb.py，禁止启动时覆盖。"
                )
        self.conn.executescript(SCHEMA_SQL)
        with self.conn:
            self.conn.execute("BEGIN")
            install(self.conn)

    def resolve_id(self, code: str, namespace: str = "kb") -> Optional[str]:
        """默认只接收现行或旧知识库编号。旧图录及早期 CSV 必须显式指定来源。"""
        self._ensure_cache()
        if namespace == "kb":
            return code if code in self._herb_by_id else self._old_ids.get(code)
        row = self.conn.execute(
            "SELECT herb_id FROM historical_ids WHERE namespace=? AND old_id=?",
            (namespace, code),
        ).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self.conn.close()

    def seed_all(self) -> Dict[str, int]:
        """仅初始化空库，保留已审核的编号、性状和本地专论。"""
        cur = self.conn.cursor()
        if not cur.execute("SELECT 1 FROM herbs LIMIT 1").fetchone():
            load_registry(self.conn, PROJECT_ROOT / "data")
            self.invalidate_cache()
        return {
            "total_herbs": cur.execute("SELECT COUNT(*) FROM herbs").fetchone()[0],
            "total_traits": cur.execute("SELECT COUNT(*) FROM herb_traits").fetchone()[
                0
            ],
            "total_confusable_pairs": cur.execute(
                "SELECT COUNT(*) FROM confusable_pairs"
            ).fetchone()[0],
            "dataset_aliases": cur.execute(
                "SELECT COUNT(*) FROM dataset_aliases"
            ).fetchone()[0],
            "toxic_herbs": cur.execute(
                "SELECT COUNT(*) FROM herbs WHERE risk_level = 'TOXIC'"
            ).fetchone()[0],
            "high_risk_herbs": cur.execute(
                "SELECT COUNT(*) FROM herbs WHERE risk_level = 'HIGH'"
            ).fetchone()[0],
        }

    # Backwards-compatible convenience aliases
    def seed_core40(self) -> Dict[str, int]:
        return self.seed_all()

    def seed_nbtcm20(self) -> Dict[str, int]:
        return self.seed_all()

    def seed_chm100(self) -> Dict[str, int]:
        return self.seed_all()

    def get_herb(self, herb_id: str) -> Optional[HerbInfo]:
        self._ensure_cache()
        return self._herb_by_id.get(self.resolve_id(herb_id) or herb_id)

    def get_herb_by_name(self, name_zh: str) -> Optional[HerbInfo]:
        self._ensure_cache()
        hid = self._herb_by_name.get(name_zh)
        return self._herb_by_id.get(hid) if hid else None

    def get_herb_by_latin_or_name(self, key: str) -> Optional[HerbInfo]:
        """Resolve a herb by standardized herb_id, Chinese name, or external dataset alias."""
        self._ensure_cache()
        resolved = self.resolve_id(key)
        if resolved:
            return self._herb_by_id[resolved]
        hid = self._herb_by_name.get(key) or self._alias_to_id.get(key)
        return self._herb_by_id.get(hid) if hid else None

    def get_traits(self, herb_id: str) -> List[TraitRule]:
        self._ensure_cache()
        return list(self._traits_by_id.get(self.resolve_id(herb_id) or herb_id, ()))

    def has_confusable_pair(self, candidate_ids: Sequence[str]) -> bool:
        cset = {self.resolve_id(k) or k for k in candidate_ids}
        if len(cset) < 2:
            return False
        self._ensure_cache()
        return any(a in cset and b in cset for a, b in self._confusable_pairs)

    def get_pair_diff_traits(self, herb_a_id: str, herb_b_id: str) -> List[str]:
        """Return key discriminative visual trait keys between two candidates (KB pair or trait diff)."""
        self._ensure_cache()
        explicit = self._pair_diff_traits.get(
            (
                self.resolve_id(herb_a_id) or herb_a_id,
                self.resolve_id(herb_b_id) or herb_b_id,
            )
        )
        if explicit:
            return list(explicit)
        ta = {
            r.trait_key: (set(r.expected_values), r.discriminative_weight)
            for r in self.get_traits(herb_a_id)
            if r.trait_key != "part_category"
        }
        tb = {
            r.trait_key: (set(r.expected_values), r.discriminative_weight)
            for r in self.get_traits(herb_b_id)
            if r.trait_key != "part_category"
        }
        scored: List[Tuple[float, str]] = []
        for k in set(ta) | set(tb):
            va, wa = ta.get(k, (set(), 0.0))
            vb, wb = tb.get(k, (set(), 0.0))
            if va != vb:
                scored.append((max(wa, wb), k))
        scored.sort(reverse=True)
        return [k for _, k in scored[:4]] or [
            "shape",
            "surface_color",
            "surface_texture",
            "cross_section_pattern",
        ]

    def get_atlas_ref_image(
        self, herb_id: str, atlas_img_dir: Optional[Path] = None
    ) -> Optional[Path]:
        """Resolve official 6-volume pharmacopoeia reference image for a herb_id if available."""
        self._ensure_cache()
        base_dir = atlas_img_dir or (PROJECT_ROOT / "data" / "atlas" / "images")
        img_name = self._atlas_ref_by_herb_id.get(self.resolve_id(herb_id) or herb_id)
        if img_name:
            p = base_dir / img_name
            if p.is_file():
                return p
        return None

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

        def _match_score(
            observed: Any, expected: List[str], is_fatal: bool
        ) -> Optional[float]:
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
            ms = _match_score(
                obs_vis.get(rule.trait_key),
                rule.expected_values,
                rule.conflict_is_fatal,
            )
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
        k_score = max(
            0.0, base_k - 0.06 * soft_conflict_count - 0.45 * len(fatal_conflicts)
        )

        return TraitEvidenceScore(
            visual_match_score=round(f_score, 4),
            knowledge_match_score=round(k_score, 4),
            supporting_traits=supporting,
            conflicts=conflicts,
            fatal_conflicts=fatal_conflicts,
        )
