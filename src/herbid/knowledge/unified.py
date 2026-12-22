"""HB 主数据。图录是按主药聚合的只读视图，不再保存一套药材字段。"""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

PARTS = {
    "01": ("根及根茎类", "01", "根茎类"),
    "02": ("果实种子类", "02", "果实种子"),
    "03": ("全草类", "03", "全草花叶"),
    "04": ("花类", "03", "全草花叶"),
    "05": ("叶类", "03", "全草花叶"),
    "06": ("皮类", "04", "茎木皮类"),
    "07": ("茎木类", "04", "茎木皮类"),
    "08": ("菌藻树脂及其他", "06", "菌藻矿物"),
    "09": ("动物类", "05", "动物类"),
    "10": ("矿物类", "06", "菌藻矿物"),
}

SCHEMA = """
ALTER TABLE herbs ADD COLUMN parent_id TEXT REFERENCES herbs(herb_id) DEFERRABLE INITIALLY DEFERRED;
CREATE INDEX herbs_parent ON herbs(parent_id);
CREATE UNIQUE INDEX trait_per_herb ON herb_traits(herb_id,trait_key);
CREATE TABLE part_codes(
 part_code TEXT PRIMARY KEY, part_category TEXT UNIQUE NOT NULL,
 group_code TEXT NOT NULL, group_name TEXT NOT NULL
);
CREATE TABLE historical_ids(
 namespace TEXT NOT NULL, old_id TEXT NOT NULL, herb_id TEXT NOT NULL REFERENCES herbs,
 PRIMARY KEY(namespace,old_id)
);
CREATE INDEX history_target ON historical_ids(herb_id);
CREATE TABLE monograph_details(
 herb_id TEXT PRIMARY KEY REFERENCES herbs,
 title_override TEXT UNIQUE, latin_name TEXT, medicinal_part TEXT, origin_species TEXT,
 dimensions_text TEXT, toxicity_note TEXT, vol INTEGER, text_page INTEGER, plate_page INTEGER,
 plate_img TEXT, plate_label TEXT, decoction_img TEXT, decoction_label TEXT,
 sections_json TEXT NOT NULL, extra_images_json TEXT, provenance_json TEXT,
 legacy_book_id TEXT UNIQUE, source_processing TEXT, source_traits TEXT, source_confusable TEXT
);
CREATE TRIGGER protect_hb BEFORE UPDATE OF herb_id ON herbs WHEN new.herb_id<>old.herb_id
BEGIN SELECT RAISE(ABORT,'HB identifiers are immutable'); END;
CREATE TRIGGER valid_hb BEFORE INSERT ON herbs
WHEN new.herb_id IS NULL OR new.herb_id NOT GLOB 'HB-[0-9][0-9]-[0-3]-[0-9][0-9][0-9]'
 OR substr(new.herb_id,9)='000' OR substr(new.herb_id,4,2)<>new.part_code
 OR substr(new.herb_id,7,1)<>new.proc_code
 OR NOT EXISTS(SELECT 1 FROM part_codes WHERE part_code=new.part_code AND part_category=new.part_category)
 OR EXISTS(SELECT 1 FROM historical_ids WHERE namespace='kb' AND old_id=new.herb_id AND herb_id<>new.herb_id)
BEGIN SELECT RAISE(ABORT,'Invalid or retired HB identifier'); END;
CREATE TRIGGER protect_codes BEFORE UPDATE OF part_code,part_category,proc_code ON herbs
WHEN new.part_code<>old.part_code OR new.part_category<>old.part_category OR new.proc_code<>old.proc_code
BEGIN SELECT RAISE(ABORT,'Classification change requires HB migration'); END;
CREATE TRIGGER valid_parent BEFORE UPDATE OF parent_id ON herbs
WHEN new.parent_id IS NOT NULL AND (new.parent_id=new.herb_id
 OR NOT EXISTS(SELECT 1 FROM herbs WHERE herb_id=new.parent_id AND parent_id IS NULL AND part_code=new.part_code)
 OR EXISTS(SELECT 1 FROM herbs WHERE parent_id=new.herb_id)
 OR EXISTS(SELECT 1 FROM monograph_details WHERE herb_id=new.herb_id))
BEGIN SELECT RAISE(ABORT,'Invalid catalog parent'); END;
CREATE TRIGGER valid_insert_parent BEFORE INSERT ON herbs
WHEN new.parent_id IS NOT NULL AND NOT EXISTS(
 SELECT 1 FROM herbs WHERE herb_id=new.parent_id AND parent_id IS NULL AND part_code=new.part_code)
BEGIN SELECT RAISE(ABORT,'Invalid catalog parent'); END;
CREATE TRIGGER valid_monograph BEFORE INSERT ON monograph_details
WHEN NOT EXISTS(SELECT 1 FROM herbs WHERE herb_id=new.herb_id AND parent_id IS NULL)
BEGIN SELECT RAISE(ABORT,'Monograph requires primary herb'); END;
CREATE TRIGGER protect_monograph BEFORE UPDATE OF herb_id ON monograph_details
WHEN new.herb_id IS NOT old.herb_id
BEGIN SELECT RAISE(ABORT,'Cannot reassign a monograph'); END;
CREATE VIEW herb_specs AS
 SELECT h.*,coalesce(h.parent_id,h.herb_id) AS primary_id,p.group_code,p.group_name,
 (SELECT json_group_object(trait_key,json(expected_values)) FROM herb_traits t
  WHERE t.herb_id=h.herb_id AND trait_key<>'part_category') AS traits_json
 FROM herbs h JOIN part_codes p USING(part_code);
"""

CATALOG_VIEW = """CREATE VIEW herb_catalog AS
 SELECT h.herb_id AS book_id,coalesce(d.title_override,h.name_zh) AS name_zh,
 h.part_code,h.part_category,h.proc_code,h.processing_method,h.risk_level,
 h.group_code,h.group_name,h.traits_json,d.legacy_book_id IS NOT NULL AS has_monograph,
 d.latin_name,d.medicinal_part,d.origin_species,d.dimensions_text,d.toxicity_note,
 d.vol,d.text_page,d.plate_page,d.plate_img,d.plate_label,d.decoction_img,d.decoction_label,
 d.sections_json,d.extra_images_json,d.provenance_json,d.legacy_book_id,
 d.source_processing,d.source_traits,d.source_confusable,
 (SELECT json_group_array(herb_id) FROM (
    SELECT herb_id FROM herbs s WHERE s.herb_id=h.herb_id OR s.parent_id=h.herb_id
    ORDER BY parent_id IS NOT NULL, herb_id)) AS kb_herb_ids_json
 FROM herb_specs h LEFT JOIN monograph_details d ON d.herb_id=h.herb_id
 WHERE h.parent_id IS NULL;"""

SCHEMA += (
    CATALOG_VIEW
    + """
CREATE VIEW book_monographs AS SELECT c.*,
 json_extract(sections_json,'$.nature_flavor') AS nature_flavor,
 json_extract(sections_json,'$.functions') AS functions,
 json_extract(sections_json,'$.dosage') AS dosage,
 json_extract(sections_json,'$.storage') AS storage,
 json_extract(sections_json,'$.appearance') AS appearance_brief,
 source_confusable AS confusable_json,
 (SELECT json_group_array(s.name_zh) FROM herbs s
  WHERE (s.parent_id=c.book_id OR s.herb_id=c.book_id) AND s.name_zh<>c.name_zh) AS aliases_json
 FROM herb_catalog c WHERE has_monograph;
PRAGMA user_version=3;
"""
)


def install(db: sqlite3.Connection) -> None:
    # executescript 会隐式提交当前事务，迁移和约束必须一起回滚。
    statement = ""
    for line in SCHEMA.splitlines(True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    if statement.strip():
        raise ValueError("Incomplete HB schema")
    db.executemany(
        "INSERT INTO part_codes VALUES (?,?,?,?)", [(k, *v) for k, v in PARTS.items()]
    )


def load_registry(db: sqlite3.Connection, root: Path) -> None:
    """从跟随代码发布的固定编号快照初始化空库，不重排已有编号。"""
    with (root / "herbid_kb_export.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "主条目编号" not in rows[0]:
        raise ValueError("缺少新版 HB 编号表")
    with db:
        for row in rows:
            hid = row["内部编码"]
            db.execute(
                "INSERT INTO herbs(herb_id,name_zh,part_code,part_category,proc_code,processing_method,risk_level) VALUES(?,?,?,?,?,?,?)",
                (
                    hid,
                    row["中文品名"],
                    row["部位码"],
                    row["药用部位"],
                    row["炮制码"],
                    row["炮制方法"],
                    row["风险等级"],
                ),
            )
            for key, values, weight, fatal in json.loads(row["性状规则"]):
                db.execute(
                    "INSERT INTO herb_traits(herb_id,trait_key,expected_values,discriminative_weight,conflict_is_fatal) VALUES(?,?,?,?,?)",
                    (hid, key, json.dumps(values, ensure_ascii=False), weight, fatal),
                )
            for dataset, label in json.loads(row["数据集别名"]):
                db.execute(
                    "INSERT INTO dataset_aliases VALUES(?,?,?)", (dataset, label, hid)
                )
            for namespace, old_id in json.loads(row["历史编号"]):
                db.execute(
                    "INSERT INTO historical_ids VALUES(?,?,?)", (namespace, old_id, hid)
                )
        for row in rows:
            if row["内部编码"] != row["主条目编号"]:
                db.execute(
                    "UPDATE herbs SET parent_id=? WHERE herb_id=?",
                    (row["主条目编号"], row["内部编码"]),
                )
        with (root / "herbid_confusable_pairs_export.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            for pair in csv.DictReader(f):
                diff = list(filter(None, pair["关键视觉区分性状"].split("、")))
                db.execute(
                    "INSERT INTO confusable_pairs VALUES(?,?,?,?,?)",
                    (
                        pair["易混对编码"],
                        pair["饮片A编码"],
                        pair["饮片B编码"],
                        json.dumps(diff, ensure_ascii=False),
                        pair["风险等级"],
                    ),
                )


def search_catalog(
    db: sqlite3.Connection,
    version: int,
    q: str,
    part_code: str,
    risk_level: str,
    page: int,
    page_size: int,
    show_all: bool,
    dedup: bool,
) -> dict:
    """目录与逐规格检索从同一批记录生成，筛选规格后再聚合。"""
    from collections import defaultdict
    from urllib.parse import quote

    specs = {}
    aliases = defaultdict(list)
    retired = defaultdict(list)
    pairs = defaultdict(list)
    for hid, label in db.execute("SELECT herb_id,raw_label FROM dataset_aliases"):
        aliases[hid].append(label)
    for hid, old in db.execute(
        "SELECT herb_id,old_id FROM historical_ids WHERE namespace='kb' AND old_id<>herb_id"
    ):
        retired[hid].append(old)
    for s in db.execute("SELECT * FROM herb_specs ORDER BY herb_id"):
        spec = dict(s)
        spec["traits"] = json.loads(spec.pop("traits_json"))
        spec["legacy_ids"] = retired[s["herb_id"]]
        specs[s["herb_id"]] = spec
    for a, b in db.execute("SELECT herb_a,herb_b FROM confusable_pairs"):
        pairs[a].append(b)
        pairs[b].append(a)
    catalog = {
        r["book_id"]: r
        for r in db.execute(
            "SELECT * FROM herb_catalog ORDER BY group_code,legacy_book_id IS NULL,legacy_book_id,book_id"
        )
    }
    query = q.strip().casefold()
    part_code = part_code.strip()
    risk_level = risk_level.strip()

    def matches(spec):
        if part_code and spec["part_code"] != part_code:
            return False
        if risk_level and spec["risk_level"] != risk_level:
            return False
        if not query:
            return True
        hid = spec["herb_id"]
        return any(
            query in str(v).casefold()
            for v in [
                hid,
                spec["name_zh"],
                catalog[spec["primary_id"]]["name_zh"],
                spec["processing_method"],
                spec["traits"],
                *aliases[hid],
                *retired[hid],
            ]
        )

    def image_url(name):
        return f"/atlas-img/{quote(name)}?v={version}" if name else None

    def atlas(row):
        if not row["has_monograph"] and not row["provenance_json"]:
            return None
        prov = json.loads(row["provenance_json"] or "{}")
        plate = image_url(row["plate_img"])
        if prov.get("diagram") == "bovis-calculus-sativus.svg":
            plate = "/assets/bovis-calculus-sativus.svg"
        return {
            "atlas_name": row["name_zh"],
            "match_mode": "book_synced" if row["has_monograph"] else "supplement",
            "latin_name": row["latin_name"],
            "vol": row["vol"],
            "text_page": row["text_page"],
            "plate_page": row["plate_page"],
            "provenance": prov,
            "text_pending": row["text_page"] is None and not prov.get("note"),
            "decoction_img": image_url(row["decoction_img"]),
            "decoction_label": row["decoction_label"],
            "plate_img": plate,
            "plate_label": row["plate_label"],
            "extra_images": [
                {
                    "slot": e.get("slot", "decoction"),
                    "label": e.get("label") or Path(e["img"]).stem,
                    "url": image_url(e["img"]),
                }
                for e in json.loads(row["extra_images_json"] or "[]")
                if e.get("img")
            ],
            "sections": json.loads(row["sections_json"] or "{}"),
        }

    selected = {k for k, v in specs.items() if matches(v)}
    parents = {specs[k]["primary_id"] for k in selected}
    keys = (
        [k for k in catalog if k in parents]
        if dedup
        else [k for k in specs if k in selected]
    )
    page = 1 if show_all else max(1, page)
    size = len(keys) if show_all else max(1, min(1000, page_size))
    items = []
    for key in keys[(page - 1) * size : page * size]:
        spec = specs[key]
        row = catalog[spec["primary_id"]]
        ids = json.loads(row["kb_herb_ids_json"]) if dedup else [key]
        name = row["name_zh"] if dedup else spec["name_zh"]
        names = list(
            dict.fromkeys(
                n for k in ids for n in [specs[k]["name_zh"], *aliases[k]] if n != name
            )
        )
        conf = list(json.loads(row["source_confusable"] or "[]")) if dedup else []
        for k in ids:
            for other in pairs[k]:
                pid = specs[other]["primary_id"]
                if dedup and pid == key:
                    continue
                target = catalog[pid]["name_zh"] if dedup else specs[other]["name_zh"]
                if target not in conf:
                    conf.append(target)
        items.append(
            dict(
                spec,
                name_zh=name,
                alias_ids=ids,
                aliases=names,
                linked_herbs=[
                    {"herb_id": k, "name_zh": specs[k]["name_zh"]} for k in ids
                ],
                medicinal_part=row["medicinal_part"] or "",
                dimensions_text=row["dimensions_text"] or "",
                toxicity_note=row["toxicity_note"] or "",
                processing_summary=spec["processing_method"],
                specs=[specs[k] for k in ids],
                confusable_with=conf,
                atlas=atlas(row),
                has_monograph=bool(row["has_monograph"]),
                legacy_ids=[old for k in ids for old in retired[k]],
            )
        )
    return {
        "total": len(keys),
        "raw_total": len(selected),
        "page": page,
        "page_size": size,
        "total_pages": 1 if show_all else (len(keys) + size - 1) // size,
        "count": len(items),
        "items": items,
    }
