"""将 2026-12-22 补图版迁移到 HB v3。默认只在副本演练，--apply 才写入。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path

from herbid.knowledge.unified import PARTS, install

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB = DATA / "herbid_kb.sqlite3"
SOURCE = "6d2b77ec064054099fda314e008c8139c6087629f3c9878fa6f654926f636bae"
REGISTRY = "herbid_kb_export.csv"
PAIRS = "herbid_confusable_pairs_export.csv"
FIELDS = [
    "形状",
    "切制片型",
    "表面色泽",
    "表面纹理",
    "特殊结构",
    "断面颜色",
    "断面特征",
    "根茎结构",
]
TRAITS = [
    "shape",
    "cut_type",
    "surface_color",
    "surface_texture",
    "special_structures",
    "cross_section_color",
    "cross_section_pattern",
    "rhizome_structure",
]
# 依已有专论来源段修正此前填成大类或截断的具体药用部位。
PART_TEXT = {
    "血余炭": "人发炭化物",
    "蜂蜜": "蜜蜂所酿的蜜",
    "蜂蜡": "蜜蜂分泌的蜡",
    "大青盐": "湖盐结晶体",
    "天然冰片": "樟的新鲜枝、叶提取加工品",
    "艾片": "艾纳香新鲜叶提取的结晶",
    "五倍子": "叶上的虫瘿",
    "胆南星": "天南星与动物胆汁加工品",
    "皂矾": "水绿矾矿石",
    "钟乳石": "方解石族方解石",
}


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def allocate(rows):
    """冻结所有已签发 HB 序号，包括此次停用的号码。"""
    high = defaultdict(int)
    result = {}
    for r in rows:
        old = r["herb_id"]
        if old.startswith("HB-"):
            high[old[:8]] = max(high[old[:8]], int(old[8:]))
    for r in sorted(rows, key=lambda x: x["herb_id"]):
        old = r["herb_id"]
        prefix = f"HB-{r['part_code']}-{r['proc_code']}-"
        if old.startswith(prefix):
            result[old] = old
        else:
            high[prefix] += 1
            require(high[prefix] <= 999, "组内序号已满")
            result[old] = prefix + f"{high[prefix]:03d}"
    require(len(set(result.values())) == len(rows), "编号冲突")
    return result


def migrate(c, old_export):
    c.row_factory = sqlite3.Row
    rows = [dict(r) for r in c.execute("SELECT * FROM herbs")]
    books = list(c.execute("SELECT * FROM book_monographs"))
    require((len(rows), len(books)) == (790, 592), "知识库版本不符")
    by_id = {r["herb_id"]: r for r in rows}
    groups = {b["book_id"]: b["group_code"] for b in books}
    fixes = []
    for r in rows:
        old = r["herb_id"]
        before = r["part_code"]
        if r["name_zh"] == "亚乎奴":  # 原文为锡生藤干燥全株
            r.update(part_code="03", part_category=PARTS["03"][0])
        if old[3:5] != (before if old.startswith("HB-") else groups[old]):
            fixes.append(
                [
                    r["name_zh"],
                    old,
                    "部位" if old.startswith("HB-") else "大类",
                    old[3:5],
                    before,
                    r["part_code"],
                    r["part_category"],
                    PARTS[r["part_code"]][1],
                    PARTS[r["part_code"]][2],
                ]
            )
    ids = allocate(rows)
    require(
        len(fixes) == 27 and sum(k != v for k, v in ids.items()) == 132, "变更数不符"
    )
    names = {r["name_zh"]: ids[r["herb_id"]] for r in rows}
    c.execute("ALTER TABLE book_monographs RENAME TO old_books")
    for r in rows:
        old = r["herb_id"]
        if ids[old] == old:
            continue
        for table, field in [
            ("herb_traits", "herb_id"),
            ("dataset_aliases", "herb_id"),
            ("standard_images", "herb_id"),
            ("confusable_pairs", "herb_a"),
            ("confusable_pairs", "herb_b"),
        ]:
            c.execute(f"UPDATE {table} SET {field}=? WHERE {field}=?", (ids[old], old))
        c.execute(
            "UPDATE herbs SET herb_id=?,part_code=?,part_category=? WHERE herb_id=?",
            (ids[old], r["part_code"], r["part_category"], old),
        )
    install(c)
    c.executemany("INSERT INTO historical_ids VALUES('kb',?,?)", ids.items())
    c.executemany(
        "INSERT INTO historical_ids VALUES('export_20261201',?,?)",
        [(r["内部编码"], names[r["中文品名"]]) for r in old_export],
    )
    linked = set()
    fields = [
        "latin_name",
        "medicinal_part",
        "origin_species",
        "dimensions_text",
        "toxicity_note",
        "vol",
        "text_page",
        "plate_page",
        "plate_img",
        "plate_label",
        "decoction_img",
        "decoction_label",
        "sections_json",
        "extra_images_json",
        "provenance_json",
        "legacy_book_id",
    ]
    for b in books:
        old = b["book_id"]
        main = ids[old]
        name = b["name_zh"]
        h = by_id[old]
        children = json.loads(b["kb_herb_ids_json"])
        require(children[0] == old and not linked.intersection(children), name)
        linked.update(children)
        for child in children[1:]:
            c.execute(
                "UPDATE herbs SET parent_id=? WHERE herb_id=?", (main, ids[child])
            )
        c.execute(
            "INSERT INTO historical_ids VALUES('book',?,?)", (b["legacy_book_id"], main)
        )
        for alias in json.loads(b["aliases_json"]):
            if alias not in names:
                c.execute(
                    "INSERT OR IGNORE INTO dataset_aliases VALUES('atlas_legacy',?,?)",
                    (alias, main),
                )
        data = {k: b[k] for k in fields}
        traits = c.execute(
            "SELECT traits_json FROM herb_specs WHERE herb_id=?", (main,)
        ).fetchone()[0]
        data.update(
            herb_id=main,
            title_override=name if name != h["name_zh"] else None,
            medicinal_part=PART_TEXT.get(name, b["medicinal_part"]),
            source_processing=b["processing_method"]
            if b["processing_method"] != h["processing_method"]
            else None,
            source_traits=b["traits_json"]
            if json.loads(traits) != json.loads(b["traits_json"])
            else None,
            source_confusable=b["confusable_json"],
        )
        c.execute(
            f"INSERT INTO monograph_details ({','.join(data)}) VALUES ({','.join(':' + k for k in data)})",
            data,
        )
    require(len(linked) == 736, "图录关联数不符")
    c.execute("DROP TABLE old_books")
    require(not c.execute("PRAGMA foreign_key_check").fetchall(), "外键检查失败")
    require(c.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "数据库损坏")
    require(
        c.execute("SELECT count(*) FROM herb_catalog").fetchone()[0] == 646,
        "主药数不符",
    )
    require(
        c.execute("SELECT count(*) FROM herb_specs").fetchone()[0] == 790, "规格数不符"
    )
    require(
        c.execute(
            "SELECT count(*) FROM herbs WHERE herb_id NOT GLOB 'HB-[0-9][0-9]-[0-3]-[0-9][0-9][0-9]' OR substr(herb_id,4,2)<>part_code OR substr(herb_id,7,1)<>proc_code"
        ).fetchone()[0]
        == 0,
        "编码字段不一致",
    )
    return ids, fixes


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def export(c, out, ids, fixes):
    result = []
    for r in c.execute("SELECT * FROM herb_specs ORDER BY herb_id"):
        hid = r["herb_id"]
        traits = json.loads(r["traits_json"])
        rules = [
            [k, json.loads(v), w, f]
            for k, v, w, f in c.execute(
                "SELECT trait_key,expected_values,discriminative_weight,conflict_is_fatal FROM herb_traits WHERE herb_id=? ORDER BY id",
                (hid,),
            )
        ]
        aliases = [
            list(x)
            for x in c.execute(
                "SELECT dataset_name,raw_label FROM dataset_aliases WHERE herb_id=?",
                (hid,),
            )
        ]
        history = [
            list(x)
            for x in c.execute(
                "SELECT namespace,old_id FROM historical_ids WHERE herb_id=? ORDER BY namespace",
                (hid,),
            )
        ]
        result.append(
            [
                hid,
                r["name_zh"],
                r["part_code"],
                r["part_category"],
                r["proc_code"],
                r["processing_method"],
                r["risk_level"],
                *["、".join(traits.get(k, [])) for k in TRAITS],
                r["primary_id"],
                r["group_code"],
                r["group_name"],
                dump(rules),
                dump(aliases),
                dump(history),
            ]
        )
    write_csv(
        out / REGISTRY,
        [
            "内部编码",
            "中文品名",
            "部位码",
            "药用部位",
            "炮制码",
            "炮制方法",
            "风险等级",
            *FIELDS,
            "主条目编号",
            "大类码",
            "目录大类",
            "性状规则",
            "数据集别名",
            "历史编号",
        ],
        result,
    )
    pairs = c.execute(
        "SELECT p.pair_id,p.risk_flag,p.herb_a,a.name_zh,p.herb_b,b.name_zh,p.key_diff_traits FROM confusable_pairs p JOIN herbs a ON p.herb_a=a.herb_id JOIN herbs b ON p.herb_b=b.herb_id ORDER BY p.pair_id"
    )
    write_csv(
        out / PAIRS,
        [
            "易混对编码",
            "风险等级",
            "饮片A编码",
            "饮片A",
            "饮片B编码",
            "饮片B",
            "关键视觉区分性状",
        ],
        [[*r[:-1], "、".join(json.loads(r[-1]))] for r in pairs],
    )
    write_csv(
        out / "HB分类修正.csv",
        [
            "药名",
            "原编号",
            "旧号类别含义",
            "旧号类别码",
            "原库部位码",
            "现部位码",
            "现部位",
            "现大类码",
            "现大类",
            "新编号",
        ],
        [x + [ids[x[1]]] for x in fixes],
    )
    write_csv(
        out / "HB编号对照.csv",
        ["原知识库编号", "新编号", "规格名", "主条目编号", "旧图录编号", "旧CSV编号"],
        c.execute("""SELECT k.old_id,h.herb_id,h.name_zh,h.primary_id,b.old_id,e.old_id FROM herb_specs h
              JOIN historical_ids k ON k.namespace='kb' AND k.herb_id=h.herb_id
              LEFT JOIN historical_ids e ON e.namespace='export_20261201' AND e.herb_id=h.herb_id
              LEFT JOIN historical_ids b ON b.namespace='book' AND b.herb_id=h.primary_id ORDER BY h.herb_id"""),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    require(
        hashlib.sha256(DB.read_bytes()).hexdigest() == SOURCE, "不是目标快照，已停止"
    )
    out = ROOT / "tmp/hb"
    out.mkdir(parents=True, exist_ok=True)
    with (DATA / REGISTRY).open(encoding="utf-8-sig") as f:
        old_export = list(csv.DictReader(f))
    if old_export and "历史编号" in old_export[0]:
        old_export = [
            {"内部编码": code, "中文品名": r["中文品名"]}
            for r in old_export
            for ns, code in json.loads(r["历史编号"])
            if ns == "export_20261201"
        ]
    require(
        len(old_export) == len({r["中文品名"] for r in old_export}) == 641,
        "旧导出不完整",
    )
    target = out / "trial.sqlite3"
    with (
        sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as source,
        sqlite3.connect(target) as trial,
    ):
        source.backup(trial)
        trial.execute("PRAGMA foreign_keys=ON")
        trial.execute("BEGIN IMMEDIATE")
        trial.execute("PRAGMA defer_foreign_keys=ON")
        ids, fixes = migrate(trial, old_export)
        trial.commit()
        export(trial, out, ids, fixes)
        print("790 个规格，646 个主条目，592 篇专论，27 处分类修复")
    if not args.apply:
        return
    backup = DATA / "backup_pre_hb_20261222"
    backup.mkdir()
    for path in [DB, DATA / REGISTRY, DATA / PAIRS]:
        shutil.copy2(path, backup / path.name)
    require(
        hashlib.sha256((backup / DB.name).read_bytes()).hexdigest() == SOURCE,
        "源文件已变化",
    )
    with sqlite3.connect(DB) as active:
        active.execute("PRAGMA foreign_keys=ON")
        active.execute("BEGIN IMMEDIATE")
        active.execute("PRAGMA defer_foreign_keys=ON")
        require(migrate(active, old_export) == (ids, fixes), "与演练不同")
    for file in [REGISTRY, PAIRS]:
        shutil.copyfile(out / file, DATA / file)
    for file in ["HB分类修正.csv", "HB编号对照.csv"]:
        shutil.copyfile(out / file, ROOT / "docs" / file)


if __name__ == "__main__":
    main()
