"""只读核对 HB 迁移前后的药名、规格、模型类别、数据集、图文和识别规则。"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.knowledge.unified import search_catalog

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def check(value, context):
    if not value:
        raise ValueError(f"HB 核验失败：{context}")


def verify(before: Path, after: Path):
    old = sqlite3.connect(f"file:{before}?mode=ro", uri=True)
    old.row_factory = sqlite3.Row
    check(after.is_file(), after)
    kb = PharmacopoeiaKB(after)
    db = kb.conn
    db.execute("PRAGMA query_only=ON")
    old_names = dict(old.execute("SELECT herb_id,name_zh FROM herbs"))
    ref = dict(old.execute("SELECT raw_label,herb_id FROM dataset_aliases"))
    ref.update((v, k) for k, v in old_names.items())
    new_names = dict(db.execute("SELECT herb_id,name_zh FROM herbs"))
    check(
        len(new_names) == len(old_names) == 790
        and set(new_names.values()) == set(old_names.values()),
        "品名集合",
    )
    check(not db.execute("PRAGMA foreign_key_check").fetchall(), "外键")
    check(db.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "完整性")
    check(
        db.execute("SELECT count(*) FROM herbs WHERE herb_id LIKE 'YD-%'").fetchone()[0]
        == 0,
        "YD 残留",
    )
    for r in old.execute("SELECT * FROM herbs"):
        old_id = r["herb_id"]
        info = kb.get_herb(old_id)
        if info is None:
            raise ValueError(old_id)
        check(info.name_zh == r["name_zh"], old_id)
        check(
            info.herb_id[:8] == f"HB-{info.part_code}-{info.proc_code}-"
            and info.herb_id[8:].isdigit()
            and len(info.herb_id) == 11,
            info.herb_id,
        )
        for field in ("proc_code", "processing_method", "risk_level"):
            check(getattr(info, field) == r[field], (old_id, field))
        if old_id.startswith("HB-") and old_id[3:5] == r["part_code"]:
            check(info.herb_id == old_id, old_id)
        if r["name_zh"] != "亚乎奴":
            check(info.part_code == r["part_code"], old_id)

    def equivalent(conn, names):
        return (
            Counter(
                (names[k], t, v, w, f)
                for k, t, v, w, f in conn.execute(
                    "SELECT herb_id,trait_key,expected_values,discriminative_weight,conflict_is_fatal FROM herb_traits"
                )
            ),
            Counter(
                (p, names[a], names[b], diff, risk)
                for p, a, b, diff, risk in conn.execute(
                    "SELECT * FROM confusable_pairs"
                )
            ),
            Counter(
                (ds, label, names[k])
                for ds, label, k in conn.execute("SELECT * FROM dataset_aliases")
            ),
            Counter(
                (img, names[k], *rest)
                for img, k, *rest in conn.execute("SELECT * FROM standard_images")
            ),
        )

    check(
        equivalent(old, old_names) == equivalent(db, new_names),
        "规则、易混对、别名或参考图变动",
    )
    items = search_catalog(db, 1, "", "", "", 1, 60, True, True)["items"]
    check(
        len(items) == 646 and sum(i["has_monograph"] for i in items) == 592, "主条目数"
    )
    by_spec = {s["herb_id"]: i for i in items for s in i["specs"]}
    check(len(by_spec) == sum(len(i["specs"]) for i in items) == 790, "规格映射")
    for b in old.execute("SELECT * FROM book_monographs"):
        new_id = kb.resolve_id(b["legacy_book_id"], "book")
        i = by_spec[new_id]
        check(
            i["name_zh"] == b["name_zh"]
            and i["herb_id"] == kb.resolve_id(b["book_id"]),
            b["name_zh"],
        )
        check(
            set(i["alias_ids"])
            == {kb.resolve_id(x) for x in json.loads(b["kb_herb_ids_json"])},
            b["book_id"],
        )
        a = db.execute(
            "SELECT * FROM book_monographs WHERE book_id=?", (new_id,)
        ).fetchone()
        for field in (
            "sections_json",
            "latin_name",
            "vol",
            "text_page",
            "plate_page",
            "plate_img",
            "decoction_img",
            "extra_images_json",
            "provenance_json",
            "toxicity_note",
        ):
            check(a[field] == b[field], (new_id, field))
        prov = json.loads(b["provenance_json"] or "{}")
        img = b["decoction_img"] or (None if prov.get("plate") else b["plate_img"])
        for child in i["alias_ids"]:
            actual = kb.get_atlas_ref_image(child)
            check((actual.name if actual else None) == img, child)

    def resolve(label):
        h = kb.get_herb_by_latin_or_name(label)
        check(h and h.name_zh == old_names[ref[label]] and h.herb_id in by_spec, label)
        return h.herb_id

    for manifest in sorted(ROOT.glob("models/herbid*/manifest.json")):
        labels = json.loads(manifest.read_text())["labels"]
        check(len({resolve(n) for n in labels}) == len(labels), manifest)
        print(manifest.parent.name, len(labels))
    count = 0
    for p in sorted(DATA.glob("*/split*.csv")):
        with p.open(encoding="utf-8-sig") as f:
            labels = Counter(
                r.get("class", r.get("name_zh", r.get("class_name")))
                for r in csv.DictReader(f)
            )
        for name in labels:
            resolve(name)
        print(p.parent.name, len(labels), sum(labels.values()))
        count += sum(labels.values())
    print("划分表行数（含跨表重复）", count)
    old.close()
    kb.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--before", type=Path, default=DATA / "backup_pre_hb_20261222/herbid_kb.sqlite3"
    )
    parser.add_argument("--after", type=Path, default=DATA / "herbid_kb.sqlite3")
    args = parser.parse_args()
    verify(args.before, args.after)
