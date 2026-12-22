"""按 HB 编号补入六卷图鉴以外的图文资料。默认仅在内存中演练。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from herbid.knowledge.unified import CATALOG_VIEW

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/herbid_kb.sqlite3"
RECORDS = ROOT / "docs/药典补充来源_54条.json"


def supplement(db: sqlite3.Connection, records: dict) -> None:
    db.execute("PRAGMA foreign_keys=ON")
    with db:
        db.execute("BEGIN IMMEDIATE")
        if len(records) != 54:
            raise ValueError("补充资料应有 54 条")
        db.execute("DROP VIEW herb_catalog")
        db.execute(CATALOG_VIEW)
        for hid, record in records.items():
            herb = db.execute(
                "SELECT name_zh FROM herb_catalog WHERE book_id=?", (hid,)
            ).fetchone()
            if not herb or herb[0] != record["name"]:
                raise ValueError(f"编号与药名不一致 {hid}")
            image = ROOT / "data/atlas/images" / record["plate"]
            if hashlib.sha256(image.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"图像内容有变 {hid}")
            if (
                record["record_type"] != "supplement"
                or not record["sources"]
                or not record["credit"]
            ):
                raise ValueError(f"缺少出处 {hid}")
            source = record.copy()
            sections = source.pop("sections")
            if not sections["source"] or not sections["appearance"]:
                raise ValueError(f"缺少介绍 {hid}")
            result = db.execute(
                """
                INSERT INTO monograph_details(herb_id,plate_img,plate_label,sections_json,provenance_json)
                VALUES(?,?,?,?,?)
                ON CONFLICT(herb_id) DO UPDATE SET
                plate_img=excluded.plate_img,plate_label=excluded.plate_label,
                sections_json=excluded.sections_json,provenance_json=excluded.provenance_json
                WHERE legacy_book_id IS NULL AND json_extract(provenance_json,'$.record_type')='supplement'
                """,
                (
                    hid,
                    image.name,
                    record["label"],
                    json.dumps(sections, ensure_ascii=False),
                    json.dumps(source, ensure_ascii=False),
                ),
            )
            if result.rowcount != 1:
                raise ValueError(f"不能覆盖已有专论 {hid}")
        if db.execute("SELECT count(*) FROM book_monographs").fetchone()[0] != 592:
            raise ValueError("六卷专论数量异常")
        if (
            db.execute("PRAGMA foreign_key_check").fetchall()
            or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
        ):
            raise ValueError("数据库检查失败")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with sqlite3.connect(
        f"file:{DB}?mode=rw" if args.apply else ":memory:", uri=True
    ) as conn:
        if not args.apply:
            with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as original:
                original.backup(conn)
        supplement(conn, json.loads(RECORDS.read_text(encoding="utf-8")))
        print("已写入正式库" if args.apply else "演练通过")
