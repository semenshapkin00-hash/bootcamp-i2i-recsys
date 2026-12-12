"""Audit predictions against requests, the active catalog, and contact history."""
import argparse
import csv
from pathlib import Path
import tempfile

import duckdb


def load_answer(db, path):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError(f"{path.name}: unexpected header")
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or not row[0]:
                raise ValueError(f"{path.name}:{line}: expected one request and one list")
            items = [int(token) for token in row[1].split()]
            if len(items) > 10 or len(items) != len(set(items)):
                raise ValueError(f"{path.name}:{line}: duplicate or oversized list")
            if " ".join(map(str, items)) != row[1]:
                raise ValueError(f"{path.name}:{line}: malformed list")
    db.execute("""CREATE OR REPLACE TEMP TABLE answers AS SELECT * FROM
        read_csv(?, header=true,delim=',',quote='"',all_varchar=true)""", [str(path)])


def require_zero(db, query, message):
    if db.sql(query).fetchall()[0][0]:
        raise ValueError(message)


def verify(data, output):
    with tempfile.TemporaryDirectory() as scratch, duckdb.connect(str(Path(scratch) / "audit.db")) as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        for table in ("catalog", "history", "requests", "requests_extra"):
            db.read_parquet(str(data / f"{table}.parquet")).create_view(table)
        db.execute("""CREATE TEMP TABLE contacts AS SELECT DISTINCT user_id,item_id
            FROM history WHERE event_type='first_text_message'""")
        for request_table, name in (("requests","answer"), ("requests_extra","answer_extra")):
            path = output / f"{name}.csv"
            if name == "answer" and path.stat().st_size > 5_000_000:
                raise ValueError("answer.csv exceeds the submission limit")
            load_answer(db, path)
            require_zero(db, "SELECT count(*)-count(DISTINCT request_id) FROM answers", "Duplicate requests")
            for left, right in ((request_table, "answers"), ("answers", request_table)):
                require_zero(db, f"SELECT count(*) FROM {left} ANTI JOIN {right} USING(request_id)",
                             "Request IDs do not match")
            db.execute(f"""CREATE OR REPLACE TEMP TABLE anchors AS SELECT q.request_id,q.user_id,
                q.anchor_item_id,c.microcat_id,c.region_id,len(string_split(a.item_ids,' ')) AS n
                FROM {request_table} q JOIN answers a USING(request_id) LEFT JOIN catalog c
                ON c.item_id=q.anchor_item_id""")
            require_zero(db, "SELECT count(*) FROM anchors WHERE microcat_id IS NULL OR region_id IS NULL",
                         "Missing anchor metadata")
            require_zero(db, """WITH items AS (SELECT request_id,unnest(string_split(item_ids,' '))::BIGINT item_id
                FROM answers)
                SELECT count(*) FROM items i JOIN anchors a USING(request_id)
                LEFT JOIN catalog c USING(item_id)
                LEFT JOIN contacts h ON h.user_id=a.user_id AND h.item_id=i.item_id
                WHERE c.item_id IS NULL OR c.microcat_id<>a.microcat_id OR c.region_id<>a.region_id
                OR i.item_id=a.anchor_item_id OR h.item_id IS NOT NULL""", "Ineligible item")
            # Materialize short requests before joining the full regional catalog.
            db.execute("CREATE OR REPLACE TEMP TABLE short_lists AS FROM anchors WHERE coalesce(n,0)<10")
            require_zero(db, """WITH eligible AS (SELECT a.request_id,c.item_id FROM short_lists a
                JOIN catalog c ON c.microcat_id=a.microcat_id AND c.region_id=a.region_id
                AND c.item_id<>a.anchor_item_id ANTI JOIN contacts h ON h.user_id=a.user_id AND h.item_id=c.item_id),
                totals AS (SELECT request_id,count(*) available FROM eligible GROUP BY request_id)
                SELECT count(*) FROM short_lists a LEFT JOIN totals t USING(request_id)
                WHERE coalesce(a.n,0)<>coalesce(t.available,0)""", "Short list omits an eligible item")
            if name == "answer":
                db.execute("CREATE TEMP TABLE standard AS FROM answers")
            else:
                require_zero(db, """SELECT count(*) FROM standard s LEFT JOIN answers a USING(request_id)
                    WHERE a.request_id IS NULL OR s.item_ids IS DISTINCT FROM a.item_ids""",
                             "Shared requests have different predictions")
            count = db.sql("SELECT count(*) FROM answers").fetchall()[0][0]
            short = db.sql("SELECT count(*) FROM short_lists").fetchall()[0][0]
            print(f"{path.name}: {count} requests, {short} exhaustive short lists, {path.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.data, args.output)
