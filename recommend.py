"""Generate deterministic item recommendations from a frozen event log."""
import argparse
from pathlib import Path
import tempfile

import duckdb

DAY = 86_400_000_000


def run(data, output, validate):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        db = duckdb.connect(str(Path(scratch) / "model.db"))
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET preserve_insertion_order=false")
        for table in ("history", "catalog", "requests", "requests_extra"):
            db.read_parquet(str(data / f"{table}.parquet")).create_view(table)
        cutoff = -DAY if validate else 0
        db.execute(f"""CREATE VIEW past AS SELECT *,
            ({cutoff} - event_time_offset_us) / {DAY}.0 AS age
            FROM history WHERE event_time_offset_us < {cutoff}""")
        if validate:
            # One recent view per buyer/category/region. Sample by buyer before examining labels.
            db.execute("""CREATE TABLE raw AS SELECT
                concat('r_',user_id,'_',item_id) request_id, user_id, item_id anchor_item_id,
                event_time_offset_us anchor_view_offset_us FROM past
                WHERE age <= 0.25 AND event_type='view' AND hash(user_id)%10=0
                QUALIFY row_number() OVER (PARTITION BY user_id,microcat_id,region_id
                ORDER BY event_time_offset_us DESC,item_id)=1""")
        else:
            db.execute("CREATE VIEW raw AS SELECT * FROM requests_extra")
        db.execute("""CREATE TABLE queries AS SELECT raw.*, c.microcat_id,c.region_id,c.location_id
            FROM raw LEFT JOIN catalog c ON c.item_id=raw.anchor_item_id""")
        # Score trending items, giving more weight to recent contacts than views.
        db.execute("""CREATE TABLE popularity AS WITH signals AS (
            SELECT item_id, sum((CASE event_type WHEN 'first_text_message' THEN 12
            WHEN 'favorite' THEN 3 ELSE 1 END) * (CASE WHEN age<=1 THEN 6
            WHEN age<=3 THEN 3 ELSE 1 END)) pop FROM past WHERE age<=7 GROUP BY item_id)
            SELECT c.*,coalesce(s.pop,0) pop FROM catalog c LEFT JOIN signals s USING(item_id)""")
        db.execute("""CREATE TABLE regional AS SELECT * FROM popularity QUALIFY row_number()
            OVER (PARTITION BY microcat_id,region_id ORDER BY pop DESC,item_id)<=110""")
        db.execute("""CREATE TABLE local_items AS SELECT * FROM popularity QUALIFY row_number()
            OVER (PARTITION BY microcat_id,region_id,location_id ORDER BY pop DESC,item_id)<=60""")
        db.execute("""CREATE TABLE personal AS SELECT user_id,item_id,
            bool_or(event_type='first_text_message') contacted, min(age) age,
            count(*) visits,count(*) FILTER (WHERE event_type='favorite') favorites
            FROM past SEMI JOIN queries USING(user_id) GROUP BY user_id,item_id""")
        # Consecutive distinct-item transitions provide directional i2i candidates.
        db.execute("""CREATE TABLE neighbors AS WITH sequence AS (
            SELECT item_id,lead(item_id) OVER w candidate, event_time_offset_us t,
                lead(event_time_offset_us) OVER w next_t,lead(event_type) OVER w next_event
            FROM past WHERE age<=7 WINDOW w AS (PARTITION BY user_id,microcat_id,region_id
                ORDER BY event_time_offset_us,item_id,event_type)),
            edges AS (SELECT item_id,candidate,sum(CASE next_event
                WHEN 'first_text_message' THEN 5 WHEN 'favorite' THEN 2 ELSE 1 END) strength
                FROM sequence WHERE item_id<>candidate AND next_t-t<=1800000000
                GROUP BY item_id,candidate)
            SELECT * FROM edges SEMI JOIN queries q ON q.anchor_item_id=edges.item_id
            QUALIFY row_number() OVER (PARTITION BY item_id ORDER BY strength DESC,candidate)<=100""")
        db.execute("CREATE TABLE ranked(request_id VARCHAR,item_id BIGINT,pos BIGINT)")
        for batch in range(32):
            db.execute(f"""CREATE OR REPLACE TEMP TABLE q AS SELECT * FROM queries
                WHERE hash(request_id)%32={batch}""")
            db.execute("""INSERT INTO ranked WITH candidates AS (
                SELECT q.request_id,p.item_id FROM q JOIN personal p USING(user_id)
                UNION ALL SELECT q.request_id,r.item_id FROM q JOIN regional r USING(microcat_id,region_id)
                UNION ALL SELECT q.request_id,l.item_id FROM q JOIN local_items l USING(microcat_id,region_id,location_id)
                UNION ALL SELECT q.request_id,n.candidate FROM q JOIN neighbors n ON n.item_id=q.anchor_item_id),
                unique_items AS (SELECT DISTINCT * FROM candidates),
                scores AS (SELECT u.*, 0.6*ln(1+i.pop) + 1.8*(i.location_id=q.location_id)::INT
                + coalesce(2.4*ln(1+n.strength),0)
                + coalesce(6.5 + ln(1+p.visits) + 1.6*ln(1+p.favorites) - 2*ln(1+p.age),0) score
                FROM unique_items u JOIN q USING(request_id) JOIN popularity i
                ON i.item_id=u.item_id AND i.microcat_id=q.microcat_id AND i.region_id=q.region_id
                LEFT JOIN personal p ON p.user_id=q.user_id AND p.item_id=u.item_id
                LEFT JOIN neighbors n ON n.item_id=q.anchor_item_id AND n.candidate=u.item_id
                WHERE u.item_id<>q.anchor_item_id AND NOT coalesce(p.contacted,false))
                SELECT request_id,item_id,row_number() OVER (PARTITION BY request_id
                ORDER BY score DESC,item_id) pos FROM scores QUALIFY pos<=?""",
                       [100 if validate else 10])
        if validate:
            db.execute(f"""CREATE TABLE labels AS SELECT DISTINCT q.request_id,h.item_id
                FROM queries q JOIN history h USING(user_id) JOIN catalog c ON c.item_id=h.item_id
                LEFT JOIN personal p ON p.user_id=q.user_id AND p.item_id=h.item_id
                WHERE h.event_time_offset_us>={cutoff} AND h.event_type='first_text_message'
                AND c.microcat_id=q.microcat_id AND c.region_id=q.region_id
                AND h.item_id<>q.anchor_item_id AND NOT coalesce(p.contacted,false)""")
            print(db.sql("""WITH metrics AS (SELECT l.request_id,count(*) n,count(r.pos) hits,
                sum(CASE WHEN r.pos<=10 THEN 1/log2(1+r.pos) ELSE 0 END) dcg
                FROM labels l LEFT JOIN ranked r USING(request_id,item_id) GROUP BY l.request_id)
                SELECT count(*) queries_with_targets,avg(hits/n) recall100,
                avg(dcg/(SELECT sum(1/log2(1+i)) FROM range(1,least(n,10)+1) x(i))) ndcg10
                FROM metrics""").fetchall())
        else:
            for table, filename in [('requests','answer.csv'),('requests_extra','answer_extra.csv')]:
                rows = db.sql(f"""SELECT q.request_id,coalesce(string_agg(r.item_id::VARCHAR,' '
                    ORDER BY r.pos),'') item_ids FROM {table} q LEFT JOIN ranked r USING(request_id)
                    GROUP BY q.request_id ORDER BY q.request_id""")
                rows.write_csv(str(output / filename),header=True)
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.validate)
