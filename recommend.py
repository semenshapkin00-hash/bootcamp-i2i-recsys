"""Generate deterministic item recommendations from a frozen event log."""
import argparse
import pandas as pd
from catboost import CatBoostClassifier
from pathlib import Path
import tempfile

import duckdb

DAY = 86_400_000_000


def record_candidates(db):
    """Measure retrieval before CatBoost without pruning the pool used for ranking."""
    db.execute("""INSERT INTO retrieval
        SELECT request_id, item_id, row_number() OVER (
            PARTITION BY request_id
            ORDER BY known DESC, (edge + seed_support + seed_count + location + pop) DESC, item_id
        ) AS pos
        FROM scores_batch
        QUALIFY pos <= 100""")


def report_metrics(db):
    # Start with every target, so missed items and requests with zero hits count.
    metrics = db.sql("""WITH per_request AS (
        SELECT l.request_id, count(*) AS n, count(c.pos) AS retrieved, count(r.pos) AS ranked_hits,
            sum(CASE WHEN r.pos <= 10 THEN 1/log2(1+r.pos) ELSE 0 END) AS dcg
        FROM labels l
        LEFT JOIN retrieval c USING (request_id, item_id)
        LEFT JOIN ranked r USING (request_id, item_id)
        GROUP BY l.request_id)
        SELECT count(*) AS queries_with_targets,
            avg(retrieved/n) AS candidate_recall100,
            avg(ranked_hits/n) AS ranked_recall100,
            avg(dcg/(SELECT sum(1/log2(1+i)) FROM range(1,least(n,10)+1) x(i))) AS ndcg10
        FROM per_request""")
    print(dict(zip(metrics.columns, metrics.fetchall()[0])))


def run(data, output, validate, days_back=1, training=False):
    if not training:
        models = []
        for weight, filename in ((0.2, "model_base.json"), (0.2, "model_deep.json"), (0.6, "model_positive.json")):
            fitted = CatBoostClassifier()
            fitted.load_model(str(Path(__file__).with_name(filename)), format="json")
            models.append((weight, fitted))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        db = duckdb.connect(str(Path(scratch) / "model.db"))
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET preserve_insertion_order=false")
        for table in ("history", "catalog", "requests", "requests_extra"):
            db.read_parquet(str(data / f"{table}.parquet")).create_view(table)
        cutoff = -DAY * days_back if validate else 0
        db.execute(f"""CREATE VIEW past AS SELECT *,
            ({cutoff} - event_time_offset_us) / {DAY}.0 AS age
            FROM history WHERE event_time_offset_us < {cutoff}""")
        if validate:
            # One recent view per buyer/category/region. Sample by buyer before examining labels.
            sample_tenths = 5 if training else 1
            db.execute(f"""CREATE TABLE raw AS SELECT
                concat('r_',user_id,'_',item_id) request_id, user_id, item_id anchor_item_id,
                event_time_offset_us anchor_view_offset_us FROM past
                WHERE age <= 0.25 AND event_type='view' AND hash(user_id)%10 < {sample_tenths}
                QUALIFY row_number() OVER (PARTITION BY user_id,microcat_id,region_id
                ORDER BY event_time_offset_us DESC,item_id)=1""")
        else:
            db.execute("CREATE VIEW raw AS SELECT * FROM requests_extra")
        db.execute("""CREATE TABLE queries AS SELECT raw.*, c.microcat_id,c.region_id,c.location_id
            FROM raw LEFT JOIN catalog c ON c.item_id=raw.anchor_item_id""")
        db.execute("""CREATE TABLE personal AS SELECT user_id,item_id,
            bool_or(event_type='first_text_message') contacted, min(age) age, max(event_time_offset_us) last_event,
            count(*) visits,count(*) FILTER (WHERE event_type='favorite') favorites
            FROM past SEMI JOIN queries USING(user_id) GROUP BY user_id,item_id""")
        if validate:
            db.execute(f"""CREATE TABLE labels AS SELECT DISTINCT q.request_id,h.item_id
                FROM queries q JOIN history h USING(user_id) JOIN catalog c ON c.item_id=h.item_id
                LEFT JOIN personal p ON p.user_id=q.user_id AND p.item_id=h.item_id
                WHERE h.event_time_offset_us>={cutoff} AND h.event_time_offset_us<{cutoff + DAY} AND h.event_type='first_text_message'
                AND c.microcat_id=q.microcat_id AND c.region_id=q.region_id
                AND h.item_id<>q.anchor_item_id AND NOT coalesce(p.contacted,false)""")
        if training:
            # Train on requests with an eligible contact during the label window.
            db.execute("DELETE FROM queries WHERE request_id NOT IN (SELECT request_id FROM labels)")
        # Score trending items, giving more weight to recent contacts than views.
        db.execute("""CREATE TABLE popularity AS WITH signals AS (
            SELECT item_id, sum((CASE event_type WHEN 'first_text_message' THEN 12
            WHEN 'favorite' THEN 3 ELSE 1 END) * (CASE WHEN age<=1 THEN 6
            WHEN age<=3 THEN 3 ELSE 1 END)) pop, count(*) events, count(*) FILTER (WHERE event_type='first_text_message') contacts, count(*) FILTER (WHERE age<=1) recent FROM past WHERE age<=7 GROUP BY item_id)
            SELECT c.*,coalesce(s.pop,0) pop, coalesce(events,0) events, coalesce(contacts,0) contacts, coalesce(recent,0) recent FROM catalog c LEFT JOIN signals s USING(item_id)""")
        db.execute("""CREATE TABLE regional AS SELECT * FROM popularity QUALIFY row_number()
            OVER (PARTITION BY microcat_id,region_id ORDER BY pop DESC,item_id)<=110""")
        db.execute("""CREATE TABLE local_items AS SELECT * FROM popularity QUALIFY row_number()
            OVER (PARTITION BY microcat_id,region_id,location_id ORDER BY pop DESC,item_id)<=60""")
        # Search from the anchor and five recently seen items in its market.
        db.execute("""CREATE TABLE seeds AS SELECT q.request_id,p.item_id,
                row_number() OVER (PARTITION BY q.request_id
                    ORDER BY p.last_event DESC,p.item_id) AS priority
            FROM queries q JOIN personal p USING(user_id)
            JOIN catalog c ON c.item_id=p.item_id AND c.region_id=q.region_id
                AND c.microcat_id=q.microcat_id
            WHERE p.item_id<>q.anchor_item_id AND p.age<=3 QUALIFY priority<=5""")
        db.execute("""CREATE TABLE sources AS
            SELECT anchor_item_id item_id FROM queries UNION SELECT item_id FROM seeds""")
        # Count nearby item pairs in both directions. Immediate neighbors weigh twice as much.
        db.execute("""CREATE TABLE neighbors AS WITH sequence AS (
            SELECT item_id, event_time_offset_us t, event_type,
                lead(item_id) OVER w next_item, lead(event_time_offset_us) OVER w next_t,
                lead(event_type) OVER w next_event, lead(item_id,2) OVER w second_item,
                lead(event_time_offset_us,2) OVER w second_t, lead(event_type,2) OVER w second_event
            FROM past WHERE age<=14 WINDOW w AS (PARTITION BY user_id,microcat_id,region_id
                ORDER BY event_time_offset_us,item_id,event_type)),
            pairs AS (
                SELECT item_id,next_item candidate,next_event target,2 weight FROM sequence
                WHERE next_t-t<=1800000000
                UNION ALL SELECT next_item,item_id,event_type,2 FROM sequence WHERE next_t-t<=1800000000
                UNION ALL SELECT item_id,second_item,second_event,1 FROM sequence WHERE second_t-t<=1800000000
                UNION ALL SELECT second_item,item_id,event_type,1 FROM sequence WHERE second_t-t<=1800000000),
            edges AS (SELECT item_id,candidate,sum(weight * CASE target
                WHEN 'first_text_message' THEN 5 WHEN 'favorite' THEN 2 ELSE 1 END) strength
                FROM pairs SEMI JOIN sources USING(item_id)
                WHERE item_id<>candidate GROUP BY item_id,candidate)
            SELECT * FROM edges
            QUALIFY row_number() OVER (PARTITION BY item_id ORDER BY strength DESC,candidate)<=100""")
        db.execute("CREATE TABLE ranked(request_id VARCHAR,item_id BIGINT,pos BIGINT)")
        if validate and not training:
            db.execute("CREATE TABLE retrieval AS FROM ranked LIMIT 0")
        batches = 32 if validate else 96
        for batch in range(batches):
            db.execute(f"""CREATE OR REPLACE TEMP TABLE q AS SELECT * FROM queries
                WHERE hash(request_id)%{batches}={batch}""")
            db.execute("""CREATE OR REPLACE TEMP TABLE related AS
                SELECT s.request_id,n.candidate item_id,
                    sum((6-s.priority)*n.strength) support, count(*) seed_count
                FROM seeds s SEMI JOIN q USING(request_id) JOIN neighbors n USING(item_id)
                GROUP BY s.request_id,n.candidate""")
            db.execute("""CREATE OR REPLACE TEMP TABLE scores_batch AS WITH candidates AS (
                SELECT q.request_id,p.item_id FROM q JOIN personal p USING(user_id)
                UNION ALL SELECT q.request_id,r.item_id FROM q JOIN regional r USING(microcat_id,region_id)
                UNION ALL SELECT q.request_id,l.item_id FROM q JOIN local_items l USING(microcat_id,region_id,location_id)
                UNION ALL SELECT request_id,item_id FROM related
                UNION ALL SELECT q.request_id,n.candidate FROM q JOIN neighbors n ON n.item_id=q.anchor_item_id),
                unique_items AS (SELECT DISTINCT * FROM candidates),
                scores AS (SELECT u.*,
                    ln(1+i.pop) AS pop,
                    ln(1+coalesce(rel.support,0)) AS seed_support,
                    ln(1+coalesce(rel.seed_count,0)) AS seed_count,
                    ln((1+i.contacts)/(12.0+i.events)) AS conversion,
                    ln((1+i.recent)/(7.0+i.events)) AS recent,
                    (i.location_id=q.location_id)::INT AS location,
                    ln(1+coalesce(n.strength,0)) AS edge,
                    (p.item_id IS NOT NULL)::INT AS known,
                    ln(1+coalesce(p.visits,0)) AS visits,
                    ln(1+coalesce(p.favorites,0)) AS favorite,
                    ln(1+24*coalesce(p.age,0)) AS age,
                    CASE WHEN p.item_id IS NULL THEN 0 ELSE ln(1+abs(p.last_event-q.anchor_view_offset_us)/3600000000.0) END AS near_anchor
                FROM unique_items u JOIN q USING(request_id) JOIN popularity i
                ON i.item_id=u.item_id AND i.microcat_id=q.microcat_id AND i.region_id=q.region_id
                LEFT JOIN related rel ON rel.request_id=u.request_id AND rel.item_id=u.item_id
                LEFT JOIN personal p ON p.user_id=q.user_id AND p.item_id=u.item_id
                LEFT JOIN neighbors n ON n.item_id=q.anchor_item_id AND n.candidate=u.item_id
                WHERE u.item_id<>q.anchor_item_id AND NOT coalesce(p.contacted,false))
                SELECT * FROM scores""")
            if training:
                db.execute("""CREATE TABLE IF NOT EXISTS examples AS
                    SELECT s.*, (l.item_id IS NOT NULL)::INT target FROM scores_batch s
                    LEFT JOIN labels l USING(request_id,item_id) LIMIT 0""")
                db.execute("""INSERT INTO examples SELECT s.*, (l.item_id IS NOT NULL)::INT
                    FROM scores_batch s LEFT JOIN labels l USING(request_id,item_id)""")
            else:
                if validate:
                    record_candidates(db)
                # Keep identifiers in DuckDB. Only numeric features cross into the ranker.
                features = db.table("scores_batch").order("rowid").select(*models[0][1].feature_names_).df()
                if features.empty:
                    continue
                predictions = sum(
                    weight * fitted.predict(features, prediction_type="RawFormulaVal", thread_count=3)
                    for weight, fitted in models
                )
                scores = pd.DataFrame({"batch_row": range(len(predictions)), "score": predictions})
                db.register("model_scores", scores)
                db.execute("""INSERT INTO ranked
                    SELECT s.request_id,s.item_id,row_number() OVER
                        (PARTITION BY s.request_id ORDER BY m.score DESC,s.item_id) pos
                    FROM scores_batch s JOIN model_scores m ON s.rowid=m.batch_row
                    QUALIFY pos<=?""", [100 if validate else 10])
                db.unregister("model_scores")
        if training:
            db.sql("FROM examples ORDER BY request_id,item_id").write_parquet(str(output/"examples.parquet"))
            db.close()
            return
        if validate:
            report_metrics(db)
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
    parser.add_argument("--days-back", type=int, default=1)
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    run(args.data, args.output, args.validate or args.training, args.days_back, args.training)
