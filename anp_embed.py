# 샘플 쿼리 SQL 실행 테스트 함수
import re
def extract_sql_from_sample(q):
    # "A: " 이후의 SQL만 추출
    m = re.search(r"A: (.+)$", q, re.DOTALL)
    if m:
        sql = m.group(1).strip()
        # 코드블록 제거
        sql = re.sub(r"^```sql|```$", "", sql).strip()
        return sql
    return None

def test_sample_queries(conn_str, queries):
    print("샘플 쿼리 SQL 실행 테스트 시작...")
    with psycopg2.connect(conn_str) as conn:
        with conn.cursor() as cur:
            for i, q in enumerate(queries):
                sql = extract_sql_from_sample(q)
                if not sql:
                    print(f"[{i+1}] SQL 추출 실패: {q[:40]}...")
                    continue
                try:
                    cur.execute(sql)
                    # SELECT 계열만 fetch
                    if cur.description:
                        cur.fetchall()
                    print(f"[{i+1}] OK: {sql[:60]}...")
                except Exception as e:
                    print(f"[{i+1}] FAIL: {sql[:60]}...\n  → {e}")
    print("샘플 쿼리 SQL 실행 테스트 완료.")

import psycopg2
from sentence_transformers import SentenceTransformer
import os
# 형태소 분석기 추가
from konlpy.tag import Okt

# Sentence Transformers 모델 로드 (한국어 특화)
model = SentenceTransformer('snunlp/KR-SBERT-V40K-klueNLI-augSTS')
okt = Okt()

def get_embedding(text):
    return model.encode(text).tolist()

# [table meta] for anp_data
anp_table_meta = [
    "[anp_data] 컬럼 'cls_ym' (VARCHAR) : 기준년월 (예: 201901, 201912)",
    "[anp_data] 컬럼 'channel' (VARCHAR) : 채널 (예: Banca, GA, TM)",
    "[anp_data] 컬럼 'channel_detail' (VARCHAR) : 채널 상세 (예: Banca, GA-Large, GA-Small, IB, OB, Build)",
    "[anp_data] 컬럼 'db_source' (VARCHAR) : DB 출처 (예: neonDB)",
    "[anp_data] 컬럼 'region' (VARCHAR) : 지역명 (TM은 지역명, GA는 Division-1/2 등 부서명)",
    "[anp_data] 컬럼 'hq_org_nm' (VARCHAR) : 본부 조직명 (예: division1, division2)",
    "[anp_data] 컬럼 'cntr_org_nm' (VARCHAR) : 센터 이름/명 (A~M)",
    "[anp_data] 컬럼 'hq_org_nm_eng' (VARCHAR) : 본부 조직명(영문)",
    "[anp_data] 컬럼 'cntr_org_nm_eng' (VARCHAR) : 센터명(영문)",
    "[anp_data] 컬럼 'prd1' (VARCHAR) : 상품군 (cancer, death, dementia, dental, hospital cash, major diseases, others, si medical, si others)",
    "[anp_data] 컬럼 'prd2' (VARCHAR) : 상품 중분류 (dental, 건강, 종신)",
    "[anp_data] 컬럼 'prdnm' (VARCHAR) : 상품명 (예: 무배당치아보험2종)",
    "[anp_data] 컬럼 'sex' (VARCHAR) : 성별 (male, female)",
    "[anp_data] 컬럼 'age' (VARCHAR) : 연령대 (30, 40, 50, 60, 70 등)",
    "[anp_data] 컬럼 'new_biz_cnt' (INTEGER) : 신계약 건수 (새롭게 계약한 판매 건수)",
    "[anp_data] 컬럼 'new_biz_anp' (NUMERIC) : 신계약 APE (신규 계약의 연납환산보험료, 신계약 매출)"
]

# [table relation] (예시: 실제 FK는 없으나 설명용)
anp_table_relation = [
    "'prd1'과 'prdnm'은 상품군과 상품명이 연관되어 있습니다.",
    "'channel'과 'channel_detail'은 채널별 상세 구분입니다.",
    "'region', 'hq_org_nm', 'cntr_org_nm'은 조직 및 지역 정보로 연관되어 있습니다."
]

# [sample queries]
anp_sample_queries = [
    # 대표 SQL 패턴 30개로 정리
    "Q: 2019년 6월 신규계약 건수는 얼마인가요?\nA: SELECT SUM(new_biz_cnt) FROM anp_data WHERE cls_ym = '201906';",
    "Q: 채널별 신계약 APE 합계를 구해주세요.\nA: SELECT channel, SUM(new_biz_anp) FROM anp_data GROUP BY channel;",
    "Q: 상품군별 신계약 건수와 APE를 알려주세요.\nA: SELECT prd1, SUM(new_biz_cnt), SUM(new_biz_anp) FROM anp_data GROUP BY prd1;",
    "Q: 2019년 월별 신계약 APE 추이를 보여주세요.\nA: SELECT cls_ym, SUM(new_biz_anp) FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY cls_ym ORDER BY cls_ym;",
    "Q: 신계약 APE가 가장 높은 상위 5개 상품명을 알려주세요.\nA: SELECT prdnm, SUM(new_biz_anp) as total_ape FROM anp_data GROUP BY prdnm ORDER BY total_ape DESC LIMIT 5;",
    "Q: 각 채널별로 신계약 건수가 가장 많은 상품군(prd1)은 무엇인가요?\nA: SELECT channel, prd1, SUM(new_biz_cnt) as cnt FROM anp_data GROUP BY channel, prd1 ORDER BY channel, cnt DESC;",
    "Q: 2019년 기준, 연령대별 신계약 APE 순위를 알려주세요.\nA: SELECT age, SUM(new_biz_anp) as total_ape, RANK() OVER (ORDER BY SUM(new_biz_anp) DESC) as rk FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY age ORDER BY rk;",
    "Q: 상품군별, 성별 신계약 건수와 APE를 알려주세요.\nA: SELECT prd1, sex, SUM(new_biz_cnt) as cnt, SUM(new_biz_anp) as ape FROM anp_data GROUP BY prd1, sex ORDER BY prd1, sex;",
    "Q: 2019년 6월 신규계약 APE가 10만 이상인 상품군은?\nA: SELECT prd1, SUM(new_biz_anp) FROM anp_data WHERE cls_ym = '201906' GROUP BY prd1 HAVING SUM(new_biz_anp) >= 100000;",
    "Q: 2019년 월별 신규계약 건수와 APE를 알려주세요.\nA: SELECT cls_ym, SUM(new_biz_cnt), SUM(new_biz_anp) FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY cls_ym ORDER BY cls_ym;",
    "Q: 상품군별로 신계약 APE가 가장 높은 센터는?\nA: SELECT prd1, cntr_org_nm, SUM(new_biz_anp) as total_ape FROM anp_data GROUP BY prd1, cntr_org_nm ORDER BY prd1, total_ape DESC;",
    "Q: 2019년 6월 채널별 신규계약 건수 TOP3는?\nA: SELECT channel, SUM(new_biz_cnt) as cnt FROM anp_data WHERE cls_ym = '201906' GROUP BY channel ORDER BY cnt DESC LIMIT 3;",
    "Q: 연령대별, 성별 신계약 APE를 알려주세요.\nA: SELECT age, sex, SUM(new_biz_anp) FROM anp_data GROUP BY age, sex ORDER BY age, sex;",
    "Q: 2019년 월별 신규계약 건수의 누적합을 구해주세요.\nA: SELECT cls_ym, SUM(sum_cnt) OVER (ORDER BY cls_ym) as cum_cnt FROM (SELECT cls_ym, SUM(new_biz_cnt) as sum_cnt FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY cls_ym) t ORDER BY cls_ym;",
    "Q: 상품군별 신계약 APE의 평균을 알려주세요.\nA: SELECT prd1, AVG(new_biz_anp) FROM anp_data GROUP BY prd1;",
    "Q: 2019년 6월 신규계약 건수와 APE의 상관계수를 구해주세요.\nA: SELECT CORR(new_biz_cnt::float, new_biz_anp) FROM anp_data WHERE cls_ym = '201906';",
    "Q: 상품군별, 채널별 신계약 APE를 알려주세요.\nA: SELECT prd1, channel, SUM(new_biz_anp) FROM anp_data GROUP BY prd1, channel ORDER BY prd1, channel;",
    "Q: 2019년 6월 신규계약 건수의 표준편차는?\nA: SELECT STDDEV(new_biz_cnt) FROM anp_data WHERE cls_ym = '201906';",
    "Q: 2019년 월별 신규계약 건수의 이동평균(3개월)을 구해주세요.\nA: SELECT cls_ym, AVG(sum_cnt) OVER (ORDER BY cls_ym ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) as ma3 FROM (SELECT cls_ym, SUM(new_biz_cnt) as sum_cnt FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY cls_ym) t ORDER BY cls_ym;",
    "Q: 2019년 6월 신규계약 APE가 가장 높은 센터는?\nA: SELECT cntr_org_nm, SUM(new_biz_anp) as total_ape FROM anp_data WHERE cls_ym = '201906' GROUP BY cntr_org_nm ORDER BY total_ape DESC LIMIT 1;",
    "Q: 상품군별 신규계약 건수의 중앙값을 구해주세요.\nA: SELECT prd1, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY new_biz_cnt) as median_cnt FROM anp_data GROUP BY prd1;",
    "Q: 2019년 6월 신규계약 APE가 10만 이상인 센터는?\nA: SELECT cntr_org_nm, SUM(new_biz_anp) FROM anp_data WHERE cls_ym = '201906' GROUP BY cntr_org_nm HAVING SUM(new_biz_anp) >= 100000;",
    "Q: 상품군별, 연령대별 신계약 건수와 APE를 알려주세요.\nA: SELECT prd1, age, SUM(new_biz_cnt), SUM(new_biz_anp) FROM anp_data GROUP BY prd1, age ORDER BY prd1, age;",
    "Q: 2019년 6월 신규계약 건수의 분위수(0.25, 0.5, 0.75)를 구해주세요.\nA: SELECT PERCENTILE_CONT(ARRAY[0.25,0.5,0.75]) WITHIN GROUP (ORDER BY new_biz_cnt) FROM anp_data WHERE cls_ym = '201906';",
    "Q: 2019년 6월 신규계약 APE가 가장 낮은 상품군은?\nA: SELECT prd1, SUM(new_biz_anp) as total_ape FROM anp_data WHERE cls_ym = '201906' GROUP BY prd1 ORDER BY total_ape ASC LIMIT 1;",
    "Q: 2019년 월별 신규계약 건수의 최대/최소값을 구해주세요.\nA: SELECT MAX(sum_cnt), MIN(sum_cnt) FROM (SELECT cls_ym, SUM(new_biz_cnt) as sum_cnt FROM anp_data WHERE cls_ym LIKE '2019%' GROUP BY cls_ym) t;",
    "Q: 상품군별, 채널별 신규계약 건수의 표준편차를 구해주세요.\nA: SELECT prd1, channel, STDDEV(new_biz_cnt) FROM anp_data GROUP BY prd1, channel;",
    "Q: 2019년 6월 신규계약 APE의 분산을 구해주세요.\nA: SELECT VARIANCE(new_biz_anp) FROM anp_data WHERE cls_ym = '201906';",
    "Q: 2019년 6월 신규계약 건수의 누적합을 구해주세요.\nA: SELECT SUM(new_biz_cnt) OVER (ORDER BY cntr_org_nm) as cum_cnt FROM anp_data WHERE cls_ym = '201906';",
    "Q: 상품군별, 센터별 신규계약 건수와 APE의 합계를 알려주세요.\nA: SELECT prd1, cntr_org_nm, SUM(new_biz_cnt), SUM(new_biz_anp) FROM anp_data GROUP BY prd1, cntr_org_nm ORDER BY prd1, cntr_org_nm;",
    "Q: 2019년 6월 신규계약 건수의 랭킹을 구해주세요.\nA: SELECT cntr_org_nm, new_biz_cnt, RANK() OVER (ORDER BY new_biz_cnt DESC) as rk FROM anp_data WHERE cls_ym = '201906';"
]

# [term-dictionary] (prd1 주요 용어 설명 포함)
anp_term_dictionary = [
    "'cancer'는 '암'을 의미하며, 암보험 상품군입니다.",
    "'death'는 '종신'을 의미하며, 종신보험 상품군입니다.",
    "'dental'은 '치아'를 의미하며, 치아보험 상품군입니다.",
    "'dementia'는 '치매'를 의미하며, 치매보험 상품군입니다.",
    "'hospital cash'는 '간병/입원'을 의미하며, 입원/간병보험 상품군입니다.",
    "'major diseases'는 '중대질환'을 의미하며, 중대질환보험 상품군입니다.",
    "'si medical'은 '메디컬 관련 유병자'를 의미하며, 실손의료보험 상품군입니다.",
    "'si others'는 '다른 유병자그룹'을 의미하며, 기타 실손보험 상품군입니다.",
    "'new_biz_cnt'는 신계약 건수, 즉 새롭게 계약한 판매 건수를 의미합니다.",
    "'new_biz_anp'는 신계약 APE, 즉 신규 계약의 연납환산보험료(신계약 매출)를 의미합니다."
]

# NeonDB 연결 정보
PG_CONN_STR = os.getenv("PG_CONN_STR", "")

# pgvector 확장 및 각 테이블 생성 (vector 크기 384, 테이블명 _ln)
create_sql = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS table_meta_embeddings_ln;
CREATE TABLE IF NOT EXISTS table_meta_embeddings_ln (
    id SERIAL PRIMARY KEY,
    meta_text TEXT,
    embedding vector(768)
);
CREATE INDEX IF NOT EXISTS idx_table_meta_embeddings_ln_embedding ON table_meta_embeddings_ln USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);

DROP TABLE IF EXISTS table_relation_embeddings_ln;
CREATE TABLE IF NOT EXISTS table_relation_embeddings_ln (
    id SERIAL PRIMARY KEY,
    relation_text TEXT,
    embedding vector(768)
);
CREATE INDEX IF NOT EXISTS idx_table_relation_embeddings_ln_embedding ON table_relation_embeddings_ln USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);

DROP TABLE IF EXISTS sample_query_embeddings_ln;
CREATE TABLE IF NOT EXISTS sample_query_embeddings_ln (
    id SERIAL PRIMARY KEY,
    query_text TEXT,
    embedding vector(768)
);
CREATE INDEX IF NOT EXISTS idx_sample_query_embeddings_ln_embedding ON sample_query_embeddings_ln USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);

DROP TABLE IF EXISTS term_dictionary_embeddings_ln;
CREATE TABLE IF NOT EXISTS term_dictionary_embeddings_ln (
    id SERIAL PRIMARY KEY,
    term_text TEXT,
    embedding vector(768)
);
CREATE INDEX IF NOT EXISTS idx_term_dictionary_embeddings_ln_embedding ON term_dictionary_embeddings_ln USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);

DROP TABLE IF EXISTS term_token_embeddings_ln;
CREATE TABLE IF NOT EXISTS term_token_embeddings_ln (
    id SERIAL PRIMARY KEY,
    term TEXT,
    source TEXT,
    embedding vector(768)
);
CREATE INDEX IF NOT EXISTS idx_term_token_embeddings_ln_embedding ON term_token_embeddings_ln USING ivfflat (embedding vector_l2_ops) WITH (lists = 100);
"""


def main():
    # 1. 샘플 쿼리 SQL 테스트
    test_sample_queries(PG_CONN_STR, anp_sample_queries)
    # 2. 임베딩 및 저장
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute(create_sql)
            conn.commit()
            # table_meta_embeddings_ln
            for meta in anp_table_meta:
                emb = get_embedding(meta)
                cur.execute(
                    "INSERT INTO table_meta_embeddings_ln (meta_text, embedding) VALUES (%s, %s)",
                    (meta, emb)
                )
                # 한글 명사 추출 및 term_token_embeddings_ln 저장
                hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in meta])
                nouns = okt.nouns(hangul)
                for n in set(nouns):
                    n_emb = get_embedding(n)
                    try:
                        cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'table_meta', n_emb))
                    except Exception:
                        pass
            # table_relation_embeddings_ln
            for rel in anp_table_relation:
                emb = get_embedding(rel)
                cur.execute(
                    "INSERT INTO table_relation_embeddings_ln (relation_text, embedding) VALUES (%s, %s)",
                    (rel, emb)
                )
                hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in rel])
                nouns = okt.nouns(hangul)
                for n in set(nouns):
                    n_emb = get_embedding(n)
                    try:
                        cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'relation', n_emb))
                    except Exception:
                        pass
            # sample_query_embeddings_ln
            for q in anp_sample_queries:
                emb = get_embedding(q)
                cur.execute(
                    "INSERT INTO sample_query_embeddings_ln (query_text, embedding) VALUES (%s, %s)",
                    (q, emb)
                )
                # Q: ...A: ... 에서 Q: ~ 부분만 추출
                q_part = q.split('A:')[0].replace('Q:', '').strip()
                hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in q_part])
                nouns = okt.nouns(hangul)
                for n in set(nouns):
                    n_emb = get_embedding(n)
                    try:
                        cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'sample_query', n_emb))
                    except Exception:
                        pass
            # term_dictionary_embeddings_ln
            for term in anp_term_dictionary:
                emb = get_embedding(term)
                cur.execute(
                    "INSERT INTO term_dictionary_embeddings_ln (term_text, embedding) VALUES (%s, %s)",
                    (term, emb)
                )
                hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in term])
                nouns = okt.nouns(hangul)
                for n in set(nouns):
                    n_emb = get_embedding(n)
                    try:
                        cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'term_dictionary', n_emb))
                    except Exception:
                        pass
            conn.commit()
            # 각 테이블 analyze로 인덱스 통계 최적화
            for tbl in [
                "table_meta_embeddings_ln",
                "table_relation_embeddings_ln",
                "sample_query_embeddings_ln",
                "term_dictionary_embeddings_ln",
                "term_token_embeddings_ln"
            ]:
                try:
                    cur.execute(f"ANALYZE {tbl};")
                except Exception as e:
                    print(f"ANALYZE {tbl} 실패: {e}")
            print("ANALYZE 완료!")
    print("anp_data 메타/관계/샘플쿼리/용어사전 임베딩 및 저장 완료!")

if __name__ == "__main__":
    main()
