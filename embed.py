
import psycopg2
from sentence_transformers import SentenceTransformer
import os
# 형태소 분석기 추가
from konlpy.tag import Okt


# Sentence Transformers 모델 로드

model = SentenceTransformer('snunlp/KR-SBERT-V40K-klueNLI-augSTS')
okt = Okt()

def get_embedding(text):
    return model.encode(text).tolist()

# [table meta]
table_meta = [
    "[sales] 컬럼 'sale_id' (INT) : 판매 고유 번호",
    "[sales] 컬럼 'sale_date' (DATE) : 판매 일자",
    "[sales] 컬럼 'product_id' (INT) : 판매된 상품의 ID",
    "[sales] 컬럼 'customer_id' (INT) : 구매한 고객의 ID",
    "[sales] 컬럼 'store_id' (INT) : 판매가 발생한 매장의 ID",
    "[sales] 컬럼 'quantity' (INT) : 판매된 수량",
    "[sales] 컬럼 'unit_price' (FLOAT) : 단위당 판매 가격",
    "[sales] 컬럼 'total_amount' (FLOAT) : 총 판매 금액 (quantity × unit_price)",
    "[product] 컬럼 'product_id' (INT) : 상품 고유 ID",
    "[product] 컬럼 'product_name' (VARCHAR) : 상품 이름",
    "[product] 컬럼 'category' (VARCHAR) : 상품 카테고리",
    "[product] 컬럼 'brand' (VARCHAR) : 브랜드명",
    "[customer] 컬럼 'customer_id' (INT) : 고객 고유 ID",
    "[customer] 컬럼 'customer_name' (VARCHAR) : 고객 이름",
    "[customer] 컬럼 'region' (VARCHAR) : 고객이 속한 지역",
    "[customer] 컬럼 'age' (INT) : 고객 나이",
    "[customer] 컬럼 'gender' (VARCHAR) : 성별 (예: '남성', '여성')",
    "[store] 컬럼 'store_id' (INT) : 매장 고유 ID",
    "[store] 컬럼 'store_name' (VARCHAR) : 매장 이름",
    "[store] 컬럼 'location' (VARCHAR) : 매장 위치",
    "[store] 컬럼 'manager_name' (VARCHAR) : 매장 관리자 이름"
]

# [table relation]
table_relation = [
    "테이블 [sales]의 컬럼 'product_id'은 [product]의 'product_id'와 FK 관계입니다.",
    "테이블 [sales]의 컬럼 'customer_id'은 [customer]의 'customer_id'와 FK 관계입니다.",
    "테이블 [sales]의 컬럼 'store_id'은 [store]의 'store_id'와 FK 관계입니다."
]

# [sample queries]
sample_queries = [
    "Q: 2023년 6월의 총 매출은 얼마인가요?\nA: SELECT SUM(total_amount) FROM sales WHERE sale_date BETWEEN '2023-06-01' AND '2023-06-30';",
    "Q: 브랜드별 판매 수량을 구해주세요.\nA: SELECT p.brand, SUM(s.quantity) FROM sales s JOIN product p ON s.product_id = p.product_id GROUP BY p.brand;",
    "Q: 지역별 고객 수를 알려주세요.\nA: SELECT region, COUNT(*) FROM customer GROUP BY region;"
]

# [term-dictionary]
term_dictionary = [
    "'매출'은/는 [sales].[total_amount] 컬럼을 의미하며, 설명: 판매로 발생한 총 금액",
    "'고객'은/는 [customer].[customer_id] 컬럼을 의미하며, 설명: 구매를 수행한 사람",
    "'상품'은/는 [product].[product_id] 컬럼을 의미하며, 설명: 판매된 물건",
    "'브랜드'은/는 [product].[brand] 컬럼을 의미하며, 설명: 상품의 제조사 또는 브랜드명",
    "'지역'은/는 [customer].[region] 컬럼을 의미하며, 설명: 고객이 속한 지역 정보"
]

# NeonDB 연결 정보
PG_CONN_STR = os.getenv("PG_CONN_STR", "")

# pgvector 확장 및 각 테이블 생성 (vector 크기 384)
create_sql = """
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS table_meta_embeddings;
CREATE TABLE IF NOT EXISTS table_meta_embeddings (
    id SERIAL PRIMARY KEY,
    meta_text TEXT,
    embedding vector(384)
);
DROP TABLE IF EXISTS table_relation_embeddings;
CREATE TABLE IF NOT EXISTS table_relation_embeddings (
    id SERIAL PRIMARY KEY,
    relation_text TEXT,
    embedding vector(384)
);
DROP TABLE IF EXISTS sample_query_embeddings;
CREATE TABLE IF NOT EXISTS sample_query_embeddings (
    id SERIAL PRIMARY KEY,
    query_text TEXT,
    embedding vector(384)
);
DROP TABLE IF EXISTS term_dictionary_embeddings;
CREATE TABLE IF NOT EXISTS term_dictionary_embeddings (
    id SERIAL PRIMARY KEY,
    term_text TEXT,
    embedding vector(384)
);
DROP TABLE IF EXISTS term_token_embeddings;
CREATE TABLE IF NOT EXISTS term_token_embeddings (
    id SERIAL PRIMARY KEY,
    term TEXT,
    source TEXT,
    embedding vector(384)
);
"""

with psycopg2.connect(PG_CONN_STR) as conn:
    with conn.cursor() as cur:
        cur.execute(create_sql)
        conn.commit()

        # table_meta_embeddings
        for meta in table_meta:
            emb = get_embedding(meta)
            cur.execute(
                "INSERT INTO table_meta_embeddings (meta_text, embedding) VALUES (%s, %s)",
                (meta, emb)
            )
        # table_relation_embeddings
        for rel in table_relation:
            emb = get_embedding(rel)
            cur.execute(
                "INSERT INTO table_relation_embeddings (relation_text, embedding) VALUES (%s, %s)",
                (rel, emb)
            )
        # sample_query_embeddings
        for q in sample_queries:
            emb = get_embedding(q)
            cur.execute(
                "INSERT INTO sample_query_embeddings (query_text, embedding) VALUES (%s, %s)",
                (q, emb)
            )
        # term_dictionary_embeddings
        for term in term_dictionary:
            emb = get_embedding(term)
            cur.execute(
                "INSERT INTO term_dictionary_embeddings (term_text, embedding) VALUES (%s, %s)",
                (term, emb)
            )

        # 형태소(명사) 단위 임베딩: term_token_embeddings
        # 1. term_dictionary
        for term in term_dictionary:
            # 한글만 추출
            hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in term])
            nouns = okt.nouns(hangul)
            for n in set(nouns):
                emb = get_embedding(n)
                cur.execute(
                    "INSERT INTO term_token_embeddings (term, source, embedding) VALUES (%s, %s, %s)",
                    (n, 'term_dictionary', emb)
                )
        # 2. table_meta
        for meta in table_meta:
            hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in meta])
            nouns = okt.nouns(hangul)
            for n in set(nouns):
                emb = get_embedding(n)
                cur.execute(
                    "INSERT INTO term_token_embeddings (term, source, embedding) VALUES (%s, %s, %s)",
                    (n, 'table_meta', emb)
                )
        # 3. sample_queries (질문 부분만)
        for q in sample_queries:
            # Q: ...A: ... 에서 Q: ~ 부분만 추출
            q_part = q.split('A:')[0].replace('Q:', '').strip()
            hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in q_part])
            nouns = okt.nouns(hangul)
            for n in set(nouns):
                emb = get_embedding(n)
                cur.execute(
                    "INSERT INTO term_token_embeddings (term, source, embedding) VALUES (%s, %s, %s)",
                    (n, 'sample_queries', emb)
                )
        conn.commit()

print("모든 메타정보/관계/샘플쿼리/용어사전 임베딩 및 저장 완료!")
