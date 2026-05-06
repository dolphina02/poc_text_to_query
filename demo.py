import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer
import numpy as np
from openai import OpenAI
import pandas as pd
import plotly.express as px
import re
import os
import ast


# 환경 변수
PG_CONN_STR = os.getenv("PG_CONN_STR", "")

# 모델 옵션 및 API Key
model_options = {
    "Mixtral-8x7B": {
        "id": "mistralai/mixtral-8x7b-instruct",
        "key_label": "Mixtral-8x7B API Key"
    },
    "DeepSeek Qwen3 8B": {
        "id": "deepseek/deepseek-r1-0528-qwen3-8b:free",
        "key_label": "DeepSeek Qwen3 8B API Key"
    },
    "Llama 3.1 8B Instruct": {
        "id": "meta-llama/llama-3.1-8b-instruct",
        "key_label": "Llama 3.1 API Key"
    },
    "Gemma3 12B": {
        "id": "google/gemma-3-12b-it",
        "key_label": "Gemma3 API Key"
    }
}
api_key = os.getenv("OPENAI_API_KEY", "")

# 임베딩 모델 로드
model = SentenceTransformer('all-MiniLM-L6-v2')

# 벡터 유사도 계산 함수
def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# DB에서 가장 유사한 메타정보 검색
def retrieve_meta_info(query, top_k=2):
    query_emb = model.encode(query).tolist()
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, meta_text, embedding FROM meta_embeddings")
            results = cur.fetchall()
            scored = []
            for _id, meta_text, emb in results:
                # emb가 문자열이면 리스트로 변환
                if isinstance(emb, str):
                    emb = ast.literal_eval(emb)
                score = cosine_similarity(query_emb, emb)
                scored.append((score, meta_text))
            scored.sort(reverse=True)
            return [meta for _, meta in scored[:top_k]]


# LLM 질의 함수

def request_llm(prompt, api_key, model_id):
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content.strip()

# SQL 추출 함수
def extract_sql(answer):
    sql_match = re.search(r"```sql\s*(.*?)```", answer, re.DOTALL)
    if sql_match:
        return sql_match.group(1).strip()
    # fallback: 첫 ; 까지
    return answer.split(';')[0].strip()

# DB 실행 및 결과 반환
def run_sql(sql_query, conn_str):
    with psycopg2.connect(conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_query)
            if cur.description:
                rows = cur.fetchall()
                columns = [desc[0] for desc in cur.description]
                df = pd.DataFrame(rows, columns=columns)
                return df
            else:
                return None

# 결과 요약 함수
def summarize_result(df, client, model_id):
    summary_prompt = f"아래의 RDB 결과를 요약하거나 해석해줘.\n\n{df.head().to_markdown()}"
    summary_completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": summary_prompt}]
    )
    return summary_completion.choices[0].message.content.strip()


# 추가: top-k 정보 검색 함수
def retrieve_topk(table_name, column_text, query, top_k=2):
    query_emb = model.encode(query).tolist()
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT id, {column_text}, embedding FROM {table_name}")
            results = cur.fetchall()
            scored = []
            for _id, text, emb in results:
                if isinstance(emb, str):
                    emb = ast.literal_eval(emb)
                score = cosine_similarity(query_emb, emb)
                scored.append((score, text))
            scored.sort(reverse=True)
            return [text for _, text in scored[:top_k]]


# 테이블 메타는 전체 불러오기

def get_all_table_meta():
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT meta_text FROM table_meta_embeddings")
            results = cur.fetchall()
            return [row[0] for row in results]


# Streamlit UI
st.set_page_config(layout="wide", page_title="RAG Demo", page_icon="📝")
st.title("RAG 기반 Text To SQL Demo")

with st.sidebar:
    st.header("모델 및 QueryDB 설정")
    model_names = list(model_options.keys())
    selected_model = st.selectbox("모델 선택", model_names)
    conn_str = st.text_input("NeonDB Connection String", value=PG_CONN_STR)

user_query = st.text_area("질문을 입력하세요:", height=100)

# 실행 버튼을 항상 표시
run_btn = st.button("LLM에 질의 및 SQL 실행", use_container_width=True)

if run_btn and user_query:
    st.write("질문 임베딩 및 각 벡터 테이블에서 관련 정보 검색 중...")
    meta_contexts = get_all_table_meta()
    relation_contexts = retrieve_topk('table_relation_embeddings', 'relation_text', user_query, top_k=1)
    sample_contexts = retrieve_topk('sample_query_embeddings', 'query_text', user_query, top_k=1)
    term_contexts = retrieve_topk('term_dictionary_embeddings', 'term_text', user_query, top_k=1)
    # term_token_embeddings(형태소 기반) 검색
    term_token_contexts = retrieve_topk('term_token_embeddings', 'term', user_query, top_k=5)
    st.info(f"{len(relation_contexts)}개의 테이블 관계 확인:")
    for rel in relation_contexts:
        st.info(rel)
    st.info(f"{len(sample_contexts)}개의 샘플 쿼리 정보 확인:")
    for sample in sample_contexts:
        st.info(sample)
    st.info(f"{len(term_contexts)}개의 용어사전 정보 확인:")
    for term in term_contexts:
        st.info(term)
    st.info(f"{len(term_token_contexts)}개의 형태소(명사) 유사 용어 확인:")
    for t in term_token_contexts:
        st.info(t)
    # 프롬프트 결합
    full_prompt = (
        f"질문: {user_query}\n\n"
        f"[테이블/컬럼 메타정보]\n" + "\n".join(meta_contexts) + "\n\n"
        f"[테이블 관계]\n" + "\n".join(relation_contexts) + "\n\n"
        f"[샘플 쿼리]\n" + "\n".join(sample_contexts) + "\n\n"
        f"[용어사전]\n" + "\n".join(term_contexts) + "\n\n"
        f"[핵심 용어(형태소) 유사 정보]\n" + ", ".join(term_token_contexts) + "\n\n"
        "SQL 문은 반드시 PostgreSQL 표현식에 맞게 생성해줘. 그리고 alias를 사용하면 큰 따옴표로 묶어줘야 에러가 나지 않아"
    )
    st.write("LLM에 전달되는 프롬프트:")
    st.code(full_prompt)
    if not api_key:
        st.warning(f"API Key를 입력하세요.")
    else:
        with st.spinner("LLM 응답 및 SQL 실행 중..."):
            answer = request_llm(full_prompt, api_key=api_key, model_id=model_options[selected_model]["id"])
            st.write("LLM 응답 결과:")
            st.markdown(answer)
            sql_query = extract_sql(answer)
            with st.expander("추출된 SQL 쿼리 (클릭하여 펼치기)", expanded=False):
                st.code(sql_query, language="sql")
            try:
                df = run_sql(sql_query, conn_str)
                if df is not None:
                    st.subheader("DB 결과 및 시각화")
                    st.dataframe(df)
                    # 수치형 컬럼 변환
                    for col in df.columns:
                        if df[col].dtype == 'object':
                            try:
                                df[col] = pd.to_numeric(df[col], errors='ignore')
                            except Exception:
                                pass
                    # 요약
                    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
                    summary_answer = summarize_result(df, client, model_options[selected_model]["id"])
                    st.write("LLM 요약/해석:")
                    st.markdown(summary_answer)
                    # 차트
                    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                    if len(numeric_cols) >= 1:
                        chart_col = numeric_cols[0]
                        fig = px.bar(df, x=df.columns[0], y=chart_col, title=f"{df.columns[0]}별 {chart_col} 값 그래프")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("시각화 가능한 수치형 컬럼이 없습니다.")
                else:
                    st.success("SQL 실행 완료 (결과 없음)")
            except Exception as db_e:
                st.error(f"DB 실행 오류: {db_e}")
