
# (fastText 기반 유사단어 검색 기능은 준비 중이거나 비활성화됨)
import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer
import numpy as np
from openai import OpenAI
import pandas as pd
import plotly.express as px
import re
from dotenv import load_dotenv
import os
import time
import ast
# 형태소 분석기 추가
from konlpy.tag import Okt
okt = Okt()

load_dotenv()
# 환경 변수 및 기본값
PG_CONN_STR = os.getenv("PG_CONN_STR")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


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
api_key = OPENAI_API_KEY

# 임베딩 모델 로드 (한국어 특화, device 인자 없이 기본값 사용)
model = SentenceTransformer('snunlp/KR-SBERT-V40K-klueNLI-augSTS')


# DB에서 가장 유사한 메타정보 검색 (pgvector 연산 활용)
def retrieve_topk_ln(table_name, column_text, query, top_k=2):
    # term_dictionary_embeddings_ln 테이블은 형태소(명사) 임베딩 평균으로 비교
    if table_name == 'term_dictionary_embeddings_ln':
        hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in query])
        nouns = okt.nouns(hangul)
        if not nouns:
            return []
        noun_embs = [model.encode(n).tolist() for n in nouns]
        query_emb = np.mean(noun_embs, axis=0)
    else:
        query_emb = model.encode(query).tolist()
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {column_text}, 1 - (embedding <=> %s::vector) AS score
                FROM {table_name}
                ORDER BY embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (query_emb, query_emb, top_k)
            )
            results = cur.fetchall()
            return [row[0] for row in results]


# 테이블 메타는 전체 불러오기 (anp용)
def get_all_table_meta_ln():
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT meta_text FROM table_meta_embeddings_ln")
            results = cur.fetchall()
            return [row[0] for row in results]

# Streamlit UI
st.set_page_config(layout="wide", page_title="ANP RAG Demo", page_icon="📝")
st.title("🧑‍💻ANP RAG 기반 Text To SQL Demo")

with st.sidebar:
    st.header("모델 및 QueryDB 설정")
    model_names = list(model_options.keys())
    selected_model = st.selectbox("모델 선택", model_names)
    conn_str = st.text_input("NeonDB Connection String", value=PG_CONN_STR)

user_query = st.text_area("질문을 입력하세요:", height=100)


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


# 결과 요약 함수 (selected_model에서 모델 정보 직접 사용)
def summarize_result(df, client, selected_model):
    model_id = model_options[selected_model]["id"]
    summary_prompt = f"아래의 RDB 결과를 요약하거나 해석해줘.\n\n{df.head().to_markdown()}"
    summary_completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": summary_prompt}]
    )
    return summary_completion.choices[0].message.content.strip()

# 시각화 함수 분리
def plot_bar_chart(df):
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    if len(numeric_cols) >= 1:
        chart_col = numeric_cols[0]
        fig = px.bar(df, x=df.columns[0], y=chart_col, title=f"{df.columns[0]}별 {chart_col} 값 그래프")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("시각화 가능한 수치형 컬럼이 없습니다.")

def format_time(seconds):
    if seconds < 1:
        return "<1s"
    elif seconds < 60:
        return f"{int(seconds)}s"
    else:
        m = int(seconds) // 60
        s = int(seconds) % 60
        return f"{m}m{s:02d}s"

# 실행 버튼을 항상 표시
run_btn = st.button("LLM에 질의 및 SQL 실행", use_container_width=True)

if run_btn and user_query:
    # 1단계: 임베딩 및 벡터 테이블 검색
    info1 = st.empty()
    t1 = time.time()
    info1.info("Step1 : 임베딩 및 벡터 테이블 검색 중...")
    meta_contexts = get_all_table_meta_ln()
    relation_contexts = retrieve_topk_ln('table_relation_embeddings_ln', 'relation_text', user_query, top_k=1)
    sample_contexts = retrieve_topk_ln('sample_query_embeddings_ln', 'query_text', user_query, top_k=1)
    term_contexts = retrieve_topk_ln('term_dictionary_embeddings_ln', 'term_text', user_query, top_k=1)
    term_token_mappings = retrieve_topk_ln('term_token_embeddings_ln', 'term', user_query, top_k=5)
    # fasttext_mappings = retrieve_fasttext_similar_words(user_query, top_k=3)
    t1_elapsed = time.time() - t1
    info1.empty()
    st.success(f"Step1 : 임베딩 및 벡터 테이블 검색 완료!  [{format_time(t1_elapsed)}]")
    with st.expander(f"{len(relation_contexts)}개의 테이블 관계 검색 결과 (클릭하여 펼치기)", expanded=False):
        for rel in relation_contexts:
            st.info(rel)
    with st.expander(f"{len(sample_contexts)}개의 샘플 쿼리 검색 결과 (클릭하여 펼치기)", expanded=False):
        for sample in sample_contexts:
            st.info(sample)
    with st.expander(f"{len(term_contexts)}개의 용어사전 검색 결과 (클릭하여 펼치기)", expanded=False):
        for term in term_contexts:
            st.info(term)
    with st.expander(f"{len(term_token_mappings)}개의 입력 명사별 유사 단어사전 매핑 (클릭하여 펼치기)", expanded=False):
        for t in term_token_mappings:
            st.info(t)
    # with st.expander(f"fastText 기반 유사 단어 추천 (300d, 상위 1개씩)", expanded=False):
    #     for t in fasttext_mappings:
    #         st.info(t)
    # 2단계: 프롬프트 생성
    info2 = st.empty()
    t2 = time.time()
    info2.info("Step2 : LLM 프롬프트 생성 중...")
    full_prompt = (
        f"질문: {user_query}\n\n"
        f"[LLM 기본 context]\n{os.getenv('LLM_DEFAULT_CONTEXT', '')}\n\n"  
        f"[테이블/컬럼 메타정보]\n" + "\n".join(meta_contexts) + "\n\n"
        f"[테이블 관계]\n" + "\n".join(relation_contexts) + "\n\n"
        f"[샘플 쿼리]\n" + "\n".join(sample_contexts) + "\n\n"
        f"[용어사전]\n" + "\n".join(term_contexts) + "\n\n"
        f"[입력 명사별 유사 단어사전 매핑]\n" + "\n".join(term_token_mappings) + "\n\n"
        # f"[fastText 기반 유사 단어 추천]\n" + "\n".join(fasttext_mappings) + "\n\n"
    )
    t2_elapsed = time.time() - t2
    info2.empty()
    st.success(f"Step2 : 프롬프트 생성 완료!  [{format_time(t2_elapsed)}]")
    with st.expander("LLM에 전달되는 프롬프트 (클릭하여 펼치기)", expanded=False):
        st.code(full_prompt)
    if not api_key:
        st.warning(f"API Key를 입력하세요.")
    else:
        # 3단계: LLM 질의
        info3 = st.empty()
        t3 = time.time()
        info3.info("Step3 : LLM 질의 중...")
        with st.spinner("LLM 응답 및 SQL 실행 중..."):
            answer = request_llm(full_prompt, api_key=api_key, model_id=model_options[selected_model]["id"])
        t3_elapsed = time.time() - t3
        info3.empty()
        st.success(f"Step3 : LLM 질의 완료!  [{format_time(t3_elapsed)}]")
        with st.expander("LLM 응답 결과 (클릭하여 펼치기)", expanded=False):
            st.markdown(answer)
        with st.expander("Query Statement (클릭하여 펼치기)", expanded=False):
            sql_query = extract_sql(answer)
            st.code(sql_query, language="sql")
        # 4단계: SQL 실행(조회)
        info4 = st.empty()
        t4 = time.time()
        info4.info("Step4 : SQL 실행(데이터 조회) 중...")
        try:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
            df = run_sql(sql_query, conn_str)
            t4_elapsed = time.time() - t4
            info4.empty()
            if df is not None:
                st.success(f"Step4 : SQL 데이터 조회 완료!  [{format_time(t4_elapsed)}]")
                with st.expander("DB 조회 결과 (클릭하여 펼치기)", expanded=True):
                    st.subheader("DB 결과")
                    st.dataframe(df)
                # 5단계: 해석 및 시각화
                info5 = st.empty()
                t5 = time.time()
                info5.info("Step5 : LLM 해석 및 시각화 중...")
                # 수치형 컬럼 변환
                for col in df.columns:
                    if df[col].dtype == 'object':
                        try:
                            df[col] = pd.to_numeric(df[col], errors='ignore')
                        except Exception:
                            pass
                summary_answer = summarize_result(df, client, selected_model)
                info5.empty()
                st.success(f"Step5 : LLM 해석 및 시각화 완료!  [{format_time(time.time()-t5)}]")
                with st.expander("LLM 요약/해석 및 차트 (클릭하여 펼치기)", expanded=False):
                    st.write("LLM 요약/해석:")
                    st.markdown(summary_answer)
                    plot_bar_chart(df)
            else:
                st.success(f"Step4 : SQL 실행 완료 (결과 없음)  [{format_time(t4_elapsed)}]")
        except Exception as db_e:
            info4.empty()
            st.error(f"DB 실행 오류: {db_e}")
