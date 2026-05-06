import streamlit as st
st.set_page_config(layout="wide", page_title="Text To SQL Demo", page_icon="📝")
from openai import OpenAI
import psycopg2
import re
import pandas as pd
import plotly.express as px
import os

# 사이드바에 설정 입력
with st.sidebar:
    st.header("모델 및 QueryDB 설정")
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
    model_names = list(model_options.keys())
    selected_model = st.selectbox("모델 선택", model_names)
    api_key = os.getenv("OPENAI_API_KEY", "")
    default_conn = os.getenv("PG_CONN_STR", "")
    conn_str = st.text_input("NeonDB Connection String", value=default_conn)

st.title("Text To SQL Demo")

user_prompt = st.text_area("궁금한 것들을 질문하세요:", height=100)
if user_prompt:
    prompt = user_prompt + "\n\nSQL 문은 반드시 PostgreSQL 표현식에 맞게 생성해줘."
else:
    prompt = ""
btn = st.button("실행", key="submit_btn", use_container_width=True)

if btn:
    if not api_key:
        st.warning(f"API Key를 입력하세요.")
    elif not prompt:
        st.warning("프롬프트를 입력하세요.")
    else:
        with st.spinner(f"{selected_model}에 질의 중..."):
            try:
                client = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=api_key,
                )
                completion = client.chat.completions.create(
                    model=model_options[selected_model]["id"],
                    messages=[
                        {"role": "user", "content": prompt}
                    ]
                )
                answer = completion.choices[0].message.content.strip()
                col_left, col_right = st.columns([2, 1])
                with col_left:
                    st.write("응답결과:")
                    st.write(answer)
                    sql_match = re.search(r"```sql\s*(.*?)```", answer, re.DOTALL)
                    if sql_match:
                        sql_query = sql_match.group(1).strip()
                    else:
                        sql_query = answer.split(';')[0].strip()
                    with st.expander("추출된 SQL 쿼리 (클릭하여 펼치기)", expanded=False):
                        st.code(sql_query, language="sql")
                with col_right:
                    st.subheader("DB 결과 및 시각화")
                    try:
                        with psycopg2.connect(conn_str) as conn:
                            with conn.cursor() as cur:
                                cur.execute(sql_query)
                                if cur.description:
                                    rows = cur.fetchall()
                                    columns = [desc[0] for desc in cur.description]
                                    st.dataframe([dict(zip(columns, row)) for row in rows])
                                    df = pd.DataFrame(rows, columns=columns)
                                    for col in df.columns:
                                        if df[col].dtype == 'object':
                                            try:
                                                df[col] = pd.to_numeric(df[col], errors='ignore')
                                            except Exception:
                                                pass
                                    summary_prompt = f"아래의 RDB 결과를 요약하거나 해석해줘.\n\n{df.head().to_markdown()}"
                                    summary_completion = client.chat.completions.create(
                                        model=model_options[selected_model]["id"],
                                        messages=[
                                            {"role": "user", "content": summary_prompt}
                                        ]
                                    )
                                    summary_answer = summary_completion.choices[0].message.content.strip()
                                    st.write("LLM 요약/해석:")
                                    st.markdown(summary_answer)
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
            except Exception as e:
                st.error(f"API 호출 중 오류 발생: {e}")
