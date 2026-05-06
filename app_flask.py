from flask import Flask, render_template, request, redirect, url_for, flash
import numpy as np
from openai import OpenAI
import pandas as pd
import plotly
import plotly.express as px
import re
import ast
import psycopg2
from sentence_transformers import SentenceTransformer
import os

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev")
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev")

# DB 및 임베딩 모델 준비
PG_CONN_STR = os.getenv("PG_CONN_STR", "")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 테이블별 정보
embed_targets = [
    {"name": "table_meta_embeddings_ln", "label": "[Meta] 테이블/컬럼 메타정보", "col": "meta_text"},
    {"name": "table_relation_embeddings_ln", "label": "[Relation] 테이블 관계 정보", "col": "relation_text"},
    {"name": "sample_query_embeddings_ln", "label": "[Sample] 샘플 쿼리", "col": "query_text"},
    {"name": "term_dictionary_embeddings_ln", "label": "[Term] 용어사전", "col": "term_text"},
]

@app.route('/')
def index():
    cards = [
        {"title": "Text to Query", "desc": "Generate and run SQL queries from natural language.", "btn": "Go to Text to Query", "url": "/anp_demo"},
        {"title": "Ask Data", "desc": "Ask questions about your data and get LLM-powered answers.", "btn": "Go to Ask Data", "url": "#"},
        {"title": "Embedding Management", "desc": "Manage and add embedding data for anp_* vector tables.", "btn": "Go to Embedding Management", "url": "/dynamic_embed"},
    ]
    return render_template('index.html', cards=cards, portal_title="Data-centric LLM Service Portal")


# 각 카드 버튼 클릭 시 해당 Streamlit 앱을 실행하는 라우트
import subprocess
from flask import redirect, url_for


# Flask 기반 페이지 라우트 (Streamlit 연동 대신 Flask 폼 처리)

# anp_demo.py의 전체 기능 Flask 라우트로 이식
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

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve_topk_ln(table_name, column_text, query, model, top_k=2):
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

def get_all_table_meta_ln(model):
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT meta_text FROM table_meta_embeddings_ln")
            results = cur.fetchall()
            return [row[0] for row in results]

def request_llm(prompt, api_key, model_id):
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}]
    )
    return completion.choices[0].message.content.strip()

def extract_sql(answer):
    sql_match = re.search(r"```sql\s*(.*?)```", answer, re.DOTALL)
    if sql_match:
        return sql_match.group(1).strip()
    return answer.split(';')[0].strip()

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

def summarize_result(df, client, model_id):
    summary_prompt = f"아래의 RDB 결과를 요약하거나 해석해줘.\n\n{df.head().to_markdown()}"
    summary_completion = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": summary_prompt}]
    )
    return summary_completion.choices[0].message.content.strip()

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')

@app.route('/anp_demo', methods=['GET', 'POST'])
def anp_demo():
    sql = None
    answer = None
    summary_answer = None
    chart_html = None
    df_html = None
    error = None
    user_query = ''
    selected_model = list(model_options.keys())[0]
    conn_str = PG_CONN_STR
    api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    if request.method == 'POST':
        user_query = request.form.get('user_query', '').strip()
        selected_model = request.form.get('selected_model', selected_model)
        conn_str = request.form.get('conn_str', PG_CONN_STR)
        try:
            meta_contexts = get_all_table_meta_ln(model)
            relation_contexts = retrieve_topk_ln('table_relation_embeddings_ln', 'relation_text', user_query, model, top_k=1)
            sample_contexts = retrieve_topk_ln('sample_query_embeddings_ln', 'query_text', user_query, model, top_k=1)
            term_contexts = retrieve_topk_ln('term_dictionary_embeddings_ln', 'term_text', user_query, model, top_k=1)
            full_prompt = (
                f"질문: {user_query}\n\n"
                f"[테이블/컬럼 메타정보]\n" + "\n".join(meta_contexts) + "\n\n"
                f"[테이블 관계]\n" + "\n".join(relation_contexts) + "\n\n"
                f"[샘플 쿼리]\n" + "\n".join(sample_contexts) + "\n\n"
                f"[용어사전]\n" + "\n".join(term_contexts) + "\n\n"
                "SQL 문은 반드시 PostgreSQL 표현식에 맞게 생성해줘. 그리고 alias를 사용하면 큰따옴표로 묶어줘야 에러가 나지 않아"
            )
            answer = request_llm(full_prompt, api_key=api_key, model_id=model_options[selected_model]["id"])
            sql = extract_sql(answer)
            df = run_sql(sql, conn_str)
            if df is not None:
                df_html = df.to_html(classes="table table-bordered table-sm", index=False)
                client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
                summary_answer = summarize_result(df, client, model_options[selected_model]["id"])
                # 차트
                numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
                if len(numeric_cols) >= 1:
                    chart_col = numeric_cols[0]
                    fig = px.bar(df, x=df.columns[0], y=chart_col, title=f"{df.columns[0]}별 {chart_col} 값 그래프")
                    chart_html = plotly.io.to_html(fig, full_html=False)
            else:
                df_html = '<div class="alert alert-success">SQL 실행 완료 (결과 없음)</div>'
        except Exception as e:
            error = str(e)
    return render_template(
        'anp_demo.html',
        sql=sql,
        answer=answer,
        summary_answer=summary_answer,
        chart_html=chart_html,
        df_html=df_html,
        error=error,
        user_query=user_query,
        model_options=model_options,
        selected_model=selected_model,
        conn_str=conn_str,
        api_key=api_key
    )


# Flask용 dynamicEmbed: 임베딩 관리
@app.route('/dynamic_embed', methods=['GET', 'POST'])
def dynamic_embed():
    # 테이블 선택
    target_idx = int(request.form.get('target_idx', 0)) if request.method == 'POST' else int(request.args.get('target_idx', 0))
    target = embed_targets[target_idx]
    recent_rows = []
    # 최근 10건 조회
    try:
        with psycopg2.connect(PG_CONN_STR) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT id, {target['col']} FROM {target['name']} ORDER BY id DESC LIMIT 10")
                recent_rows = cur.fetchall()
    except Exception as e:
        flash(f"DB 조회 오류: {e}", "danger")

    if request.method == "POST":
        try:
            if target['name'] == 'table_meta_embeddings_ln':
                table_name = request.form.get('table_name', '').strip()
                column_name = request.form.get('column_name', '').strip()
                data_type = request.form.get('data_type', '').strip()
                description = request.form.get('description', '').strip()
                if not (table_name and column_name and data_type and description):
                    flash("모든 항목을 입력하세요.", "warning")
                else:
                    meta_text = f"[{table_name}] 컬럼 '{column_name}' ({data_type}) : {description}"
                    emb = model.encode(meta_text).tolist()
                    with psycopg2.connect(PG_CONN_STR) as conn:
                        with conn.cursor() as cur:
                            cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (meta_text, emb))
                            conn.commit()
                    flash(f"{target['label']} 임베딩 및 저장 완료!", "success")
            elif target['name'] == 'table_relation_embeddings_ln':
                relation_text = request.form.get('relation_text', '').strip()
                if not relation_text:
                    flash("입력값을 작성하세요.", "warning")
                else:
                    emb = model.encode(relation_text).tolist()
                    with psycopg2.connect(PG_CONN_STR) as conn:
                        with conn.cursor() as cur:
                            cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (relation_text, emb))
                            conn.commit()
                    flash(f"{target['label']} 임베딩 및 저장 완료!", "success")
            elif target['name'] == 'sample_query_embeddings_ln':
                q = request.form.get('q', '').strip()
                a = request.form.get('a', '').strip()
                test_sql = request.form.get('test_sql')
                save_sample = request.form.get('save_sample')
                # SQL 테스트 버튼 클릭
                if test_sql is not None:
                    if not a:
                        flash('SQL을 입력하세요.', 'warning')
                    else:
                        try:
                            with psycopg2.connect(PG_CONN_STR) as conn:
                                with conn.cursor() as cur:
                                    cur.execute(a)
                                    if cur.description:
                                        rows = cur.fetchall()
                                        flash(f"OK! 결과 {len(rows)}건 반환", 'info')
                                    else:
                                        flash("OK! (결과 없음)", 'info')
                        except Exception as e:
                            flash(f"실패: {e}", 'danger')
                # 임베딩 및 저장 버튼 클릭
                elif save_sample is not None:
                    if not (q and a):
                        flash("Q와 A를 모두 입력하세요.", "warning")
                    else:
                        sample_text = f"Q: {q}\nA: {a}"
                        emb = model.encode(sample_text).tolist()
                        with psycopg2.connect(PG_CONN_STR) as conn:
                            with conn.cursor() as cur:
                                cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (sample_text, emb))
                                conn.commit()
                        flash(f"{target['label']} 임베딩 및 저장 완료!", "success")
            elif target['name'] == 'term_dictionary_embeddings_ln':
                term = request.form.get('term', '').strip()
                term_desc = request.form.get('term_desc', '').strip()
                if not (term and term_desc):
                    flash("용어와 설명을 모두 입력하세요.", "warning")
                else:
                    term_text = f"'{term}'는 '{term_desc}" + ("'을 의미합니다." if not term_desc.endswith("입니다.") else "")
                    emb = model.encode(term_text).tolist()
                    with psycopg2.connect(PG_CONN_STR) as conn:
                        with conn.cursor() as cur:
                            cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (term_text, emb))
                            conn.commit()
                    flash(f"{target['label']} 임베딩 및 저장 완료!", "success")
        except Exception as e:
            flash(f"오류: {e}", "danger")
        # POST 후 GET으로 리다이렉트(새로고침 방지, target_idx 유지)
        return redirect(url_for('dynamic_embed', target_idx=target_idx))

    # GET: 폼 렌더링
    return render_template(
        "dynamic_embed.html",
        embed_targets=embed_targets,
        target_idx=target_idx,
        target=target,
        recent_rows=recent_rows
    )

if __name__ == '__main__':
    app.run(debug=True)
