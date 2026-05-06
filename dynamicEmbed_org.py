import streamlit as st
import psycopg2
from sentence_transformers import SentenceTransformer

from dotenv import load_dotenv
import os

load_dotenv()
st.set_page_config(layout="wide", page_title="ANP 벡터 임베딩 관리", page_icon="🧬")
st.title("🧬 ANP 벡터 임베딩 관리")

PG_CONN_STR = os.getenv("PG_CONN_STR")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_DEFAULT_CONTEXT = os.getenv("LLM_DEFAULT_CONTEXT", "")


model = SentenceTransformer('snunlp/KR-SBERT-V40K-klueNLI-augSTS')
# 형태소 분석기
from konlpy.tag import Okt
okt = Okt()

# 테이블별 정보
embed_targets = [
    {"name": "table_meta_embeddings_ln", "label": "[Meta] 테이블/컬럼 메타정보", "col": "meta_text"},
    {"name": "table_relation_embeddings_ln", "label": "[Relation] 테이블 관계 정보", "col": "relation_text"},
    {"name": "sample_query_embeddings_ln", "label": "[Sample] 샘플 쿼리", "col": "query_text"},
    {"name": "term_dictionary_embeddings_ln", "label": "[Term] 용어사전", "col": "term_text"},
]

st.sidebar.header("임베딩 테이블 선택")
target_labels = [t["label"] for t in embed_targets]
target_idx = st.sidebar.selectbox("임베딩 테이블", list(range(len(target_labels))), format_func=lambda i: target_labels[i])
target = embed_targets[target_idx]

st.subheader(f"{target['label']} 입력 및 임베딩")


# 입력 UI 분기
meta_idx = target['name'] == 'table_meta_embeddings_ln'
relation_idx = target['name'] == 'table_relation_embeddings_ln'
sample_idx = target['name'] == 'sample_query_embeddings_ln'
term_idx = target['name'] == 'term_dictionary_embeddings_ln'

if meta_idx:
    col1, col2, col3, col4 = st.columns([2,2,2,5])
    with col1:
        table_name = st.text_input('테이블명')
    with col2:
        column_name = st.text_input('컬럼명')
    with col3:
        data_type = st.text_input('데이터타입')
    with col4:
        description = st.text_input('설명')
    if st.button("임베딩 및 저장", use_container_width=True):
        if not (table_name and column_name and data_type and description):
            st.warning("모든 항목을 입력하세요.")
        else:
            # 기존 포맷: [anp_data] 컬럼 'cls_ym' (VARCHAR) : 기준년월 (예: 201901, 201912)
            meta_text = f"[{table_name}] 컬럼 '{column_name}' ({data_type}) : {description}"
            emb = model.encode(meta_text).tolist()
            with psycopg2.connect(PG_CONN_STR) as conn:
                with conn.cursor() as cur:
                    cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (meta_text, emb))
                    # 한글 명사 추출 및 term_token_embeddings_ln 저장
                    hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in meta_text])
                    nouns = okt.nouns(hangul)
                    for n in set(nouns):
                        n_emb = model.encode(n).tolist()
                        try:
                            cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'table_meta', n_emb))
                        except Exception:
                            pass
                    conn.commit()
            st.success(f"{target['label']} 임베딩 및 저장 완료! (한글 형태소 임베딩 포함)")
elif relation_idx:
    relation_text = st.text_area('테이블 관계 설명', height=80)
    if st.button("임베딩 및 저장", use_container_width=True):
        if not relation_text.strip():
            st.warning("입력값을 작성하세요.")
        else:
            emb = model.encode(relation_text.strip()).tolist()
            with psycopg2.connect(PG_CONN_STR) as conn:
                with conn.cursor() as cur:
                    cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (relation_text.strip(), emb))
                    # 한글 명사 추출 및 term_token_embeddings_ln 저장
                    hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in relation_text.strip()])
                    nouns = okt.nouns(hangul)
                    for n in set(nouns):
                        n_emb = model.encode(n).tolist()
                        try:
                            cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'relation', n_emb))
                        except Exception:
                            pass
                    conn.commit()
            st.success(f"{target['label']} 임베딩 및 저장 완료! (형태소 임베딩 포함)")
elif sample_idx:
    import streamlit as st_session
    if 'sample_test_ok' not in st.session_state:
        st.session_state['sample_test_ok'] = False
    if 'sample_test_result' not in st.session_state:
        st.session_state['sample_test_result'] = ''
    col1, col2 = st.columns(2)
    with col1:
        q = st.text_area('Q (질문)', height=70, key="q")
    with col2:
        a = st.text_area('A (SQL)', height=70, key="a")
    test_col, save_col = st.columns([1,1])
    with test_col:
        if st.button('테스트', key='sample_test_btn', use_container_width=True):
            st.session_state['sample_test_result'] = ''
            st.session_state['sample_test_ok'] = False
            if not a.strip():
                st.warning('SQL을 입력하세요.')
            else:
                try:
                    with psycopg2.connect(PG_CONN_STR) as conn:
                        with conn.cursor() as cur:
                            cur.execute(a.strip())
                            if cur.description:
                                rows = cur.fetchall()
                                st.session_state['sample_test_result'] = f"OK! 결과 {len(rows)}건 반환"
                            else:
                                st.session_state['sample_test_result'] = "OK! (결과 없음)"
                            st.session_state['sample_test_ok'] = True
                except Exception as e:
                    st.session_state['sample_test_result'] = f"실패: {e}"
                    st.session_state['sample_test_ok'] = False
    with save_col:
        disabled = not st.session_state.get('sample_test_ok', False)
        if st.button("임베딩 및 저장", key='sample_save_btn', use_container_width=True, disabled=disabled):
            if not (q.strip() and a.strip()):
                st.warning("Q와 A를 모두 입력하세요.")
            else:
                sample_text = f"Q: {q.strip()}\nA: {a.strip()}"
                emb = model.encode(sample_text).tolist()
                with psycopg2.connect(PG_CONN_STR) as conn:
                    with conn.cursor() as cur:
                        cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (sample_text, emb))
                        # 한글 명사 추출 및 term_token_embeddings_ln 저장 (질문 부분만)
                        q_part = q.strip()
                        hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in q_part])
                        nouns = okt.nouns(hangul)
                        for n in set(nouns):
                            n_emb = model.encode(n).tolist()
                            try:
                                cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'sample_query', n_emb))
                            except Exception:
                                pass
                        conn.commit()
                st.success(f"{target['label']} 임베딩 및 저장 완료! (형태소 임베딩 포함)")
                st.session_state['sample_test_ok'] = False
                st.session_state['sample_test_result'] = ''
    if st.session_state.get('sample_test_result'):
        st.info(f"테스트 결과: {st.session_state['sample_test_result']}")
elif term_idx:
    col1, col2 = st.columns([2,5])
    with col1:
        term = st.text_input('용어')
    with col2:
        term_desc = st.text_input('설명')
    if st.button("임베딩 및 저장", use_container_width=True):
        if not (term.strip() and term_desc.strip()):
            st.warning("용어와 설명을 모두 입력하세요.")
        else:
            # 기존 포맷: 'cancer'는 '암'을 의미하며, 암보험 상품군입니다.
            term_text = f"'{term.strip()}'는 '{term_desc.strip()}" + ("'을 의미합니다." if not term_desc.strip().endswith("입니다.") else "")
            emb = model.encode(term_text).tolist()
            with psycopg2.connect(PG_CONN_STR) as conn:
                with conn.cursor() as cur:
                    cur.execute(f"INSERT INTO {target['name']} ({target['col']}, embedding) VALUES (%s, %s)", (term_text, emb))
                    # 한글 명사 추출 및 term_token_embeddings_ln 저장
                    hangul = ''.join([c if '\uac00' <= c <= '\ud7a3' else ' ' for c in term_text])
                    nouns = okt.nouns(hangul)
                    for n in set(nouns):
                        n_emb = model.encode(n).tolist()
                        try:
                            cur.execute("INSERT INTO term_token_embeddings_ln (term, source, embedding) VALUES (%s, %s, %s)", (n, 'term_dictionary', n_emb))
                        except Exception:
                            pass
                    conn.commit()
            st.success(f"{target['label']} 임베딩 및 저장 완료! (형태소 임베딩 포함)")

with st.expander("최근 입력된 임베딩 정보 (최신 10건)", expanded=False):
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.execute(f"SELECT id, {target['col']} FROM {target['name']} ORDER BY id DESC LIMIT 10")
            rows = cur.fetchall()
            if rows:
                for rid, txt in rows:
                    st.markdown(f"<div style='padding:0.2rem 0.5rem; background:#f4f6fa; border-radius:0.4rem; margin-bottom:0.2rem; font-size:0.92rem; color:#222;'><b style='color:#444;'>ID {rid}</b>: {txt}</div>", unsafe_allow_html=True)
            else:
                st.info("아직 입력된 데이터가 없습니다.")
