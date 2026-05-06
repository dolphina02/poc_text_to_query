# ANP RAG 기반 Text-to-SQL Demo

자연어 질문을 SQL 쿼리로 변환하고 실행하는 RAG(Retrieval-Augmented Generation) 기반 데모 애플리케이션입니다.

## 주요 기능

- **자연어 → SQL 변환**: 사용자의 한국어 질문을 PostgreSQL 쿼리로 자동 변환
- **벡터 검색 기반 컨텍스트 검색**: pgvector를 활용한 유사도 기반 메타정보 검색
- **다중 LLM 지원**: Mixtral, DeepSeek, Llama, Gemma 등 여러 모델 선택 가능
- **자동 결과 해석 및 시각화**: 쿼리 결과를 LLM이 요약하고 차트로 시각화

## 기술 스택

- **Frontend**: Streamlit
- **Database**: PostgreSQL + pgvector
- **Embedding Model**: KR-SBERT-V40K (한국어 특화)
- **LLM**: OpenRouter API (Mixtral, DeepSeek, Llama, Gemma)
- **형태소 분석**: KoNLPy (Okt)
- **시각화**: Plotly

## 설치 방법

### 1. 필수 패키지 설치

```bash
pip install streamlit psycopg2-binary sentence-transformers openai pandas plotly python-dotenv konlpy
```

### 2. 환경 변수 설정

`.env` 파일을 생성하고 다음 내용을 입력하세요:

```env
PG_CONN_STR=postgresql://user:password@host:port/database
OPENAI_API_KEY=your_openrouter_api_key
LLM_DEFAULT_CONTEXT=기본 컨텍스트 정보 (선택사항)
```

### 3. 데이터베이스 준비

다음 테이블들이 PostgreSQL에 준비되어 있어야 합니다:

- `table_meta_embeddings_ln`: 테이블/컬럼 메타정보
- `table_relation_embeddings_ln`: 테이블 간 관계 정보
- `sample_query_embeddings_ln`: 샘플 쿼리 예시
- `term_dictionary_embeddings_ln`: 용어 사전
- `term_token_embeddings_ln`: 용어-토큰 매핑

각 테이블은 `embedding` 컬럼(vector 타입)을 포함해야 합니다.

## 실행 방법

기본(메인) 앱:

```bash
streamlit run anp_demo.py
```

간단 비교/실험용 앱:

```bash
streamlit run streamlit-3.py
```

## 현재 파일 구성

- `anp_demo.py`: 메인 앱 (ANP RAG, `_ln` 테이블 사용)
- `streamlit-3.py`: 비교/실험용 Streamlit 앱

## 사용 방법

1. **모델 선택**: 사이드바에서 사용할 LLM 모델 선택
2. **DB 연결**: NeonDB Connection String 입력 (기본값은 .env에서 로드)
3. **질문 입력**: 자연어로 질문 작성 (예: "2024년 매출이 가장 높은 제품은?")
4. **실행**: "LLM에 질의 및 SQL 실행" 버튼 클릭

## 처리 단계

애플리케이션은 5단계로 동작합니다:

1. **Step 1**: 임베딩 및 벡터 테이블 검색
   - 질문과 유사한 메타정보, 관계, 샘플 쿼리, 용어 검색
   
2. **Step 2**: LLM 프롬프트 생성
   - 검색된 컨텍스트를 조합하여 프롬프트 구성
   
3. **Step 3**: LLM 질의
   - OpenRouter API를 통해 SQL 쿼리 생성
   
4. **Step 4**: SQL 실행
   - 생성된 쿼리를 PostgreSQL에서 실행
   
5. **Step 5**: 결과 해석 및 시각화
   - LLM이 결과를 요약하고 Plotly로 차트 생성

## 주요 함수

- `retrieve_topk_ln()`: pgvector 기반 유사도 검색
- `request_llm()`: LLM API 호출
- `extract_sql()`: LLM 응답에서 SQL 추출
- `run_sql()`: SQL 실행 및 DataFrame 반환
- `summarize_result()`: 결과 요약
- `plot_bar_chart()`: 막대 차트 시각화

## 지원 모델

- Mixtral-8x7B
- DeepSeek Qwen3 8B
- Llama 3.1 8B Instruct
- Gemma3 12B

## 라이선스

MIT