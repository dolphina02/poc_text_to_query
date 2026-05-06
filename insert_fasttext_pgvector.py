
import gensim
import psycopg2
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
import os



# fastText .vec 파일을 커스텀 로더로 읽어서 문제 줄을 건너뜁니다.
from gensim.models import KeyedVectors
def safe_load_word2vec_vec(filename, encoding="utf-8"):
    with open(filename, "r", encoding=encoding, errors="ignore") as f:
        header = f.readline()
        vocab_size, vector_size = map(int, header.split())
        kv = KeyedVectors(vector_size)
        words = []
        vectors = []
        for line in f:
            try:
                parts = line.rstrip().split(" ")
                word = parts[0]
                vec = np.array(parts[1:], dtype=np.float32)
                if len(vec) != vector_size:
                    continue
                words.append(word)
                vectors.append(vec)
            except Exception:
                continue
        kv.add_vectors(words, vectors)
    return kv

model = safe_load_word2vec_vec('cc.ko.300.vec', encoding="utf-8")
# (참고) .bin(binary, facebook 포맷) 사용 시 아래 코드로 교체
# model = gensim.models.fasttext.load_facebook_vectors('cc.ko.300.bin')


# DB 연결 정보 (.env 사용)
load_dotenv()
PG_CONN_STR = os.getenv("PG_CONN_STR")

# DB 연결
conn = psycopg2.connect(PG_CONN_STR)
cur = conn.cursor()

# 테이블 생성 (한 번만 실행)
cur.execute('''
CREATE TABLE IF NOT EXISTS fasttext_words (
    word TEXT PRIMARY KEY,
    vector VECTOR(300)
)
''')
conn.commit()

# 벡터 INSERT (BATCH 단위, 전체 단어)
batch = []
batch_size = 1000
for i, word in enumerate(tqdm(model.index_to_key)):
    vec = model[word]
    batch.append((word, list(vec)))
    if len(batch) >= batch_size:
        cur.executemany(
            "INSERT INTO fasttext_words (word, vector) VALUES (%s, %s) ON CONFLICT (word) DO NOTHING",
            batch
        )
        conn.commit()
        batch = []
# 남은 데이터 커밋
if batch:
    cur.executemany(
        "INSERT INTO fasttext_words (word, vector) VALUES (%s, %s) ON CONFLICT (word) DO NOTHING",
        batch
    )
    conn.commit()
cur.close()
conn.close()

print("fastText 벡터 DB 적재 완료!")
