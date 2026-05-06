import psycopg2
import random
import string
import os
from datetime import datetime

# NeonDB 연결 정보
PG_CONN_STR = os.getenv("PG_CONN_STR", "")

# 데이터 생성 규칙
cls_ym_list = [f"2019{str(m).zfill(2)}" for m in range(1, 13)]
channels = ["Banca", "GA", "TM"]
channel_detail_map = {
    "Banca": ["Banca"],
    "GA": ["GA-Large", "GA-Small"],
    "TM": ["IB", "OB", "Build"]
}
prd1_list = ["cancer", "death", "dementia", "dental", "hospital cash", "major diseases", "others", "si medical", "si others"]
prd2_list = ["dental", "건강", "종신"]
sex_list = ["male", "female"]
age_list = [str(a) for a in range(30, 80, 10)]

# 센터/본부명 생성
hq_org_nm_list = [f"division{i}" for i in range(1, 4)]
hq_org_nm_eng_list = [f"division{i}" for i in range(1, 4)]
cntr_org_nm_list = list(string.ascii_uppercase[:13])  # A~M

# 상품명 생성 함수
def make_prdnm(prd1):
    kind = random.randint(1, 5)
    prd_map = {
        "dental": "치아보험",
        "cancer": "암보험",
        "death": "사망보험",
        "dementia": "치매보험",
        "hospital cash": "입원보험",
        "major diseases": "중대질병보험",
        "others": "기타보험",
        "si medical": "실손의료보험",
        "si others": "실손기타보험"
    }
    kor = prd_map.get(prd1, "보험")
    return f"무배당{kor}{kind}종"

def random_float(min_v, max_v):
    return round(random.uniform(min_v, max_v), 2)

def make_row():
    cls_ym = random.choice(cls_ym_list)
    channel = random.choice(channels)
    channel_detail = random.choice(channel_detail_map[channel])
    region = ""
    if channel == "TM":
        region = random.choice(["서울", "경기", "부산", "대구", "광주", "대전", "울산", "인천"])
    elif channel == "GA":
        region = random.choice(["Division-1", "Division-2", "Division-3"])
    db_source = "neonDB"
    hq_org_nm = random.choice(hq_org_nm_list)
    hq_org_nm_eng = hq_org_nm
    # 센터명은 채널별로 중복 불가
    cntr_org_nm = random.choice(cntr_org_nm_list)
    cntr_org_nm_eng = cntr_org_nm
    prd1 = random.choice(prd1_list)
    prd2 = random.choice(prd2_list)
    prdnm = make_prdnm(prd1)
    sex = random.choice(sex_list)
    age = random.choice(age_list)
    new_biz_cnt = random.randint(1, 500)
    new_biz_anp = random_float(40000, 200000000)
    return (
        cls_ym, channel, channel_detail, db_source, region, hq_org_nm, cntr_org_nm, hq_org_nm_eng, cntr_org_nm_eng,
        prd1, prd2, prdnm, sex, age, new_biz_cnt, new_biz_anp
    )

def main():
    rows = [make_row() for _ in range(1000)]
    insert_sql = """
    INSERT INTO anp_data (
        cls_ym, channel, channel_detail, db_source, region, hq_org_nm, cntr_org_nm, hq_org_nm_eng, cntr_org_nm_eng,
        prd1, prd2, prdnm, sex, age, new_biz_cnt, new_biz_anp
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    with psycopg2.connect(PG_CONN_STR) as conn:
        with conn.cursor() as cur:
            cur.executemany(insert_sql, rows)
            conn.commit()
    print("1000개 샘플 데이터 삽입 완료!")

if __name__ == "__main__":
    main()
