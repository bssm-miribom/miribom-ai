"""신규 단어 찾기: 기사 제목에서 평소엔 없던 단어가 급증하면 후보로 뽑음

- 형태소 분석기 없이 규칙으로 자름 (한글·영문·숫자 2~8자, 흔한 조사 떼기). AI에 넣지 않음
- 이미 아는 장소 이름·흔한 단어는 뺌
- 입력: [(날짜, 제목)], 판정일 D → D-1까지만 씀 (누수 방지)
"""
import re
from collections import Counter
import pandas as pd
from miribom_ai.keyword import config as C

JOSA = ("에서는", "으로는", "에서", "으로", "까지", "부터", "에게", "처럼", "이랑", "은", "는", "가", "을", "를",
        "의", "에", "로", "와", "과", "랑")   # '이'·'도'·'만'은 떼지 않음 (부캉이·영도처럼 이름 끝 글자와 겹침)
STOP = set("부산 부산시 부산의 오늘 내일 어제 올해 지난 이번 관련 사진 영상 뉴스 기자 속보 단독 종합 시민 관광객 방문객 "
           "인파 몰려 몰린 인기 화제 등장 공개 진행 개최 행사 축제 주말 연휴 추석 설날 명절 사람 첫날 마지막".split())
SOURCES = {"news": "뉴스 제목 (Google News RSS, 지역명 검색)", "threads": "Threads (API 승인 후 추가)"}
TOKEN = re.compile(r"[가-힣A-Za-z0-9]{2,12}")

def tokens(text):
    out = set()
    for t in TOKEN.findall(re.sub(r"<[^>]+>|&\w+;", " ", text)):
        for j in JOSA:
            if t.endswith(j) and len(t) - len(j) >= 2:
                t = t[: -len(j)]; break
        if 2 <= len(t) <= 8 and t not in STOP and not t.isdigit():
            out.add(t)
    return out

def load_news_csv(path):
    """수집한 뉴스 제목 CSV(query, pub_date, title, ...) → [(날짜, 제목, 검색어)]"""
    df = pd.read_csv(path)
    return list(zip(df["pub_date"], df["title"].astype(str), df["query"].astype(str)))

def new_terms(docs, judge_day, known=()):
    """docs: [(날짜, 제목)] 또는 [(날짜, 제목, 검색어)] → 판정일 D 기준 신규 단어 후보 [{"단어", "어제 기사 수", "지난 28일 기사 수"}]
    어제(D-1) 기사에 NEW_MIN_DOCS건 이상 나오고, 평소 28일엔 NEW_MAX_PAST건 이하인 단어
    '평소'(지난 28일)는 최근 WINDOW_MAX일(오늘=D-1 포함)을 뺀 그 전 28일. 직전 2일은 평소에도 오늘에도 안 셈
    최근 며칠을 평소에 넣으면 천천히 뜨는 단어가 평소에 섞여 영영 신규가 안 됨 (28일 이동평균 문제와 같음). 부캉이 재현에서 발견해 고침"""
    D = pd.Timestamp(judge_day); base = D - pd.Timedelta(days=1)
    past_end = base - pd.Timedelta(days=C.WINDOW_MAX - 1)          # 이 날짜 전까지만 평소
    past_start = past_end - pd.Timedelta(days=C.BASE_DAYS)
    today, past, qcnt = Counter(), Counter(), {}
    for doc in docs:
        day, text = doc[0], doc[1]
        q = doc[2] if len(doc) > 2 else None
        d = pd.Timestamp(day).normalize()
        if d == base:
            tk = tokens(text)
            today.update(tk)
            if q:
                for w in tk:
                    qcnt.setdefault(w, Counter())[q] += 1
        elif past_start <= d < past_end:
            past.update(tokens(text))
    known = set(known)
    out = []
    for w, n in today.items():
        if n >= C.NEW_MIN_DOCS and past[w] <= C.NEW_MAX_PAST and not any(w in k or k in w for k in known):
            qc = qcnt.get(w, Counter())
            out.append({"단어": w, "어제 기사 수": n, "지난 28일 기사 수": past[w],
                        "주 검색어": qc.most_common(1)[0][0] if qc else None, "검색어별 건수": dict(qc)})
    return sorted(out, key=lambda x: -x["어제 기사 수"])
