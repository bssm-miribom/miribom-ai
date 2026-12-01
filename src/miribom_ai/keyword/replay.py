"""북항(부캉이) 되돌려 보기: 판정일마다 발견 → 확인 → 1단계를 그날 알 수 있던 자료만으로 다시 돌림

사용: python -m miribom_ai.keyword.replay   → results/keyword_replay_bukhang.csv
- 판정일 D = 2026-09-17 ~ 09-25
- (a) 발견: data/raw/news/titles_2026-09.csv 중 D-1 이전 기사만 → new_terms (known = 등록 장소 이름·검색어)
- (b) 확인: 이전 판정일에 이미 발견된 단어만, 데이터랩 단어 파일(_eval_<단어>.csv / _eval_<단어>단독.csv)과
      장소 파일(data/raw/places)을 D-1까지 잘라 link_keyword. 파일이 없는 단어는 '데이터랩 미수집'
- 같은 날 발견된 다른 신규 단어(오탐 후보)도 전부 표에 남김
- 한계: 뉴스 제목은 2026-12-01에 다시 모은 것(구글 뉴스 검색어당 100건 상한). 과거 날짜를 다시 모으면 결과가 달라질 수 있음
"""
from collections import Counter
import pandas as pd
from miribom_ai.paths import ROOT
from miribom_ai.keyword.discover import load_news_csv, new_terms, tokens
from miribom_ai.keyword.link import link_keyword, load_pool

RAW = ROOT / "data" / "raw" / "places"
NEWS = ROOT / "data" / "raw" / "news" / "titles_2026-09.csv"
DAYS = pd.date_range("2026-09-17", "2026-09-25")

def _series(path):
    df = pd.read_csv(path, parse_dates=["date"])
    s = df.set_index("date")["ratio"].astype(float)
    return s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0.0)

def word_file(w):
    for f in (RAW / f"_eval_{w}.csv", RAW / f"_eval_{w}단독.csv"):
        if f.exists():
            return f
    return None

def place_series(pool):
    out = {}
    for p in pool:
        for k in p["keywords"] + [p["place"]]:
            if (RAW / f"{k}.csv").exists():
                out[p["place"]] = _series(RAW / f"{k}.csv")
                break
    return out

def query_counts(docs, w, start, base):
    """start~base 기사 중 단어 w가 들어간 글의 검색어별 건수"""
    c = Counter()
    for day, text, q in docs:
        d = pd.Timestamp(day).normalize()
        if start <= d <= base and w in tokens(text):
            c[q] += 1
    return dict(c)

def main():
    docs = load_news_csv(NEWS)
    pool = load_pool()
    known = {p["place"] for p in pool} | {k for p in pool for k in p["keywords"]}
    places = place_series(pool)
    found = {}          # 단어 → 처음 발견된 판정일
    rows = []
    for D in DAYS:
        base = D - pd.Timedelta(days=1)
        past_docs = [d for d in docs if pd.Timestamp(d[0]).normalize() <= base]
        today = {x["단어"]: x for x in new_terms(past_docs, D, known=known)}
        for w in today:
            found.setdefault(w, D)
        for w in sorted(set(today) | {w for w, d in found.items() if d < D}, key=lambda w: (found[w], w)):
            x = today.get(w, {})
            row = {"판정일": str(D.date()), "단어": w, "처음 발견일": str(found[w].date()),
                   "오늘 발견": bool(x), "어제 기사 수": x.get("어제 기사 수"), "지난 28일 기사 수": x.get("지난 28일 기사 수"),
                   "주 검색어": x.get("주 검색어"), "검색어별 건수": x.get("검색어별 건수"),
                   "데이터랩": None, "뜬 날": None, "추천": None, "신뢰도": None, "1위 배수": None, "경보": None, "근거": None}
            if found[w] < D:     # 확인은 발견한 다음 판정일부터
                f = word_file(w)
                if f is None:
                    row["데이터랩"] = "데이터랩 미수집"
                else:
                    kw = _series(f)
                    kw = kw[kw.index <= base]
                    ps = {k: v[v.index <= base] for k, v in places.items()}
                    qc = query_counts(docs, w, found[w] - pd.Timedelta(days=1), base)
                    r = link_keyword(w, kw, ps, D, pool=pool, source_query_counts=qc)
                    row.update({"데이터랩": f.stem, "뜬 날": r["뜬 날"], "추천": r["추천"], "신뢰도": r["신뢰도"],
                                "1위 배수": r["후보"][0]["검색 배수"] if r["후보"] else None,
                                "경보": r["경보"], "근거": r["근거"]})
            rows.append(row)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "keyword_replay_bukhang.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    with pd.option_context("display.max_rows", None, "display.width", 250, "display.max_colwidth", 60):
        print(df.drop(columns=["근거", "검색어별 건수"]).to_string())
    print(out)
    return df

if __name__ == "__main__":
    main()
