"""키워드 → 장소 연결 검증 (받아 둔 데이터랩 CSV로, 판정일 전날까지만 써서 되돌려 보기)

사용: python3 -m miribom_ai.keyword.evaluate   → results/keyword_link_eval.csv
- 사례: 키워드 검색이 '뜬' 날(평소 중앙값 5배 이상, 지수 10 이상, 14일 안에 한 번만)을 모두 자동으로 찾음. 골라 뽑지 않음
- 판정일 = 뜬 날 다음 날 (뜬 날 하루치만 보고 판정)
- 정답 장소는 사례마다 미리 적어 둠. 후보 목록에 정답 장소가 없는 사례는 '연결 안 함'이 정답
"""
import pandas as pd
from miribom_ai.paths import ROOT
from miribom_ai.keyword.link import link_keyword, load_pool

RAW = ROOT / "data" / "raw" / "places"
# 키워드 파일, 정답 장소(None = 후보 목록에 정답 장소 없음 → 연결 안 해야 맞음), 설명
CASES = [
    ("_eval_부캉이별칭", "북항친수공원", "부캉이 (장소 이름 없는 신규 별명). 첫 급등만 봄 (10월 재급등은 이미 연결된 뒤라 대상 아님)"),
    ("부산불꽃축제", "광안리해수욕장", "행사 이름 (장소 이름 없음)"),
    ("해운대빛축제", "해운대해수욕장", "행사 이름 (장소 이름 포함, 검색만 뜨고 사람은 그대로였던 사례)"),
    ("광안리드론쇼", "광안리해수욕장", "행사 이름 (장소 이름 포함, 매주 열려 급등이 작음)"),
    ("부산국제영화제", None, "주 행사장 영화의전당이 후보 목록에 없음"),
    ("부산락페스티벌", None, "행사장 삼락생태공원이 후보 목록에 없음"),
]

def load(name):
    df = pd.read_csv(RAW / f"{name}.csv", parse_dates=["date"])
    s = df.set_index("date")["ratio"].astype(float)
    return s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0.0)

def episodes(kw, k=5.0, floor=10.0, gap=14):
    out, last = [], None
    med = kw.shift(1).rolling(28, min_periods=14).median().fillna(0)
    for d, v in kw.items():
        if v >= floor and v >= k * med[d] and (last is None or (d - last).days > gap):
            st = d   # 큰 급등 날에서 거슬러 올라가 처음 오르기 시작한 날 (최대 7일)
            while (st - d).days > -7 and (p := st - pd.Timedelta(days=1)) in kw.index and kw[p] > 0 and kw[p] >= 3 * med[p]:
                st = p
            if last is None or (st - last).days > gap:
                out.append(st)
            last = d
    return out

def main():
    pool = load_pool()
    series = {}
    for p in pool:
        f = p["keywords"][0]
        if (RAW / f"{f}.csv").exists():
            series[p["place"]] = load(f)
    rows = []
    for name, answer, desc in CASES:
        kw = load(name)
        eps = episodes(kw)
        if name.startswith("_eval_"):
            eps = eps[:1]
        for d in eps:
            for lag in (1, 2):      # 뜬 다음 날(하루치만 봄), 그다음 날(이틀치)
                D = d + pd.Timedelta(days=lag)
                if D > max(s.index.max() for s in series.values()):
                    continue
                r = link_keyword(name.replace("_eval_", "").replace("별칭", ""), kw, series, D)
                ok = (r["추천"] == answer) if answer else (r["추천"] is None)
                top = r["후보"][0] if r["후보"] else {}
                rows.append({"키워드": r["키워드"], "설명": desc, "며칠치": lag, "뜬 날": r["뜬 날"], "판정일": r["판정일"],
                             "정답": answer or "연결 안 함", "추천": r["추천"] or "연결 안 함", "신뢰도": r["신뢰도"],
                             "1위": top.get("장소"), "1위 배수": top.get("검색 배수"),
                             "2위": r["후보"][1]["장소"] if len(r["후보"]) > 1 else None,
                             "2위 배수": r["후보"][1]["검색 배수"] if len(r["후보"]) > 1 else None,
                             "맞음": ok, "근거": r["근거"]})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "keyword_link_eval.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df[["키워드", "며칠치", "뜬 날", "정답", "추천", "신뢰도", "1위", "1위 배수", "2위", "2위 배수", "맞음"]].to_string())
    for lag, g in df.groupby("며칠치"):
        hi = g[g["신뢰도"] == "높음"]
        print(f"{lag}일치: 사례 {len(g)}건, 맞음 {int(g['맞음'].sum())}건 · '높음' {len(hi)}건 중 맞음 {int(hi['맞음'].sum())}건")
    print(out)
    return df

if __name__ == "__main__":
    main()
