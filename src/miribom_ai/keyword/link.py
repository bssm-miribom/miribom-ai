"""키워드 → 장소 연결 (1순위: 검색 동시 급등, 보조: 기사 동시 출현)

누수 방지: 판정일 D면 키워드·장소 검색 지수 모두 D-1까지만 씀
"""
import numpy as np, pandas as pd
from miribom_ai.keyword import config as C

LEVELS = ["낮음", "보통", "높음"]

def load_pool(root=None):
    """연결 후보 장소 = places.csv(추적 장소) + data/link_pool.csv(검색 지수만 보는 부산 주요 장소)
    반환: [{"place", "keywords": [...]}]"""
    from miribom_ai.paths import ROOT
    root = root or ROOT
    out = {}
    for f in (root / "places.csv", root / "data" / "link_pool.csv"):
        if not f.exists():
            continue
        for _, r in pd.read_csv(f).iterrows():
            kws = [k for k in str(r["keywords"]).split("|") if k]
            out.setdefault(r["place"], []).extend(k for k in kws if k not in out.get(r["place"], []))
    return [{"place": p, "keywords": k} for p, k in out.items()]

def onset(kw, base):
    """키워드가 '뜬' 첫날: base 이전 WINDOW_MAX일 안에서, 평소(직전 28일) 중앙값의 3배 이상이고 지수 1 이상인 첫날
    평소에 없던 단어(중앙값 0)는 처음 0보다 커진 날"""
    kw = kw[kw.index <= base]
    for d in pd.date_range(base - pd.Timedelta(days=C.WINDOW_MAX - 1), base):
        if d not in kw.index:
            continue
        prev = kw[(kw.index < d) & (kw.index >= d - pd.Timedelta(days=C.BASE_DAYS))]
        med = float(prev.median()) if len(prev) else 0.0
        if kw[d] >= 1 and kw[d] >= 3 * med:
            return d
    return None

def _ratio(s, start, base):
    s = s[s.index <= base]
    win = s[(s.index >= start)]
    ref = s[(s.index < start) & (s.index >= start - pd.Timedelta(days=C.BASE_DAYS))]
    b = float(ref.mean()) if len(ref) else 0.0
    if not len(win) or b <= 0:
        return None
    return float(win.mean()) / b

def _corr(a, b, start, base):
    idx = pd.date_range(start - pd.Timedelta(days=C.CORR_PAD), base)
    x, y = a.reindex(idx, fill_value=0).values, b.reindex(idx, fill_value=0).values
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])

def cooccur(docs, keyword, pool):
    """기사 제목·요약 목록에서 키워드가 들어간 글 중 장소 이름이 같이 나온 건수"""
    hit = [d for d in docs if keyword in d]
    cnt = {p["place"]: sum(any(k in d for k in p["keywords"] + [p["place"]]) for d in hit) for p in pool}
    return len(hit), {k: v for k, v in cnt.items() if v}

def link_keyword(keyword, kw_series, place_series, judge_day, docs=None, pool=None, source_query_counts=None):
    """keyword: 새 단어, kw_series: 그 단어 검색 지수(날짜 인덱스), place_series: {장소: 검색 지수}
    judge_day: 판정일 D (자료는 D-1까지). docs: 같은 기간 기사 제목·요약(선택)
    source_query_counts: {검색어: 기사 수} (선택). 주 검색어가 등록 장소 이름·검색어면 근거 문구에 붙임
    반환: {"키워드", "판정일", "뜬 날", "후보": [...상위 3], "추천", "신뢰도", "근거", "경보"}
    경보: 단어 검색이 뜬 날이 있고 장소 검색도 같이 올라 신뢰도 보통 이상이면 "1단계(관심 급증)". 2·3단계는 여기서 안 냄"""
    D = pd.Timestamp(judge_day); base = D - pd.Timedelta(days=1)
    out = {"키워드": keyword, "판정일": str(D.date()), "자료 기준일": str(base.date()), "뜬 날": None,
           "후보": [], "추천": None, "신뢰도": "낮음", "근거": "", "경보": None}
    st = onset(kw_series, base)
    if st is None:
        out["근거"] = f"최근 {C.WINDOW_MAX}일 안에 키워드 검색이 뜬 날이 없음"
        return out
    out["뜬 날"] = str(st.date())
    rows = []
    for place, s in place_series.items():
        r = _ratio(s, st, base)
        if r is None:
            continue
        pre = _ratio(s, st - pd.Timedelta(days=1), st - pd.Timedelta(days=1))   # 키워드가 뜨기 전날 이미 오르고 있었는지
        rows.append({"장소": place, "검색 배수": round(r, 1), "전날 배수": None if pre is None else round(pre, 1), "상관": None if (c := _corr(kw_series, s, st, base)) is None else round(c, 2)})
    rows.sort(key=lambda x: -x["검색 배수"])
    n_docs, co = cooccur(docs, keyword, pool or [{"place": p, "keywords": []} for p in place_series]) if docs else (0, {})
    for x in rows:
        x["기사 동시 출현"] = co.get(x["장소"], 0)
    out["후보"] = rows[:3]
    if not rows:
        out["근거"] = "비교할 장소 검색 지수가 없음"
        return out
    top, second = rows[0], (rows[1]["검색 배수"] if len(rows) > 1 else 0.0)
    gap = top["검색 배수"] / max(second, 1.0)       # 2위가 평소 이하(1배 미만)면 1배로 봄
    lv = 0
    already = top.get("전날 배수") is not None and top["전날 배수"] >= C.PRE_MAX   # 장소가 먼저 뜬 경우 = 다른 이유일 수 있음
    if already:
        pass
    elif top["검색 배수"] >= C.HIGH_RATIO and gap >= C.HIGH_GAP:
        lv = 2
    elif top["검색 배수"] >= C.MID_RATIO and gap >= C.MID_GAP:
        lv = 1
    reason = f"{top['장소']} 검색 평소의 {top['검색 배수']}배, 2위 {second:.1f}배"
    if already:
        reason += f" · 장소 검색이 키워드보다 먼저 오름(전날 {top['전날 배수']}배)"
    # 보조 근거: 기사 동시 출현
    if n_docs:
        cp, cn = max(co.items(), key=lambda kv: kv[1]) if co else (None, 0)
        if cn >= C.COOC_MIN_DOCS and cn / n_docs >= C.COOC_SHARE:
            if cp == top["장소"]:
                lv = max(lv, 1) if lv < 2 else 2
                reason += f" · 기사 {n_docs}건 중 {cn}건에 같이 나옴"
            elif lv < 2:
                top = next((x for x in rows if x["장소"] == cp), {"장소": cp})
                lv = 1
                reason = f"검색 근거 약함 · 기사 {n_docs}건 중 {cn}건에 {cp} 같이 나옴"
    if source_query_counts:
        qn = sum(source_query_counts.values())
        mq, mn = max(source_query_counts.items(), key=lambda kv: kv[1])
        for p in (pool or [{"place": p, "keywords": []} for p in place_series]):
            if mq == p["place"] or mq in p["keywords"]:
                reason += f" · 기사 {qn}건 중 {mn}건이 '{mq}' 검색에서 나옴"
                break
    out["신뢰도"] = LEVELS[lv]
    out["추천"] = top["장소"] if lv > 0 else None
    out["근거"] = reason if lv > 0 else f"뚜렷한 장소 없음 ({reason}) · 관리자가 직접 고름"
    # 1단계만: 단어 검색과 장소 검색이 둘 다 오른 경우 (기사 동시 출현만으로는 안 냄)
    rec = next((x for x in rows if x["장소"] == out["추천"]), None)
    if lv >= 1 and rec and rec.get("검색 배수", 0) >= C.MID_RATIO:
        out["경보"] = "1단계(관심 급증)"
    return out
