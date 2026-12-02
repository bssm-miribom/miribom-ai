"""서버에서 부르는 신규 키워드 연결 (관리자가 키워드를 넣으면 후보 장소 + 신뢰도를 돌려줌)

- 운영: 키워드·후보 장소 검색 지수를 데이터랩에서 판정일 전날까지만 받아 옴
- demo(키 없음): 받아 둔 data/raw/places/*.csv로 계산 (부캉이·불꽃축제 등 검증 사례 재현용)
"""
import os, time
import pandas as pd
from miribom_ai.paths import ROOT
from miribom_ai.keyword.link import link_keyword, load_pool

RAW = ROOT / "data" / "raw" / "places"
FETCH_DAYS = 60   # 연결에는 평소 28일 + 뜬 뒤 며칠만 필요

def _file_series(name):
    for f in (RAW / f"{name}.csv", RAW / f"_eval_{name}별칭.csv", RAW / f"_eval_{name}.csv", RAW / f"_eval_{name}단독.csv"):
        if f.exists():
            df = pd.read_csv(f, parse_dates=["date"])
            s = df.set_index("date")["ratio"].astype(float)
            return s.reindex(pd.date_range(s.index.min(), s.index.max()), fill_value=0.0)
    return None

def _merge_pool(places):
    """places=[{"place","keywords"}](서버 DB 장소, 별칭 제외) + load_pool() 합침. 같은 이름은 places 우선"""
    out = {}
    for p in list(places or []) + load_pool():
        kws = [k for k in p["keywords"] if k]
        out.setdefault(p["place"], [])
        out[p["place"]] += [k for k in kws if k not in out[p["place"]]]
    return [{"place": p, "keywords": k or [p]} for p, k in out.items()]

def check(keyword, judge_day=None, demo=False, places=None):
    keyword = keyword.strip()
    D = pd.Timestamp(judge_day) if judge_day else pd.Timestamp.now(tz="Asia/Seoul").normalize().tz_localize(None)
    base = D - pd.Timedelta(days=1)
    pool = _merge_pool(places) if places else load_pool()
    cid, cs = os.environ.get("NAVER_CLIENT_ID"), os.environ.get("NAVER_CLIENT_SECRET")
    if demo or not (cid and cs):
        src = "받아 둔 데이터랩 파일"
        kw = _file_series(keyword)
        if kw is None:
            raise LookupError(f"'{keyword}' 검색 지수 파일이 없음 (demo 모드는 받아 둔 사례만 됨)")
        places = {}
        for p in pool:
            for k in p["keywords"] + [p["place"]]:
                if (s := _file_series(k)) is not None:
                    places[p["place"]] = s
                    break
    else:
        from miribom_ai.surge.collect import fetch_datalab
        src = "네이버 데이터랩 (판정일 전날까지)"
        kw = fetch_datalab([keyword], base, cid, cs, days=FETCH_DAYS)
        places = {}
        for p in pool:
            try:
                places[p["place"]] = fetch_datalab(p["keywords"][:20], base, cid, cs, days=FETCH_DAYS)
            except Exception:
                continue
            time.sleep(0.1)
    kw = kw[kw.index <= base]
    places = {k: v[v.index <= base] for k, v in places.items()}
    out = link_keyword(keyword, kw, places, D, pool=pool)
    out["자료 출처"] = src
    out["비교 장소 수"] = len(places)
    return out
