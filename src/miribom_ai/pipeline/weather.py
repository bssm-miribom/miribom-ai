"""판정일 D 아침 기준 D+1~3 날씨 예보 (일 강수량 mm, 최고기온). 학습 입력(rain, tmax)과 같은 뜻으로 맞춤

- 기상청 단기예보(VilageFcstInfoService_2.0, 05시 발표): API허브 키 또는 공공데이터포털 키 (collect_weather.kma_key)
  강수량 = 시간별 PCP 합, 최고기온 = TMX
- 키가 없거나 실패하면 Open-Meteo 예보 (키 필요 없음, 비상업 무료. 시험용)
- 둘 다 실패하면 빈 값. 모델은 빈 값을 '날씨 모름'으로 보고 예측함
"""
import math, re
import pandas as pd, requests
from miribom_ai.scale.collect_weather import kma_key, LAT, LON
from miribom_ai.paths import ROOT

OBS = ROOT / "data" / "weather_busan_daily.csv"   # collect_weather.py 결과 사본 (기상청 ASOS 부산 159, 커밋함)

KMA_URLS = {"apihub": "https://apihub.kma.go.kr/api/typ02/openApi/VilageFcstInfoService_2.0/getVilageFcst",
            "datagokr": "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getVilageFcst"}

def latlon_to_grid(lat, lon):
    """위경도 → 기상청 격자(nx, ny). 기상청 공개 변환식(LCC)"""
    RE, GRID, SLAT1, SLAT2, OLON, OLAT, XO, YO = 6371.00877, 5.0, 30.0, 60.0, 126.0, 38.0, 43, 136
    DEG = math.pi / 180.0
    re_ = RE / GRID
    slat1, slat2, olon, olat = SLAT1 * DEG, SLAT2 * DEG, OLON * DEG, OLAT * DEG
    sn = math.log(math.cos(slat1) / math.cos(slat2)) / math.log(math.tan(math.pi * 0.25 + slat2 * 0.5) / math.tan(math.pi * 0.25 + slat1 * 0.5))
    sf = math.tan(math.pi * 0.25 + slat1 * 0.5) ** sn * math.cos(slat1) / sn
    ro = re_ * sf / math.tan(math.pi * 0.25 + olat * 0.5) ** sn
    ra = re_ * sf / math.tan(math.pi * 0.25 + lat * DEG * 0.5) ** sn
    theta = lon * DEG - olon
    theta = (theta + math.pi) % (2 * math.pi) - math.pi
    theta *= sn
    return int(ra * math.sin(theta) + XO + 0.5), int(ro - ra * math.cos(theta) + YO + 0.5)

def pcp_mm(v):
    """단기예보 PCP 글자 → mm. '강수없음'=0, '1mm 미만'=0.5, '30.0~50.0mm'=40, '50.0mm 이상'=50"""
    v = str(v).strip()
    if v in ("강수없음", "-", "0", ""):
        return 0.0
    if "미만" in v:
        return 0.5
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", v)]
    return sum(nums) / len(nums) if nums else 0.0

def _base_time(day):
    """오늘 판정이면 지금 쓸 수 있는 가장 최근 발표(05시 또는 17시, 발표 15분 뒤부터). 05시 전이면 전날 23시"""
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    if day.normalize() != now.normalize():
        return day, "0500"
    m = now.hour * 60 + now.minute
    if m >= 17 * 60 + 15:
        return day, "1700"
    if m >= 5 * 60 + 15:
        return day, "0500"
    return day - pd.Timedelta(days=1), "2300"

def _kma(lat, lon, day, kind, key):
    nx, ny = latlon_to_grid(lat, lon)
    bd, bt = _base_time(day)
    p = dict(pageNo=1, numOfRows=1500, dataType="JSON", base_date=f"{bd:%Y%m%d}", base_time=bt, nx=nx, ny=ny)
    p["authKey" if kind == "apihub" else "serviceKey"] = key
    r = requests.get(KMA_URLS[kind], params=p, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"기상청 {r.status_code}: {r.content.decode('utf-8', 'replace')[:100]}")
    items = r.json()["response"]["body"]["items"]["item"]
    df = pd.DataFrame(items)
    df["date"] = pd.to_datetime(df["fcstDate"])
    rain = df[df["category"] == "PCP"].assign(v=lambda x: x["fcstValue"].map(pcp_mm)).groupby("date")["v"].sum()
    tmax = pd.to_numeric(df[df["category"] == "TMX"].set_index("date")["fcstValue"], errors="coerce").groupby(level=0).max()
    return rain, tmax, f"기상청 단기예보 {bd:%m-%d} {bt[:2]}시 발표"

def _observed(day):
    """지난 판정일(되돌려 보기·시연)은 예보를 다시 받을 수 없어 레포에 넣어 둔 부산 ASOS 관측(data/weather_busan_daily.csv)을 씀"""
    w = pd.read_csv(OBS, parse_dates=["date"]).set_index("date")
    return w["rain"], w["tmax"]

def _open_meteo(lat, lon):
    p = dict(latitude=lat, longitude=lon, timezone="Asia/Seoul", forecast_days=5,
             daily="precipitation_sum,temperature_2m_max")
    d = requests.get("https://api.open-meteo.com/v1/forecast", params=p, timeout=30).json()["daily"]
    idx = pd.to_datetime(d["time"])
    return pd.Series(d["precipitation_sum"], index=idx, dtype=float), pd.Series(d["temperature_2m_max"], index=idx, dtype=float)

def forecast(judge_day, lat=LAT, lon=LON):
    """판정일 D 예보(오늘이면 최신 05시·17시 발표, 지난 날짜면 ASOS 관측)로 {rain_h1, tmax_h1, ..., rain_h3, tmax_h3}와 출처를 돌려줌
    학습이 부산 지점(159) 1곳 관측이라 기본값도 그 좌표를 씀"""
    day = pd.Timestamp(judge_day).normalize()
    today = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize()
    kind, key = kma_key()
    src, err = None, None
    if day < today and OBS.exists():
        rain, tmax = _observed(day); src = "기상청 ASOS 관측 (지난 날짜라 예보 대신)"
    elif kind:
        try:
            rain, tmax, src = _kma(lat, lon, day, kind, key)
        except Exception as e:
            err = f"기상청 실패({' '.join(str(e).split())[:60]})"
    if src is None:
        try:
            rain, tmax = _open_meteo(lat, lon); src = "Open-Meteo" + (f" ({err})" if err else "")
        except Exception as e:
            return {}, f"날씨 실패: {str(e)[:80]}"
    out = {}
    for h in (1, 2, 3):
        t = day + pd.Timedelta(days=h)
        out[f"rain_h{h}"] = float(rain.get(t, float("nan")))
        out[f"tmax_h{h}"] = float(tmax.get(t, float("nan")))
    return out, src
