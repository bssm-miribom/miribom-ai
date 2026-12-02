# miribom-ai

미리봄(부산 급부상 장소 인파 조기 경보)의 AI 모델 패키지. 대시보드 FastAPI 서버가 이 패키지를 불러서 씀

## 구조
```
src/miribom_ai/
  __init__.py      서버가 부르는 함수 모음 (run_daily 등)
  paths.py         데이터·모델 폴더 위치 (MIRIBOM_HOME 환경변수로 바꿀 수 있음)
  surge/      급증 탐지 (학습 없음)
    config.py      설정값 (8주, 상위 1%, 2일)
    collect.py     데이터랩 수집 (API, 웹 CSV)
    detect.py      급증 배수 계산, 1단계 판정, 과거 재현
    replay.py      과거 사례 재현 실행 (부캉이)
  scale/      규모 예측 (LightGBM 학습)
    config.py      설정값 (분위수, 예측 일수, 하이퍼파라미터)
    demo_data.py   연습용 가짜 데이터
    features.py    특징·정답 만들기 (판정일 07시 전 정보만)
    metrics.py     MAE, WAPE, 범위 적중률
    collect_visitors.py  구·군별 일별 방문자 수 수집 (공공데이터포털)
    collect_search.py    구·군별 데이터랩 검색 지수 수집
    build_table.py       두 자료 + 공휴일 → data/scale_table.csv
    train.py       학습 + 기준 모델 비교 + 모델 저장
    predict.py     학습된 모델로 D+1~3 방문객 범위 예측
  intent/     방문 의도 분류 (KcELECTRA 미세조정)
    config.py      설정값 (모델 이름, 학습률, 에폭)
    data.py        라벨링 CSV 읽기, 개인정보 지우기, 작성일 순 나누기
    baseline.py    기준 모델 (키워드 규칙)
    train.py       미세조정 학습
    predict.py     하루치 글 분류 → 장소별 가볼래 글 수만 남김
  alert/
    judge.py       예측 방문객 → 병목 밀집도 → 1·2·3단계, 판정 보류
  keyword/    신규 키워드 발견·장소 연결 (장소 이름 없는 새 단어: 부캉이 등)
    config.py      설정값 (시작값 [팀 확인], 부캉이에 맞춰 튜닝하지 않음)
    discover.py    ① 발견: 지역명으로 모은 뉴스 제목에서 평소 없던 단어 급증 (소스: 뉴스, Threads는 승인 후 추가)
    link.py        ② 확인: 다음 판정일부터 데이터랩 단어 추이 vs 장소 추이가 같이 뛰는지 → 후보 장소·신뢰도·근거
                   ③ 경보: 둘 다 오르면 1단계(관심 급증)까지만. 2·3단계는 기존 규모 예측 밀집도로
    live.py        서버에서 부름 (서버 DB 장소 목록 + data/link_pool.csv 비교). 자동 확정 없음, 관리자 승인 시 별칭 등록
    evaluate.py    행사명·별칭 사례 되돌려 보기 → results/keyword_link_eval.csv
    replay.py      북항 9/17~9/25 판정일별 발견→확인→1단계 → results/keyword_replay_bukhang.csv
  pipeline/
    run_daily.py   하루 판정 전체 흐름 (결과를 dict로 돌려줌)
    holiday_calendar.py  공휴일 (대체공휴일 포함)
places.csv    추적 장소, 검색어(|로 구분), 좌표, 평소 방문객, 병목 구간 값
models/       학습된 모델 (가짜 데이터 모델은 models/demo/, 커밋 안 함)
data/ results/  자료, 평가 결과
```

## 설치
```
pip3 install -e .              # 규모 예측·급증 탐지
pip3 install -e ".[intent]"    # 방문 의도 분류까지 (torch, transformers)
```

## FastAPI 서버에서 쓰기
```python
import miribom_ai

result = miribom_ai.run_daily()                 # 오늘 판정 (네이버 키 + models/ 필요)
result = miribom_ai.run_daily("2026-09-20")     # 과거 날짜 재현 (A-07)
result = miribom_ai.run_daily(demo=True)        # 키 없이 가짜 데이터
```
- 결과: `{"판정일", "생성 시각", "가짜 데이터", "장소": [{"장소", "단계", "이유", "급증", "예측", "밀집도"}, ...]}`
- 매일 06시 예약 실행(APScheduler 등), 알림 발송, 화면은 서버 쪽에서 함
- `save=False`를 주면 `data/daily/`에 JSON을 저장하지 않고 dict만 돌려줌
- 모델이 없으면 `miribom_ai.ModelMissing` 예외를 냄 (가짜 모델로 운영하지 않게)
- 환경변수: `NAVER_CLIENT_ID`, `NAVER_CLIENT_SECRET`(필수), `MIRIBOM_HOME`(선택, 이 레포 폴더 위치)

## 학습·시험 (레포 폴더에서)
```
python3 -m miribom_ai.surge.replay --fake --plot              # 급증 탐지 연습 (키 필요 없음)
python3 -m miribom_ai.surge.replay --csv 데이터랩.csv --plot   # 웹 CSV로 부캉이 재현
python3 -m miribom_ai.scale.train --demo                      # 규모 예측 학습 연습 (가짜 데이터)
python3 -m miribom_ai.scale.train                             # data/scale_table.csv로 실제 학습 → models/
python3 -m miribom_ai.scale.calibrate                         # 예측 범위 보정 계수 → models/scale_h*_meta.json
python3 -m miribom_ai.intent.train data/intent_labels.csv     # 방문 의도 분류 학습 → models/intent/
python3 -m miribom_ai.pipeline.run_daily --demo               # 하루 판정 전체 흐름 시험
```

## 규모 예측 실제 학습 순서
```
export TOUR_SERVICE_KEY=...        # 공공데이터포털 '한국관광공사_빅데이터_지역별 방문자수_GW' 인증키
export NAVER_CLIENT_ID=... NAVER_CLIENT_SECRET=...
python3 -m miribom_ai.scale.collect_visitors 2024-01-01 2026-10-20
python3 -m miribom_ai.scale.collect_search 2024-01-01 2026-10-20   # 검색어는 data/area_keywords.csv
python3 -m miribom_ai.scale.build_table
python3 -m miribom_ai.scale.train
```

## 규모 예측 구조 (2026-10-31 변경)
- 학습 자료: 장소 단위 표 `data/place_table.csv` (`python3 -m miribom_ai.scale.build_place_table`). 장소 18곳의 데이터랩 검색 지수 + 가까운 도시철도역 하차 인원(부산교통공사, data.go.kr 3057229)을 방문객 대리 지표로 씀. 구·군 표(`data/scale_table.csv`)는 `--table`로 계속 쓸 수 있음
- 경보 단계: 실측으로 학습한 LightGBM(요일·휴일·연휴·검색 급증 배수·가볼래 글 수) 예측으로 정함. D+1 WAPE 7.7% (여러 시점 평가, 요일·휴일 평균 7.3%보다 약간 나쁨, 전날 값 17.5%보다 좋음), 범위 적중 78%
- 단계 규칙(`alert/judge.py`, 기준 5명/㎡): 3단계 = 실측 모델 중앙값 밀집도 > 5 / 2단계 = 실측 모델 상위90 밀집도 > 5, 또는 최악 시나리오 밀집도 > 5 / 1단계 = 급증 탐지 1단계인데 위에 해당 없음
- 최악 시나리오: 평소 수준 모델 상위 90% × 최근 7일 최대 검색 급증 배수 ** `SURGE_ELASTICITY`(1.0, 비례 가정). 결과에 `최악`, 밀집도 `최악`, 5명/㎡를 넘으면 `최악 시나리오` 문장이 붙고 2단계가 됨 (`WORST_STAGE2`, 2026-11-17부터)
- 날씨(2026-12-02부터 운영 모델에 포함): 학습은 기상청 ASOS 부산 관측(`scale/collect_weather.py`, `train --weather`), 06·18시 판정은 기상청 단기예보 D+1~3 강수량·최고기온(`pipeline/weather.py`, 키 `KMA_SERVICE_KEY`, 없으면 Open-Meteo). 결과 JSON 맨 위 `날씨`에 예보값. 전체 오차 개선은 없고 비 오는 날만 줄어듦 (`docs/evaluation.md` 2-4)
- 예측 범위 보정(`scale/calibrate.py`, 재학습 없음): 검증 기간 잔차로 하위10·상위90을 e^±c배 넓힘(CQR). 계수는 `models/scale_h*_meta.json`의 `interval_cal`. 다시 학습하면 calibrate도 다시 실행
- 비례 가정을 3단계·예측 중앙값에 안 쓰는 이유: 장소 검색 1단계 판정일 다음 날 역 하차 인원은 거의 그대로였음(탄력성 추정 ≈ 0). 비례 가정을 쓰면 이런 날 오차가 2,000% 넘음 (`results/scale_metrics.csv`의 '1단계 판정일'). 그래서 최악 시나리오는 2단계(대비 준비)까지만 올림
- 한계: 역 하차 인원에는 출퇴근·환승객이 섞여 있어 방문 증가가 작게 보일 수 있음. 불꽃축제처럼 당일에 검색과 방문이 같이 뛰는 행사는 전날 자료로 못 맞힘(급증일 WAPE 약 55%). 부캉이 기간 중앙·부산역·초량 하차는 거의 변화 없음 → '하루 10만 명' 출처 확인 필요

## 평가
- 기준값 고정, 여러 시점 평가, 시점 고정 되돌려 보기 결과와 한계: `docs/evaluation.md`

### 신규 키워드 한계 (2026-12-01 수집 자료 기준)
- 행사 이름(불꽃축제 등)은 장소 검색이 행사 당일에야 같이 뛰어서 미리 연결하기 어려움
- 구글 뉴스 RSS는 검색어당 최대 100건이라 기사 많은 날은 잘림
- 뉴스 제목은 2026-12-01에 과거 날짜로 다시 모은 것. 다시 모으면 결과가 달라질 수 있음
- 북항 되돌려 보기 결과 (평소 기간에서 최근 3일 뺀 뒤): '상어'는 9/20 판정에서 발견, 9/21 확인(북항친수공원 47.4배, 신뢰도 높음) → 1단계. 9/22부터는 장소 검색이 단어보다 먼저 오른 상태라 '낮음'. '부캉이'는 9/22 발견, 9/23~25 확인했지만 상어로 이미 오른 장소 검색 때문에 '낮음' → 1단계 안 냄(이미 상어로 1단계). 오탐 후보(역대·유의·출산설 등)는 데이터랩 미수집이라 경보 없음. 설정값은 바꾸지 않음

## 학습 데이터 형식
- 규모 예측 `data/scale_table.csv`: date, area, visitors, search_index, holiday, (선택) intent_posts. 자세한 설명은 `scale/train.py` 맨 위
- 방문 의도 `data/intent_labels.csv`: post_id, text, label(1 가볼래 / 0 그냥 언급 / 빈칸 보류), place, created_at, labeler
- `places.csv`의 평소 방문객·병목 값은 지금 예시임 [팀 확인]

## 지킬 것
- API 키는 코드에 적지 않음 (환경변수)
- 설정값은 모두 시작값. 검증 기간 사례로 정하고 부캉이(2026.9.)는 평가에만 씀
- 부캉이 재현 때는 북항친수공원 검색어에 '부캉이', '북항 상어'를 넣지 않음. 그때는 등록 안 된 별칭이라 넣으면 미래 정보가 섞임
- 글 원문·작성자 정보, 데이터랩 원자료는 레포에 올리지 않음

## 라이선스
- 이 레포 코드: MIT (`LICENSE`)
- 사용 모델·라이브러리: KcELECTRA (MIT, github.com/Beomi/KcELECTRA), KoBERT (Apache-2.0, 비교용), LightGBM (MIT), scikit-learn·pandas·numpy (BSD)
- 데이터: 네이버 데이터랩·Threads 등 외부 자료는 각 서비스 약관을 따름
