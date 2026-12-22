# preprocessing — 카드 데이터 전처리

## aggregate_monthly.py

경기도 카드소비 월별 zip을 **월 × 행정동 × 업종 × 연령 × 성별**로 집계해 월마다 parquet 하나로 저장합니다. 12/21 탐색 분석(EDA)에 쓴 집계입니다.

```
pip install polars
python preprocessing/aggregate_monthly.py --out data/processed/monthly 카드소비_zip_폴더/*.zip
```

- zip 파일 이름은 `202412.zip`처럼 연월 6자리로 끝나야 합니다.
- 읽지 못한 시는 결과에서 빠지고, 오류를 출력한 뒤 종료 코드 1로 끝납니다. 처음 받은 2024년 10월 zip은 용인 파일이 손상돼 여기에 걸립니다.
- 날짜와 시간대는 남지 않습니다. 축제 효과 분석에 쓰는 일별 집계는 이 스크립트로 만들 수 없습니다.
- 결과 파일은 커밋하지 않습니다.

---

## build_admdong_boundaries.py

`vuski/admdongkor` `HangJeongDong_ver20240401.geojson`에서 경기도 12개 시(메인 9개 시 + 부천 · 과천 · 이천) **292개 행정동 경계 · 인접 동 사전 · FE 지도용 경량 GeoJSON**을 생성합니다.

```bash
# 자동 다운로드 후 생성
python preprocessing/build_admdong_boundaries.py --out data/external/boundary

# 로컬 GeoJSON 파일 사용 시
python preprocessing/build_admdong_boundaries.py --geojson path/to/HangJeongDong_ver20240401.geojson --out data/external/boundary
```

- 카드 데이터 46개월 전 기간(부천 3개 구 37개 동 포함)과 **292/292개 동 100% 1:1 일치** (`ver20251001` 미매칭 3개 동: 안양 박달1·2동, 용인 유림동 해결)
- 생성 파일 (커밋 금지): `admdong_12cities_master.csv/.json`, `admdong_neighbors.json`, `gyeonggi_10cities_full/fe.geojson` (271동, FE 341KB), `gyeonggi_12cities_full/fe.geojson` (292동, FE 381KB)

---

## map_festival_to_dongs.py

`admdongkor ver20240401` 실제 행정동 폴리곤 경계(12개 시 292개 동 100% 일치)를 기준으로, 축제 좌표 `(lat, lon)`에서 **500m 반경 내 행정동(`same`)**과 **동일 시 · 12개 시 인접 동(`nb`)**을 계산합니다. 외부 GIS 라이브러리 없이 표준 Python만으로 동작합니다.

```bash
# 단일 좌표 테스트 (예: 수원 화성행궁)
python preprocessing/map_festival_to_dongs.py --boundary-dir data/external/boundary --lat 37.2820 --lon 127.0148 --radius 500

# 축제 CSV 일괄 매핑
python preprocessing/map_festival_to_dongs.py --boundary-dir data/external/boundary --input data/external/festivals/festivals_2022_2025.csv --output data/processed/festivals_mapped.csv --radius 500
```

---

## build_unified_master.py

드라이브(`07_추가확보데이터`)의 **날씨 · 기상특보 · 지역축제/결산 · 스포츠/콘서트 · 행정동 경계**를 하나로 통합해, 카드 매출 일별 집계에 `(date, admi_cty_no)`로 1회 `LEFT JOIN`할 수 있는 마스터 테이블을 생성합니다.

```bash
python preprocessing/build_unified_master.py \
  --weather-dir data/external/weather \
  --festivals-dir data/external/festivals \
  --events-dir data/external/events \
  --boundary-dir data/external/boundary \
  --out data/processed/unified_master
```

- 생성 파일 (`data/processed/unified_master/`, 커밋 금지, **기본 10개 시 = 메인 9개 시 + 부천, 271개 동**; 과천·이천은 2025년 10개월만 존재 & 스포츠/콘서트 미수집으로 기본 제외, 필요 시 `--include-partial-25`로 포함 가능):
  - `master_external_dong_day.csv`: **379,400행** (271동 × 1,400일, 날씨·특보·축제500m/동일시·시경계인접동·스포츠/콘서트·`is_clean_control_day`·`is_clean_control_fest_only`·`has_card_data`·`has_events_data`)
  - `master_festivals.csv`: **10개 시 축제** (결산 + 실제 폴리곤 500m/인접 동 + 날씨·스포츠/콘서트 중첩 요약)
  - `master_festival_flags_by_dong_day.csv`: 실제 폴리곤 500m `same` + 동일 시 `nb` + 시 경계 포함 `nb_all` 플래그
  - `master_weather_city_day.csv`: **14,000행** (10개 시 × 1,400일 보완 날씨 결측 0%, `min <= avg <= max` 100% 보장 + 기상특보)
- 크로스체크 반영 보정 내역:
  - 기존 8방향 근사 500m를 실제 폴리곤 경계 거리로 보정(39건)하고, 장기 축제 4건(부천국제판타스틱영화제 2022~2024 · 이천 설봉산별빛축제 2025) 공식 행사장 좌표 보완
  - 축제 날짜 오타 2건 교정 (`안양충훈벚꽃축제 2025` `4/5~4/6`, `화성 정조효문화제 2023` `10/7~10/8`)
  - 기온 순서 역전 6건 보정 (`ta_avg_f`가 실측 `[min, max]` 밖인 경우 실측 중간값 적용, `ta_avg_order_fixed=1` 표시)
  - `is_clean_control_day`에 시 경계 포함 축제/장기축제 인접 동(`fest_nb_all`, `long_fest_nb_all`)과 동일 동 스포츠·콘서트 제외 반영, 과천·이천 미수집 구분용 `has_events_data` 추가

---

## build_train_panel.py

10개 시(메인 9개 시 46개월 + 부천 36개월) 원천 카드 데이터(`경기도_카드소비데이터.zip`)를 일별로 스트리밍 집계하고, 10개 시 외부 통합 마스터(`379,400행`) 및 공휴일·연휴·2025 소비쿠폰 변수를 결합해 **최종 모델 학습용 데이터셋**을 생성합니다.

```bash
python preprocessing/build_train_panel.py \
  --card-zip 경기도_카드소비데이터.zip \
  --override-zip 202410=data/raw/202410_fixed.zip \
  --master-dir data/processed/unified_master \
  --out data/processed/train_panel \
  --workers 6
```

- 외부 라이브러리 없이 표준 Python 병렬 처리(`multiprocessing`)로 동작합니다.
- 생성 파일 (`data/processed/train_panel/`, 커밋 금지):
  - `train_panel_10cities_dong_day.csv`: **379,400행** (271동 × 1,400일, 외부 마스터 + 공휴일/소비쿠폰 + 전체/오프라인/9개 대분류 매출·건수)
  - `card_daily_10cities_by_cat.csv`: 일 × 행정동 × 대분류 Long 테이블
  - `festival_detail_demo_hour.csv`: 96개 축제(±7일) 행사 동 한정 시간대 × 성별 × 연령 상세 집계 (FE 상세화면용)
  - `TRAIN_PANEL_QA.md`: 결측 · 용인 2024.10 복구 · 2024.12 CP949 검증 리포트
- **오프라인 대면 업종(`amt_offline`, `cnt_offline`)**: `미디어/통신`, `공공/기업/단체` 대분류 및 `제조/도매`, `방문판매`, `무점포서비스` 중분류 제외.

---

## join_localpay_panel.py

`지역화폐_혜택_날짜표_합본.csv`를 최종 학습 패널(`train_panel_10cities_dong_day.csv`)에 `(date, city_nm)` 기준으로 `LEFT JOIN`합니다.

```bash
python preprocessing/join_localpay_panel.py \
  --panel data/processed/train_panel/train_panel_10cities_dong_day.csv \
  --localpay data/external/지역화폐_혜택_날짜표_합본.csv \
  --out data/processed/train_panel/train_panel_10cities_dong_day.csv
```

- 추가 컬럼 5개 (`73열 → 78열`): `incentive_pct`, `charge_limit_manwon`, `cashback_pct`, `localpay_grade`, `mourning`
- 미확인 기간은 `0`으로 채우지 않고 빈칸(`""`)으로 유지합니다.

---

## build_population_admdong.py

행정안전부 주민등록 인구통계(`20241231.csv`, `20251031.csv`, 공공데이터포털)에서 10개 시 **271개 행정동별 총인구 · 성별 · 10세 단위 연령대 · 2030/60+ 비중 · 평균연령**을 정제합니다.

```bash
python preprocessing/build_population_admdong.py \
  --pop-202412 data/raw/pop/20241231.csv \
  --pop-202510 data/raw/pop/20251031.csv \
  --boundary-dir data/external/boundary \
  --out data/processed/population
```

- `20241231.csv`: **271/271개 동 100% 1:1 일치** (`총인구 6,461,561명`)
- `20251031.csv`: 2025년 행정동 개편 3개 동(안양 박달1·2동, 용인 유림동)을 카드 기준 2024.04 코드로 매핑·합산해 **271/271개 동 100% 일치** (`총인구 6,479,544명`)

---

## build_naver_search.py

[네이버 데이터랩 검색어트렌드](https://datalab.naver.com/keyword/trendSearch.naver) 화면에서 내려받은 엑셀을 합쳐, 축제 35개 이름의 일별 검색량을 **96회차(event_id)**에 연결합니다. `pandas`와 `openpyxl`이 필요합니다.

```bash
python preprocessing/build_naver_search.py \
  --xlsx-dir data/raw/naver_datalab \
  --festivals data/processed/master_festivals.csv \
  --out data/processed/naver_search
```

- 엑셀 받는 조건: 일간, 2022-01-01 ~ 2025-10-31, 기기·성별·연령 전체. 데이터랩 값은 파일마다 최댓값이 100인 상대값이라, 모든 파일의 주제어 1번에 `수원화성문화제`를 넣어 눈금을 맞춤
- 생성 파일 (커밋 금지): `naver_search_daily.csv` (49,000행), `naver_search_event_daily.csv` (축제 앞뒤 60일, 11,747행), `naver_search_event_summary.csv` (96행), `naver_file_check.csv` (파일별 점검표)
- **누수 주의**: 모델 입력으로는 축제 시작 전 값(`search_base_mean`, `search_pre28_mean`, `search_pre7_*`)만 사용. `search_fest_*`와 `search_peak_date`는 결과 해석용
- 부천세계비보이대회 2024는 앞뒤 60일 검색량이 전부 0이라 빈칸 처리 (연결 95/96회차)

---

## build_air_quality_daily.py

에어코리아 최종확정 측정자료(`2022.zip` ~ `2025.zip`)에서 10개 시 일별 미세먼지(**PM10 · PM2.5**)를 병렬 집계해 `(date, city)` 기준 **14,000행** 테이블을 생성합니다.

```bash
python preprocessing/build_air_quality_daily.py \
  --zip-2022 data/raw/air/2022.zip \
  --zip-2023 data/raw/air/2023.zip \
  --zip-2024 data/raw/air/2024.zip \
  --zip-2025 data/raw/air/2025.zip \
  --out data/processed/air_quality \
  --workers 6
```

- `도시대기` 측정망 우선 집계, 14,000행 전수 **원본 결측 0건 (100% 실측)**
- 환경부 예보 등급 플래그(`pm10_bad >= 81`, `pm10_very_bad >= 151`, `pm25_bad >= 36`, `pm25_very_bad >= 76`, `air_bad_any`) 포함

---

## build_market_flags.py

공공데이터포털 [전국전통시장표준데이터](https://www.data.go.kr/data/15012894/standard.do)에서 10개 시 전통시장을 골라 행정동 코드(`admi_cty_no`)를 붙이고, 271개 동별 시장 수와 축제 회차별 주변 시장 여부를 계산합니다. 온누리상품권 환급처럼 전통시장에서만 열리는 행사가 어느 동에 걸리는지 구분할 때 씁니다.

```bash
python preprocessing/build_market_flags.py \
  --market data/raw/market/전국전통시장표준데이터.csv \
  --boundary-dir data/external/boundary \
  --festivals data/processed/master_festivals.csv \
  --out data/processed/market
```

- 생성 파일 (커밋 금지): `traditional_markets_10cities.csv` (71곳), `market_by_dong.csv` (271동, 시장 있는 동 60개), `festival_market_flags.csv` (96회차, 500m 동에 시장이 있는 회차 36개)
- 경계 밖에 찍힌 좌표는 1km 안 가장 가까운 동으로 붙이고 `boundary_gap_m`에 거리를 남김 (궁평항 1곳, 25m)
- 2026-11-09 기준 목록이라 그 전에 문 닫은 시장은 빠져 있을 수 있고, 온누리상품권 사용 여부는 원본이 비어 있어 알 수 없음
