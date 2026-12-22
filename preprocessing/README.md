# preprocessing — 데이터 수집 · 전처리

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

- 생성 파일 (`data/processed/unified_master/`, 커밋 금지):
  - `master_external_dong_day.csv`: **408,800행** (292동 × 1,400일, 날씨·특보·축제500m/동일시·시경계인접동·스포츠/콘서트·`is_clean_control_day`·`is_clean_control_fest_only`·`has_card_data`·`has_events_data`)
  - `master_festivals.csv`: **101건** (축제 + 결산 63건 + 실제 폴리곤 500m/인접 동 + 날씨·스포츠/콘서트 중첩 요약)
  - `master_festival_flags_by_dong_day.csv`: **6,410행** (실제 폴리곤 500m `same` + 동일 시 `nb` + 시 경계 포함 `nb_all` 플래그)
  - `master_weather_city_day.csv`: **16,800행** (12개 시 × 1,400일 보완 날씨 결측 0%, `min <= avg <= max` 100% 보장 + 기상특보)
- 크로스체크 반영 보정 내역:
  - 기존 8방향 근사 500m를 실제 폴리곤 경계 거리로 보정(39건)하고, 장기 축제 4건(부천국제판타스틱영화제 2022~2024 · 이천 설봉산별빛축제 2025) 공식 행사장 좌표 보완
  - 축제 날짜 오타 2건 교정 (`안양충훈벚꽃축제 2025` `4/5~4/6`, `화성 정조효문화제 2023` `10/7~10/8`)
  - 기온 순서 역전 6건 보정 (`ta_avg_f`가 실측 `[min, max]` 밖인 경우 실측 중간값 적용, `ta_avg_order_fixed=1` 표시)
  - `is_clean_control_day`에 시 경계 포함 축제/장기축제 인접 동(`fest_nb_all`, `long_fest_nb_all`)과 동일 동 스포츠·콘서트 제외 반영, 과천·이천 미수집 구분용 `has_events_data` 추가

---

## fetch_weather.py · fetch_weather_warnings.py

기상청 [API허브](https://apihub.kma.go.kr)에서 12개 시의 일별 날씨와 기상특보(2022-01-01 ~ 2025-10-31)를 받아, `build_unified_master.py`의 `--weather-dir`에 넣을 CSV를 만듭니다.

**이미 받은 파일은 팀 드라이브 [07_추가확보데이터 > 날씨 데이터](https://drive.google.com/drive/folders/1HmtFeSgIlGlZa8NXoP6_AVtjRSuU9yAi)에 있습니다(팀원만 열람).** 그대로 쓰려면 내려받아 `data/external/weather/`에 두면 되고, 다시 받을 때만 아래를 실행합니다.

```bash
pip install pandas
cp .env.example .env    # KMA_API_KEY에 API허브 인증키 입력
python preprocessing/fetch_weather.py --out data/external/weather
python preprocessing/fetch_weather_warnings.py --out data/external/weather
```

API 응답 원문은 `<out>/raw`, `<out>/raw_warning`에 남고, 다시 실행하면 이미 받은 것은 건너뜁니다. 받지 못한 달이 있으면 결측으로 두고 종료 코드 1로 끝납니다. 결과 파일은 커밋하지 않습니다.

| 파일 | 내용 |
|---|---|
| `weather_daily.csv` | 날짜 × 시 일별 날씨 (16,800행) |
| `weather_missing.csv` | 시별 원래 결측률(%)과 비 온 날(1mm 이상) 수 |
| `weather_stations.csv` | 시별로 쓴 관측소 번호 · 종류 · 위치 |
| `weather_warning_daily.csv` | 날짜 × 시 특보 표시 (16,800행) |
| `weather_warning_events.csv` | 특보 발표 · 해제 기록 (4,573건) |

`weather_daily.csv`의 열

| 열 | 설명 |
|---|---|
| `stn`, `src` | 관측소 번호, 종류(ASOS 종관 / AWS 방재) |
| `ta_avg`, `ta_max`, `ta_min`, `rn_day` | 원래 값. 일평균 · 최고 · 최저기온(℃), 일강수량(mm). 결측은 빈칸 |
| `*_f` | 결측을 같은 날 가장 가까운 관측소 값으로 채운 값. **모델에는 이 열을 씁니다** |
| `*_from` | 채울 때 값을 가져온 시. 빈칸이면 원래 값 |

`weather_warning_daily.csv`는 폭염 · 한파 · 호우 · 대설 · 강풍 · 건조 · 태풍마다 그날 가장 높은 단계를 적습니다(0 없음, 2 주의보, 3 경보). `특보_아무거나`는 하나라도 있으면 1입니다.

처리 규칙과 주의점

- 강수의 AWS `null`과 ASOS `-9.0`은 비가 오지 않은 것(0)으로, AWS `x`와 기온의 ASOS `-9.0`은 결측으로 봅니다.
- 원래 결측이 많은 곳은 안양(강수 14.2%)과 용인(강수 11.5%)입니다. 채운 칸은 평균기온 397개, 강수 769개입니다.
- 평균기온만 이웃 값으로 채운 날은 `ta_avg_f`가 최저 · 최고기온 범위를 벗어날 수 있습니다. `build_unified_master.py`가 보정합니다.
- 예비특보는 효력이 없어 뺐습니다. 특보 단계 · 명령 코드는 기상청 관례대로 해석했고 공식 코드표와 대조하지는 않았습니다.
