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
