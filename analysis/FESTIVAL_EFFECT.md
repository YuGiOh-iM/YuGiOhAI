# 축제 매출 효과 계산 (공식 모델)

`festival_effect.py`는 축제 80회차의 매출 효과를 계산한 코드입니다. 2026-12-23 공식 결과(YGO-EXP-11)를 만든 코드에서 입력 경로와 실행 옵션만 정리했고, 계산식은 그대로입니다.

- **공식 모델:** Ridge. 축제 시작 365일 전 ~ 8일 전으로 학습
- **확인용 모델:** LightGBM. 학습 기간은 같고, 효과 방향이 다르면 "판단 보류"(코드 값은 `효과 불분명`)
- **기준 문서:** 노션 분석계획서 「검증 기준」, 모델링 계획서 「최종 모델 구성」

## 1. 준비

[uv](https://docs.astral.sh/uv/)만 있으면 됩니다. Python 3.12와 패키지 버전은 스크립트 첫머리에 적혀 있어 `uv run`이 알아서 맞춥니다.

입력 파일은 저장소에 없습니다. 팀 드라이브에서 받아 아래 위치에 두세요(`data/`는 커밋되지 않습니다). 다른 곳에 있으면 옵션으로 경로를 줍니다.

| 옵션 | 기본 위치 | 받는 곳 |
|---|---|---|
| `--panel` | `data/processed/train_panel/train_panel_10cities_dong_day.csv` | `최종학습데이터_train_panel_10cities_20261222.zip` |
| `--festivals` | `data/processed/unified_master/master_festivals.csv` | `외부데이터_통합마스터_20261222.zip` |
| `--flags` | `data/processed/unified_master/master_festival_flags_by_dong_day.csv` | 위와 같은 zip |
| `--neighbors` | `data/external/boundary/admdong_neighbors.json` | `행정동_경계_매핑_패키지` 폴더 |
| `--surge` | `data/external/매출급변_동_기간.csv` | 같은 이름의 파일 |
| `--overlap` | `data/external/축제_80회차_겹침표.csv` | 같은 이름의 파일. `robust` 단계에서만 씀 |

## 2. 공식 결과 다시 만들기

저장소 폴더에서 순서대로 실행합니다. 결과 폴더는 꼭 `data/` 아래로 두세요. JSON과 로그는 `.gitignore`가 따로 막지 않습니다.

```bash
uv run analysis/festival_effect.py placebo data/results/effect
uv run analysis/festival_effect.py choose  data/results/effect
uv run analysis/festival_effect.py actual  data/results/effect
uv run analysis/festival_effect.py average data/results/effect
```

- `placebo`는 12스레드 PC에서 약 2시간 걸렸습니다. 멈췄다 다시 돌리면 이어서 계산합니다.
- `choose`는 가짜 축제 점수로만 모델을 고릅니다. 그 전에는 `actual`이 실행되지 않습니다.
- 인접 동, 전후 비교, 흔들림 확인 단계는 스크립트 첫머리의 설명을 보세요.

맞게 돌았는지는 아래 값으로 확인합니다.

| 항목 | 값 |
|---|---|
| 가짜 축제 90% 폭 (79회차 평균) | Ridge 0.248 · MLP 0.257 · LightGBM 0.257 · 이중차분 0.306 |
| 주말 단발형 68회차 평균 | +6.0% (90% 구간 +2.0 ~ +9.9%) |
| 회차별 판정 | 매출 증가 16 · 매출 감소 1 · 판단 보류 62 · 검증 부족 1 (코드 출력은 `증가` · `감소` · `효과 불분명` · `검증 부족`) |

## 3. 다른 매출 열로 가짜 축제 비교하기

시간대별 매출처럼 학습 패널에 없는 열은 `--target-file`로 줍니다. `date`, `admi_cty_no`, 매출 열이 있는 CSV면 됩니다. 비교 동, 학습 기간, 입력, 점수 계산은 공식 분석과 같습니다.

```bash
uv run analysis/festival_effect.py placebo data/results/hourly --models ridge --target-file data/processed/hourly/card_hourly_10cities_dong_day.csv --target off_eve_17_23
uv run analysis/festival_effect.py score   data/results/hourly --models ridge --target-file data/processed/hourly/card_hourly_10cities_dong_day.csv --target off_eve_17_23
```

1. 먼저 `--target off_all_sum`으로 돌려 Ridge가 **폭 0.248 · 편향 크기 0.0074 · WAPE 0.070**인지 봅니다. 다르면 입력이 다른 것입니다.
2. 그다음 비교할 열을 하나씩 바꿔 돌립니다. 한 폴더에 여러 열을 넣어도 됩니다.
3. `score`는 가짜 축제만 읽습니다. 실제 축제의 효과는 나오지 않습니다.

- `--models ridge`는 공식 모델만 계산해 시간을 줄입니다.
- 시험할 때는 `--events 용인-용인사이버과학축제-2025`처럼 한 건만 돌립니다. 이 회차가 가짜 축제 수(153개)가 가장 적습니다.

## 4. 결과 파일

| 파일 | 내용 |
|---|---|
| `placebo_<열>/<event_id>.csv` | 가짜 축제마다 실제 · 예측 합계와 오차 |
| `choice.json` | 고른 모델과 점수 |
| `effects_<열>.csv` | 회차별 효과, 90% 구간, 판정 |
| `average_same_city_<열>.csv` | 묶음별 평균 |
| `stamp_<열>.json` | 입력 · 코드 해시와 패키지 버전 |

매출액(원)이 들어 있으므로 **결과 파일은 커밋하지 않습니다.** 입력이나 계산식이 다른 결과를 같은 폴더에 섞으면 `stamp`를 비교해 멈춥니다.

## 5. 테스트

```bash
uv run tests/test_festival_effect.py
```

가상 자료에 30% 효과를 심어 되찾는지 봅니다. 카드 데이터는 필요 없고 1분쯤 걸립니다. 공식 계산식을 바꾸면 실패합니다. 일부러 바꿨다면 공식 결과도 다시 계산해야 합니다.
