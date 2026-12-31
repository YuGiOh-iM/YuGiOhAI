# YuGiOhAI — 축제가 없었다면? (AI)

경기도 지역축제의 실제 카드 매출을 "축제가 없었다면 나왔을 매출"과 비교해 순증을 추정하는 서비스입니다.
iM Digital Banker Academy 유희왕 팀 프로젝트이며 기간은 2026-12-21 ~ 2027-01-04입니다. 전체 소개는 [조직 첫 화면](https://github.com/YuGiOh-iM)에 있습니다.

이 저장소는 **데이터 집계, 매출 예측, 검증, 결과 JSON**을 맡습니다.

**서비스**: https://yugiohfe.vercel.app · API는 https://yugiohbe.vercel.app/docs (Swagger)

> 상태 (2026-12-30): 분석을 마쳤습니다. 12월 28일에 주 모델을 Adaptive Ridge로 바꿔 전체 매출과 음식업을 다시 계산했고, 후기 키워드와 모델 비교 점수까지 서비스에 반영했습니다. 지금은 보고서와 발표를 준비하고 있습니다.

## 결과

축제 80건 가운데 79건을 계산했습니다. 1건(안산국제거리극축제 2022)은 학습일이 모자라 `검증 부족`입니다.

| 매출 | 매출 증가 | 매출 감소 | 판단 보류 |
|---|---:|---:|---:|
| 전체 매출 (축제의 판정) | 17건 | 0건 | 62건 |
| 음식업 (보조 지표) | 27건 | 1건 | 51건 |

- 주말 단발형 68건의 평균은 **+5.7%**입니다(90% 구간 +1.7 ~ +10.0%).
- 축제 직전 7일과 비교하는 방법은 효과를 보통 7.4%p 크게 봤습니다(중앙값). 비교 방식에 따라 달라집니다.
- "판단 보류"는 효과가 없다는 뜻이 아닙니다. 평소의 매출 변동과 구분되지 않는다는 뜻입니다. 코드와 결과 JSON의 상태 값은 `효과 불분명`입니다.

## 분석 범위

- 10개 시: 광명 · 부천 · 수원 · 시흥 · 안산 · 안양 · 용인 · 포천 · 하남 · 화성
- 기간: 2022-01-01 ~ 2025-10-31 (부천은 2024-12-31까지)
- 분석 단위: 축제 × 개최 행정동. 같은 축제도 열린 해마다 1건으로 셉니다.
- 대상: 개최 기간 10일 이하 축제 80건. 11일 이상인 장기 축제 16건은 배경 변수로만 씁니다.

## 데이터

| 데이터 | 상태 | 쓰는 곳 |
|---|---|---|
| 경기도 카드 매출 (일 × 행정동 × 업종 대분류) | 집계 완료 | 예측 대상, 비교 동 매출 |
| 공휴일 · 연휴 · 소비쿠폰 | 연결 완료 | 모델 입력 |
| 축제 일정 · 장소 | 확정: 10개 시 분석 대상 80건 + 장기 16건 ([festivals/](festivals/) 목록은 과천 · 이천을 포함해 101건) | 분석 대상 확정 |
| 행정동 경계 | 연결 완료 (10개 시 271개 동) | 개최 동 · 인접 동 판정, 지도 |
| 기온 · 강수 · 기상특보 | 수집 · 연결 완료 (수집 스크립트는 저장소에 없음) | 기온 · 강수는 모델 입력, 특보는 겹침 표시 |
| 경기 · 콘서트 | 연결 완료 ([events/](events/)) | 겹침 표시 |
| 지역화폐 혜택률 | 연결 완료, 25%는 확인하지 못해 빈칸 | 겹침 표시. 모델에 넣어도 나아지지 않아 입력에서 뺌 ([실험](analysis/EXP_LOCALPAY_REPORT.md)) |
| 축제 예산 · 결산 | 분석 대상 80건 중 50건 연결 (지방재정365, 3억 원 이상만 공시) | 서비스의 결산 비교 |
| 축제 후기 | 직접 다녀온 후기 892건, 축제 79건. 글은 저장소에 없음 | 좋았던 점 · 아쉬웠던 점 집계 |

그 밖에 인구, 미세먼지, 전통시장, 네이버 검색량도 정리했습니다. 파일별 설명은 [preprocessing/README.md](preprocessing/README.md)에 있습니다.

## 폴더

| 폴더 | 내용 |
|---|---|
| [`festivals/`](festivals/) | 축제 목록과 출처 |
| [`events/`](events/) | 경기 · 콘서트 일정, 대형 매장 · 교통 개통 목록 |
| [`preprocessing/`](preprocessing/) | 카드 매출 집계, 외부 데이터 결합, 학습 테이블 생성 |
| [`analysis/`](analysis/) | 주 모델, 후기 키워드 모델, 탐색 분석, 비교 실험. 아래 「모델과 실험」 참고 |
| [`tests/`](tests/) | 가상 자료로 돌리는 테스트 |

## 학습 테이블 만드는 순서

1. `build_admdong_boundaries.py`: 행정동 경계와 인접 동
2. `build_unified_master.py`: 날씨 · 축제 · 경기 · 콘서트를 날짜 × 동으로 통합
3. `build_train_panel.py`: 카드 매출을 일별로 집계해 결합
4. `join_localpay_panel.py`: 지역화폐 혜택률 결합

모두 `preprocessing/`에 있습니다. 결과는 271개 동 × 1,400일, 379,400행 × 78열입니다. 실행 명령은 [preprocessing/README.md](preprocessing/README.md)를 보세요. 입력 데이터는 저장소에 없고 팀 드라이브에서 받습니다.

## 분석 방법

1. 개최 동의 축제 앞뒤 매출(최대 365일씩, 시작 7일 전 ~ 종료 7일 뒤는 제외)과 같은 날 다른 시의 축제 없는 동 매출, 요일 · 공휴일 · 날씨 · 소비쿠폰으로 축제 기간의 평소 매출을 예측합니다.
2. 축제가 없던 다른 시의 비교 동 전체(공간 위약)와 같은 동의 다른 날짜 최대 30개(시간 위약)를 가짜 축제로 삼아 같은 계산을 합니다. 공간 위약의 평균으로 편향을 빼고, 둘 중 넓은 쪽으로 90% 구간을 만듭니다.
3. 매출 증가와 매출 감소를 모두 보므로 효과가 없어도 최대 약 8건(축제 수 × 0.10)은 우연히 나올 수 있습니다. 다중 비교 보정은 하지 않고 이 수를 함께 표시합니다.

축제 기간 개최 동의 유동인구 · 교통량은 축제 결과가 입력으로 새므로 모델에 넣지 않습니다.

## 모델과 실험

- **주 모델:** [Adaptive Ridge](analysis/RIDGE_ADAPTIVE_PREPOST.md) (12월 28일부터). 처음 결과를 본 뒤에 만든 모델이라, 만들 때 쓰지 않은 [새 주말 78개](analysis/EXP_FRESH_WEEKEND_VALIDATION.md)에서 미리 정한 조건을 통과하는지 확인하고 바꿨습니다.
- **확인용:** LightGBM. 주 모델과 효과 방향이 다르면 판단 보류(`효과 불분명`)로 둡니다.

축제 79건의 날짜로 만든 가짜 축제에서 잰 오차입니다. 모두 작을수록 좋습니다.

| 모델 | 90% 폭 | 편향 크기 | WAPE |
|---|---:|---:|---:|
| **Adaptive Ridge (주 모델)** | **0.205** | **0.004** | **5.9%** |
| [Chronos-3](analysis/CHRONOS_3.md), 비슷한 동 30곳 | 0.211 | 0.013 | 6.3% |
| [Chronos-2](analysis/CHRONOS_79.md), 비슷한 동 10곳 | 0.240 | 0.009 | 7.0% |
| [처음 쓰던 Ridge](analysis/FESTIVAL_EFFECT.md) | 0.248 | 0.007 | 7.0% |
| 단순 이중차분 | 0.306 | - | - |

모델마다 배운 기간이 다릅니다. Chronos와 처음 쓰던 Ridge는 축제 전 자료만 봅니다.

| 주제 | 문서 |
|---|---|
| 주 모델을 만든 과정 | [축제 전 자료만 쓴 Ridge](analysis/EXP_RIDGE_PRE_ABLATION_REPORT.md) · [앞뒤 1년 Ridge](analysis/EXP_RIDGE_PREPOST_ABLATION_REPORT.md) · [판정 비교](analysis/EXP_PR26_ACTUAL_GAP29_REPORT.md) · [음식업과 결제 건수](analysis/EXP_PR26_MULTITARGET_REPORT.md) · [개선 Ridge](analysis/FESTIVAL_EFFECT_IMPROVED.md) |
| 입력을 더해 본 실험 | [지역화폐](analysis/EXP_LOCALPAY_REPORT.md) · [월급날 · 콘서트 · 할인 행사 등](analysis/RIDGE_EXTRA_FEATURES.md) |
| Chronos 비교 | [대표 5건](analysis/CHRONOS_ZERO_SHOT.md) · [79건](analysis/CHRONOS_79.md) · [파인튜닝](analysis/CHRONOS_LORA.md) · [입력 바꾸기](analysis/CHRONOS_EXTRA_INPUTS.md) · [Chronos-3](analysis/CHRONOS_3.md) |
| 다른 방법과 해석 (참고) | [합성통제](analysis/synthetic_control/README.md) · [소비구성 변화](analysis/consumption_mix/README.md) · [외부요인과 함께 볼 때의 차이](analysis/synergy/SYNERGY_EXPERIMENT_REPORT.md) |
| 시간대별 매출 | [예비 비교](analysis/HOURLY_PLACEBO_PRELIM_REPORT.md) · [80건 검증](analysis/HOURLY_PLACEBO_ALL80_REPORT.md) · [오차 줄이기](analysis/HOURLY_ABLATION_ALL80_REPORT.md) |
| 후기 키워드 | [KoELECTRA 모델과 실행 방법](analysis/FESTIVAL_REVIEWS.md) |
| 탐색 분석 | [EDA 결과 요약](analysis/EDA_Q1_Q5_REPORT.md) |

실험마다의 점수와 채택 여부는 노션 [실험 기록](https://app.notion.com/p/43d248efae2081e49084c8922507f621)에 있습니다.

## 판정 상태

| 상태 | 조건 |
|---|---|
| `공개` | 90% 구간이 0을 포함하지 않고 같은 방향의 p가 0.05 이하 (화면 이름은 매출 증가 또는 매출 감소) |
| `효과 불분명` | `공개` 조건에 들지 못하거나 확인용 모델과 방향이 다름 (화면 이름은 판단 보류) |
| `검증 부족` | 학습일 120일 미만, 시간 위약 20개 미만, 공간 위약 30개 미만, 입력 결측 |
| `장기 행사` | 개최 기간 10일 초과. 목록에만 표시 |

## 내보내는 파일

서버는 모델을 돌리지 않고, 여기서 계산한 JSON을 [YuGiOhBE](https://github.com/YuGiOh-iM/YuGiOhBE)가 DB에 넣습니다. JSON은 저장소에 올리지 않고 팀 드라이브로 전달합니다. 형식은 YuGiOhBE의 [`app/schemas.py`](https://github.com/YuGiOh-iM/YuGiOhBE/blob/main/app/schemas.py)와 `sample/`에 있습니다.

| 파일 | 내용 |
|---|---|
| `summary.json` | 첫 화면 문구, 판정별 건수, 전후 비교와의 차이, 모델 버전 |
| `festivals.json` | 축제 목록: 일정, 장소, 결산, 판정 |
| `festival_<event_id>.json` | 업종별(전체 · 음식) 순증률과 구간, 일별 실제 · 예측 매출 비율, 업종 · 시간대 · 연령 · 성별 구성, 인접 동 변화, 겹친 일, 후기 집계 |
| `festival_types.json` | 축제 유형별 평균 |
| `models.json` | 모델별 가짜 축제 오차 (선택) |

- 비율은 소수로 씁니다(`0.05` = 5%).
- 서비스가 로그인 없이 열리므로 카드 매출액(원)과 순증액은 넣지 않습니다.
- 지금 서비스에 든 결과의 모델 버전은 `adaptive-cbbf2962-2026-12-28`입니다.

## 작업 방식

1. `main`에서 브랜치를 딴다: `feat/기능`, `fix/버그`, `docs/문서`
2. PR 제목은 말머리로 시작한다: `feat: 무엇을 했는지` (feat · fix · docs · refactor · test · chore). 없으면 병합이 막힌다.
3. PR을 올리고 제목 검사를 통과하면 병합한다. `main`에 직접 push하지 않는다.
4. 병합하면 작업 브랜치는 자동으로 지워진다.

자세한 규칙: [팀 컨벤션](https://github.com/YuGiOh-iM/.github/blob/main/CONTRIBUTING.md)

## 주의

- 원본 카드 데이터와 집계 파일은 **절대 커밋하지 않는다.** `.gitignore`가 막지만 `git status`로 한 번 더 본다.
- API 키 · 비밀번호는 `.env`에만 둔다. `.env.example`에 이름만 적는다.
