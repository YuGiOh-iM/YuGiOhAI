# 앞뒤 ±365일 Adaptive Ridge + 2단계 Huber IRLS 모델

`ridge_adaptive_prepost.py`는 공식 Ridge(`analysis/festival_effect.py`)와 개선 Ridge(`analysis/festival_effect_improved.py`, `YGO-EXP-12`)의 오차 폭을 추가로 줄이기 위해 설계한 **단일 모델(앙상블 없음)**입니다.

> **홀드아웃 원칙:** 새 주말 78개(79회차와 8일 이상 떨어진 2023~2025년 주말)는 모델 설계·선택에 전혀 사용하지 않았으며, 기존 79회차 공간 위약 점수만 보고 설정을 고정했습니다.

## 1. 공식 Ridge · 개선 Ridge(`EXP-12`)와 다른 점

비교 동 필터(다른 시 · 급변 동 제외 · `SURGE_LABEL_ONLY`)와 79회차 공간 위약 평가 지표(`width90`, `|bias|`, `WAPE`)는 [`festival_effect.py`](festival_effect.py)와 동일합니다.

| 항목 | 공식 Ridge (PR #24) | 개선 Ridge (`EXP-12`) | 본 모델 (`ridge_adaptive_prepost.py`) |
|---|---|---|---|
| 학습 기간 | 시작 365일 전 ~ 8일 전 | 앞뒤 ±365일 (`s-7 ~ e+7` 제외) | **앞뒤 ±365일 (`s-7 ~ e+7` 및 자기 축제 ±7일 100% 제외)** |
| 날짜 비중 | 균등 | 거리 반감기 60일 | 거리 반감기 **180일** |
| 비교 동 입력 | 상위 10개 + 중앙값/평균 | 상위 10개 + 주성분 15개 | **전체 클린 비교 동(~185개) 직접 L2 축소 + 상관계수 기반 Adaptive Ridge (`corr^1.0`)** |
| 이상치 처리 | 기본 MSE | 기본 MSE | **2단계 Huber IRLS (`k=2.0`)** |
| 국소 레벨 보정 | 없음 | 없음 | **직전·직후 ±28일(`s-7 ~ e+7` 제외) 잔차로 스칼라 레벨 보정 (`shrink=0.7`)** |

## 2. 데이터 누출 방지 확인 (`s-7 ~ e+7` 제외)

`PanelData.get_train_idx()`에서 아래 두 조건을 모두 제외하고, 매 호출마다 `assert`로 검증합니다:
- `excl_window = (DATES >= s - 7일) & (DATES <= e + 7일)` 제외
- 해당 동의 자기 축제 ±7일(`OWN_MASK`) 제외

## 3. 실행 명령 및 79회차 재현 수치

저장소 루트 폴더에서 실행합니다(입력 경로는 [FESTIVAL_EFFECT.md](FESTIVAL_EFFECT.md) 1절과 동일):

```bash
uv run analysis/ridge_adaptive_prepost.py \
  --panel data/processed/train_panel/train_panel_10cities_dong_day.csv \
  --festivals data/processed/unified_master/master_festivals.csv \
  --surge data/external/매출급변_동_기간.csv
```

1건 빠른 동작 확인:

```bash
uv run analysis/ridge_adaptive_prepost.py --events 용인-용인사이버과학축제-2025
```

79회차 공간 위약 검증 결과(`amt_offline`, 186.3개 동/회차 평균):

| 모델 | 90% 오차 폭 (`width90`) | 편향 크기 (`\|bias\|`) | 원화 오차율 (`WAPE`) | 공식(`0.2476`) 대비 |
|---|---:|---:|---:|---:|
| 통계 기준선 (이중차분) | 0.3059 | - | - | +23.5% |
| 공식 Ridge (PR #24) | 0.2476 | 0.0074 | 7.00% | - |
| 개선 Ridge (`YGO-EXP-12`) | 0.2140 | - | - | -13.6% |
| **본 모델 (`ridge_adaptive_prepost.py`)** | **0.2054** | **0.0037** | **5.94%** | **-17.0%** *(EXP-12 대비 -4.0%)* |

> 새 주말 78개 채점 시 `PanelData.predict_window(d, donors, s, e)`를 그대로 호출하면 동일 설정으로 즉시 평가할 수 있습니다.
