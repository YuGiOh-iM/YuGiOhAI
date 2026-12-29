# Chronos-2를 79회차 전체로 비교하기

[`CHRONOS_ZERO_SHOT.md`](CHRONOS_ZERO_SHOT.md)에서는 대표 5건만 봤습니다. 이번에는 79회차 전체를 같은 가짜 축제로 채점해 지금 팀 모델([`RIDGE_ADAPTIVE_PREPOST.md`](RIDGE_ADAPTIVE_PREPOST.md))과 처음 쓰던 Ridge([`FESTIVAL_EFFECT.md`](FESTIVAL_EFFECT.md))와 견줬습니다.

> **팀 모델은 바꾸지 않습니다.** Chronos-2는 처음 쓰던 Ridge와 비슷하고, 지금 팀 모델보다 정확하지 않습니다.

## 1. 결과

79회차, 가짜 축제 14,717개입니다. 세 모델이 예측한 축제와 동은 모두 같습니다. 값은 모두 작을수록 좋습니다.

| 모델 | 90% 폭 | 편향 크기 | WAPE |
|---|---|---|---|
| **지금 팀 모델** | **0.205** | **0.004** | **5.9%** |
| Chronos-2 (Ridge와 같은 입력) | 0.240 | 0.009 | 7.0% |
| 처음 쓰던 Ridge | 0.248 | 0.007 | 7.0% |

| Chronos-2와의 차이 (90% 구간) | 90% 폭 | 편향 크기 | WAPE |
|---|---|---|---|
| 처음 쓰던 Ridge보다 | -0.007 (-0.011 ~ -0.004) | +0.002 (+0.001 ~ +0.003) | 차이 없음 |
| 지금 팀 모델보다 | +0.035 (+0.031 ~ +0.039) | +0.006 (+0.004 ~ +0.007) | +1.1%p (+1.0 ~ +1.2) |

- 폭이 가장 좁은 모델은 79회차 중 76회차가 지금 팀 모델, 3회차가 Chronos-2입니다.
- 처음 쓰던 Ridge와 견주면 폭은 조금 좁고 편향은 조금 큽니다. 79회차 중 49회차에서 폭이 좁았습니다.

**대표 5건을 뺀 74회차** (PR 35 리뷰 의견)에서도 순서가 같습니다.

| 모델 | 90% 폭 | 편향 크기 | WAPE |
|---|---|---|---|
| 지금 팀 모델 | 0.208 | 0.004 | 6.0% |
| Chronos-2 | 0.243 | 0.009 | 7.0% |
| 처음 쓰던 Ridge | 0.249 | 0.007 | 7.0% |

대표 5건에서는 Chronos-2(0.201)와 Ridge(0.221)의 폭 차이가 0.020이었는데 79회차에서는 0.007로 줄었습니다. 5건만 보고는 차이를 크게 볼 수 있었습니다.

**매출 기록만 넣으면** 90% 폭 0.331, 편향 0.049로 크게 나빠집니다. WAPE 평균은 32.6%인데, 부천국제애니메이션페스티벌 2022 한 회차가 1,454%라서 평균이 커졌습니다. 회차 중앙값은 9.6%입니다. 다른 시 동네의 매출이 꼭 필요합니다.

## 2. 읽을 때 주의할 점

1. **조건이 똑같지 않습니다.** 지금 팀 모델은 축제가 끝난 뒤의 매출도 배우고, Chronos-2와 처음 쓰던 Ridge는 축제 전 1년만 봅니다. 차이의 얼마가 모델 때문인지는 이 결과로 나눌 수 없습니다.
2. Chronos-2를 우리 데이터로 추가 학습하지 않았습니다. 추가 학습한 결과는 [CHRONOS_LORA.md](CHRONOS_LORA.md)에 있습니다.
3. 90% 구간은 축제를 다시 뽑아 구했습니다. 같은 날짜의 가짜 축제끼리 비슷하게 틀리는 것은 따로 반영하지 않았습니다.

## 3. 실행

이번 점수는 캐글 T4 GPU(비공개)에서 같은 입력과 규칙으로 계산했고, 20분쯤 걸렸습니다. 대표 5건은 CPU로 따로 계산한 값과 같았습니다. 저장소 코드로는 아래와 같이 계산합니다. 입력 파일은 [FESTIVAL_EFFECT.md](FESTIVAL_EFFECT.md) 1절과 같습니다.

```bash
uv run analysis/festival_effect.py placebo data/results/compare --models ridge
uv run analysis/chronos_zero_shot.py run data/results/compare --all --inputs ridge --device cuda
uv run analysis/ridge_adaptive_prepost.py --raw data/results/compare/team.csv
uv run analysis/model_comparison.py --team data/results/compare/team.csv \
  --chronos data/results/compare/chronos_amt_offline --ridge data/results/compare/placebo_amt_offline \
  --json data/results/compare/models.json
```

`models.json`은 서비스의 모델 비교 화면에 넣는 파일입니다. 비율만 있고 매출액은 없습니다. 다른 결과와 마찬가지로 커밋하지 않습니다.
