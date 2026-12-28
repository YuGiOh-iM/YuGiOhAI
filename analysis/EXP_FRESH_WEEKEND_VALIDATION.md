# 새 주말 78개에서 매출 주 모델 후보 검증

EXP-41과 EXP-43에서 저장한 공간 위약 예측을 같은 주말·동으로 짝지어 채점을 재현한다. 79회차와 최소 8일 떨어진 비명절 주말 78개를 사용했다. 연도별로 2023년 23개, 2024년 34개, 2025년 21개다. 입력 예측은 팀 작업 환경에서 받는다.

## 입력과 실행

각 입력 폴더에 주말당 CSV 하나를 둔다. 파일명은 `새창-YYYYMMDD-YYYYMMDD.csv`이며 `event_id`는 확장자를 뺀 파일명이다. `pid`는 가짜 개최 동, `e`는 `log(실제 매출 합계 / 예측 매출 합계)`다. `window` 열이 있으면 `fest`만 채점한다. 개선 Ridge 파일의 `model` 열은 `개선`과 `개선(29일 뒤부터)`를 구분한다.

```sh
# EXP-41: 1차 Ridge와 개선 Ridge
uv run analysis/exp_fresh_weekend_validation.py \
  --official data/official/fresh --improved data/improved/fresh

# EXP-43: Adaptive Ridge까지 포함한 최종 후보 비교
uv run analysis/exp_fresh_weekend_validation.py \
  --official data/official/fresh --improved data/improved/fresh --adaptive data/adaptive/fresh
```

이 스크립트는 사전 계산된 예측을 읽어 채점한다. 날짜 선정, 원본 카드 패널로 예측 생성, 실제 축제의 효과 계산은 포함하지 않는다. 검증에 사용한 입력 파일은 공개 저장소에 포함하지 않는다.

## 판정 기준과 결과

- 90% 오차 폭은 각 주말의 공간 위약 로그 오차에서 95백분위수와 5백분위수의 차이를 구해 주말별 평균을 낸다. 평균 오차 크기는 전체 짝의 절대 로그 오차 평균이다.
- 1차 Ridge보다 폭과 평균 절대 오차가 개선되어야 한다. 두 차이의 90% 구간 상한이 모두 0보다 작고, 주말별 평균 오차의 절댓값을 평균한 치우침 지표가 0.005보다 더 크게 악화되지 않으며, 어느 연도도 폭이 커지지 않아야 한다.
- Adaptive Ridge는 위 기준에 더해 개선 Ridge보다 오차 폭이 확실히 좁고 평균 절대 오차가 더 크지 않아야 한다. 공통 예측이 빠진 짝이 1%를 넘으면 채점하지 않는다. EXP-41의 개선 Ridge 29일판은 민감도 참고용이다.
- 차이 구간은 모든 모델에 동일한 주말을 2,000회 복원 추출해 구한다. 같은 동은 여러 주말에 반복되므로 차이 구간의 해석에 주의한다.

| 지표 | 1차 Ridge | 개선 Ridge | Adaptive Ridge |
|---|---:|---:|---:|
| 90% 오차 폭 | 0.2759 | 0.2223 | 0.2131 |
| 평균 절대 로그 오차 | 0.0684 | 0.0538 | 0.0517 |
| 주말별 치우침 크기 | 0.0096 | 0.0057 | 0.0054 |

공통 예측 19,445개에서 누락은 없었다. EXP-41에서는 개선 Ridge가 1차 Ridge 대비 네 기준을 통과했고, EXP-43에서는 Adaptive Ridge가 추가 기준까지 통과하였다. 새 주말 표본은 모델 교체 검증에 이미 사용되었으므로 이후 설정을 바꿀 때 새 검증 자료로 해석하기 어렵다.

[EXP-41](https://app.notion.com/p/440248efae208141960ace2e1ba1e1e5) · [EXP-43](https://app.notion.com/p/440248efae208127a8bbe9640c255fb3) · [Adaptive Ridge 구현 PR #26](https://github.com/YuGiOh-iM/YuGiOhAI/pull/26)
