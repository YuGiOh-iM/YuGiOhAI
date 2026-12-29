# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0", "chronos-forecasting==3.0.0", "peft==0.22.0"]
# ///
"""Chronos-2를 우리 매출로 파인튜닝(LoRA)하고, 학습에 쓰지 않은 2025년 축제로만 채점한다 (실험용).

공식 모델과 결과는 바꾸지 않는다. 비교 동, 가짜 축제, 입력은 chronos_zero_shot.py와 같다.
  1. 2023-01-10 ~ 2024-06-30의 가짜 축제로 학습하고 2024년 하반기 축제에서 설정을 고른다
  2. 고른 설정으로 2024년 말까지 다시 학습하고 2025년 축제에서 채점한다

사용 (저장소 폴더에서. <out>은 data/ 아래로. GPU 필요):
  uv run analysis/chronos_lora.py <out> --weights <모델 폴더 또는 이름> --device cuda
입력 경로 옵션(--panel 등)은 festival_effect.py와 같다. 자세한 설명: analysis/CHRONOS_LORA.md
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser(epilog="그 밖의 옵션은 festival_effect.py로 넘긴다")
ap.add_argument("out", type=Path)
ap.add_argument("--weights", default="amazon/chronos-2", help="모델 폴더 또는 허깅페이스 이름")
ap.add_argument("--device", default="cuda")
ap.add_argument("--samples", type=int, default=6000, help="설정을 고를 때 쓰는 학습 표본 수")
ap.add_argument("--grid", default="500:1e-5,1500:1e-5,1500:1e-4", help="학습 횟수:학습률 후보")
ap.add_argument("--batch-size", type=int, default=1024, help="메모리가 모자라면 줄인다")
A, rest = ap.parse_known_args()
sys.argv = ["chronos_zero_shot.py", "run", str(A.out), "--inputs", "ridge", "--all", *rest]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import chronos_zero_shot as Z  # noqa: E402

F, D = Z.F, pd.Timedelta
OUT = A.out / f"chronos_lora_{F.A.target}"


def samples(lo, hi, n, seed):
    """[lo, hi] 안에서 끝나는 9일짜리 가짜 축제 n개. 앞 7일을 더한 16일이 정답 구간이다."""
    rng, days, out = np.random.default_rng(seed), pd.date_range(lo, hi), []
    while len(out) < n:
        s = days[rng.integers(len(days))]
        e = s + D(days=8)
        if e > pd.Timestamp(hi):
            continue
        pool = F.donors_for(s, e, "")
        use = F.DATES[(F.DATES >= s - D(days=365)) & (F.DATES <= e)]
        for d in rng.choice(pool, min(24, len(pool)), replace=False):
            train = F.train_dates(s, d)
            if len(train) < F.MIN_TRAIN or F.Y.loc[s - D(days=7):e, d].isna().any():
                continue
            y = F.Y[d].reindex(use).astype(np.float32).where(use.isin(train) | (use >= s - D(days=7)))
            x = Z.covariates(d, [c for c in pool if F.city_of[c] != F.city_of[d]], train, use)
            out.append({"target": y.values, "past_covariates": x, "future_covariates": {k: None for k in x}})
    return out[:n]


def fit(pipe, inputs, steps, lr):
    return pipe.fit(inputs, prediction_length=16, finetune_mode="lora", learning_rate=lr, num_steps=steps,
                    batch_size=A.batch_size, min_past=300, output_dir=str(OUT / "checkpoints"))


def score(pipe, events, tag):
    x = pd.concat([Z.run_event(pipe, ev, "ridge") for ev in events])
    x.to_csv(OUT / f"{tag}.csv", index=False, encoding="utf-8-sig")
    g = x.groupby("event_id")
    t = pd.DataFrame({"90% 폭": g.e.quantile(0.95) - g.e.quantile(0.05), "편향": g.e.mean().abs(),
                      "WAPE": g.abs_err_sum.sum() / g.actual_sum.sum()})
    print(tag, f"축제 {len(t)}개", t.mean().round(4).to_dict(), flush=True)
    return float(t["90% 폭"].mean())


def main():
    from chronos import BaseChronosPipeline
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = BaseChronosPipeline.from_pretrained(A.weights, device_map=A.device)
    start, end = F.f.start, F.f.end
    choose = [ev for ev in Z.EVENTS if start[ev] >= pd.Timestamp("2024-07-08") and end[ev] <= pd.Timestamp("2024-12-31")]
    test = [ev for ev in Z.EVENTS if start[ev].year == 2025]
    early = samples("2023-01-10", "2024-06-30", A.samples, 0)
    val = {"학습 없이": score(pipe, choose, "2024하반기_학습없이")}
    grid = [(int(a), float(b)) for a, b in (x.split(":") for x in A.grid.split(","))]
    for steps, lr in grid:
        val[f"{steps}:{lr}"] = score(fit(pipe, early, steps, lr), choose, f"2024하반기_{steps}_{lr}")
    best = min(grid, key=lambda g: val[f"{g[0]}:{g[1]}"])
    score(pipe, test, "2025_학습없이")
    score(fit(pipe, early + samples("2024-07-01", "2024-12-31", A.samples // 3, 1), *best), test, "2025_파인튜닝")
    (OUT / "lora.json").write_text(json.dumps({"검증 90% 폭": val, "고른 설정": best}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
