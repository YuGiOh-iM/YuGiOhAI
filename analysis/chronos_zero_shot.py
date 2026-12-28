# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0", "chronos-forecasting==3.0.0"]
# ///
"""시계열 파운데이션 모델 Chronos-2를 학습 없이 써서 공식 Ridge와 같은 가짜 축제로 비교한다 (실험용).

공식 모델과 결과는 바꾸지 않는다. 비교 동, 가짜 축제, 학습 기간은 festival_effect.py의 함수를 그대로 쓴다.

사용 (저장소 폴더에서. <out>은 data/ 아래로):
  uv run analysis/festival_effect.py placebo <out> --models ridge --events <회차들>      비교할 공식 Ridge (먼저 실행)
  uv run analysis/chronos_zero_shot.py run   <out> --weights <모델 폴더 또는 이름>        대표 5건 계산 후 점수 출력
  uv run analysis/chronos_zero_shot.py score <out>                                     저장한 결과의 점수만 다시 보기
입력 경로 옵션(--panel 등)과 --events는 festival_effect.py와 같다. --all을 붙이면 79회차를 모두 계산한다.
자세한 설명: analysis/CHRONOS_ZERO_SHOT.md (5건), analysis/CHRONOS_79.md (79회차)
"""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser(epilog="그 밖의 옵션은 festival_effect.py로 넘긴다")
ap.add_argument("stage", choices=["run", "score"])
ap.add_argument("out", type=Path)
ap.add_argument("--weights", default="amazon/chronos-2", help="모델 폴더 또는 허깅페이스 이름")
ap.add_argument("--inputs", default="ridge,none", help="ridge: 공식 Ridge와 같은 입력, none: 매출 기록만")
ap.add_argument("--device", default="cpu")
ap.add_argument("--all", action="store_true", help="대표 5건 대신 79회차 모두")
A, rest = ap.parse_known_args()
sys.argv = ["festival_effect.py", "score", str(A.out), "--models", "ridge", *rest]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import festival_effect as F  # noqa: E402

D = pd.Timedelta
NAMES = {"ridge": "Chronos-2 (Ridge와 같은 입력)", "none": "Chronos-2 (매출 기록만)"}
OUT = A.out / f"chronos_{F.A.target}"
EVENTS = sorted(x for x in F.A.events.split(",") if x) or sorted(F.REP5)
if A.all:  # 학습일이 모자라 공식 계산에서도 빠지는 회차는 뺀다
    EVENTS = [ev for ev, r in F.f.iterrows() if len(F.train_dates(r.start, r.main_dong)) >= F.MIN_TRAIN]
if set(A.inputs.split(",")) - set(NAMES):
    sys.exit(f"--inputs에는 {list(NAMES)}만 쓸 수 있습니다")


def covariates(d, donors, train, use):
    """공식 Ridge의 입력과 같은 내용. 요일은 0/1 일곱 개 대신 범주 하나로 넣는다."""
    dn = F.Y.loc[use, donors]
    dn = dn.loc[:, dn.notna().all().values]
    top = dn.loc[train].corrwith(F.Y.loc[train, d]).sort_values(ascending=False).index[:F.TOPK]
    x = {"donor_med": dn.median(axis=1), "donor_mean": dn.mean(axis=1), **{f"top{i}": dn[c] for i, c in enumerate(top)}}
    cal, dr = F.CAL.loc[use], F.dong_rows[d].loc[use]
    for c in ["is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]:
        x[c] = cal[c].fillna(0)
    x |= {"ta": dr.ta_avg_f, "rn": np.log1p(dr.rn_day_f.astype(float).clip(lower=0)),
          "heavy": dr.is_heavy_rain.fillna(0), "longfest": dr.long_fest_main.fillna(0)}
    x = {k: v.values.astype(np.float32) for k, v in x.items()}
    x["dow"] = cal.dow.astype(int).astype(str).values.astype(object)
    return x


def run_event(pipe, ev, kind):
    r = F.f.loc[ev]
    s, e = r.start, r.end
    past = F.DATES[(F.DATES >= s - D(days=365)) & (F.DATES <= s - D(days=8))]
    future = F.DATES[(F.DATES >= s - D(days=7)) & (F.DATES <= e)]  # 시작 전 7일은 공식과 같이 비워 두고 함께 예측한다
    use, n, pool, items, kept = past.append(future), len(past), F.donors_for(s, e, r.city), [], []
    for d in pool:
        train = F.train_dates(s, d)
        if len(train) < F.MIN_TRAIN or F.Y.loc[s:e, d].isna().any():
            continue
        y = F.Y[d].reindex(past).astype(np.float32).where(past.isin(train))  # 자기 축제 앞뒤 7일은 빈칸
        item = {"target": y.values}
        if kind == "ridge":
            x = covariates(d, [c for c in pool if F.city_of[c] != F.city_of[d]], train, use)
            item |= {"past_covariates": {k: v[:n] for k, v in x.items()}, "future_covariates": {k: v[n:] for k, v in x.items()}}
        items.append(item)
        kept.append(d)
    fest, rows = np.asarray(future >= s), []
    for d, o in zip(kept, pipe.predict(items, prediction_length=len(future), batch_size=512)):
        q = o[0].numpy()  # (분위수, 날짜)
        p = np.expm1(q if len(q) == len(pipe.quantiles) else q.T).mean(axis=0)[fest]  # 분위수 평균을 기댓값으로 쓴다
        a = np.expm1(F.Y.loc[s:e, d].values)
        rows.append({"event_id": ev, "pid": d, "model": NAMES[kind], "actual_sum": a.sum(), "pred_sum": p.sum(),
                     "abs_err_sum": np.abs(a - p).sum(), "e": np.log(a.sum() / p.sum())})
    return pd.DataFrame(rows)


def run():
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained(A.weights, device_map=A.device)
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in A.inputs.split(","):
        for ev in EVENTS:
            path = OUT / f"{kind}_{ev}.csv"
            if not path.exists():  # 다시 돌리면 이어서 계산
                run_event(pipe, ev, kind).to_csv(path, index=False, encoding="utf-8-sig")
            print("완료", NAMES[kind], ev, flush=True)


def score():
    files = [OUT / f"{k}_{ev}.csv" for k in A.inputs.split(",") for ev in EVENTS]
    lost = [str(x) for x in files if not x.exists()]
    if lost:
        sys.exit(f"run을 먼저 실행하세요. 없는 파일: {lost}")
    x = [pd.read_csv(p, dtype={"pid": str}, encoding="utf-8-sig") for p in files]
    official = [pd.read_csv(p, dtype={"pid": str}, encoding="utf-8-sig") for p in F.RAW.glob("*.csv")]
    if official:
        o = pd.concat(official)
        o = o[(o.ptype == "spatial") & (o.window == "fest") & o.model.isin(["ridge", "did"]) & o.event_id.isin(EVENTS) & o.e.notna()]
        x.append(o.assign(model=o.model.map({"ridge": "공식 Ridge", "did": "이중차분"})))
    else:
        print("공식 Ridge의 가짜 축제 결과가 없어 Chronos 점수만 보여 줍니다")
    x = pd.concat(x)
    g = x.groupby(["model", "event_id"])
    t = pd.DataFrame({"90% 폭": g.e.quantile(0.95) - g.e.quantile(0.05), "편향": g.e.mean().abs(),
                      "WAPE": g.abs_err_sum.sum() / g.actual_sum.sum(), "가짜 축제": g.size()})
    print(t.groupby("model").agg({"90% 폭": "mean", "편향": "mean", "WAPE": "mean", "가짜 축제": "sum"}).round(4).to_string())
    print("\n축제별 90% 폭")
    print(t["90% 폭"].unstack("model").round(3).to_string())


if __name__ == "__main__":
    if A.stage == "run":
        run()
    score()
