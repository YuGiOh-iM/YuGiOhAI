# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0"]
# ///
"""공식 Ridge에 데이터를 더 넣으면 예측이 나아지는지 가짜 축제로 비교한다 (실험용). 공식 모델과 결과는 바꾸지 않는다.

비교 동, 가짜 축제, 학습 기간, 기본 입력은 festival_effect.py의 함수를 그대로 쓰고, 입력만 한 묶음씩 더한다.

사용 (저장소 폴더에서. <out>은 data/ 아래로):
  uv run analysis/ridge_extra_features.py run   <out> --sales <할인 행사 기간 CSV>   79회차 계산 후 점수 출력 (CPU 4개로 약 15분)
  uv run analysis/ridge_extra_features.py score <out>                              저장한 결과의 점수만 다시 보기
입력 경로 옵션(--panel 등)과 --events, --jobs는 festival_effect.py와 같다. 자세한 설명: analysis/RIDGE_EXTRA_FEATURES.md
"""
import argparse
import os
import sys
from pathlib import Path

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"  # 창 여러 개를 동시에 계산하므로 창 하나는 스레드 하나만 쓴다

ap = argparse.ArgumentParser(epilog="그 밖의 옵션은 festival_effect.py로 넘긴다")
ap.add_argument("stage", choices=["run", "score"])
ap.add_argument("out", type=Path)
ap.add_argument("--sales", type=Path, default=Path("data/external/sale_event_periods_v2.csv"), help="할인 행사 기간 (name, start, end)")
A, rest = ap.parse_known_args()
# festival_effect는 불러올 때 명령줄을 읽고 데이터를 연다. 병렬 작업 프로세스도 이 값을 물려받는다
sys.argv = ["festival_effect.py", "score", str(A.out), "--models", "ridge", *rest]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

import festival_effect as F  # noqa: E402

ALPHAS = np.logspace(-3, 3, 13)  # 공식 Ridge와 같은 벌점 후보
# 열 이름의 앞부분으로 묶음을 고른다
GROUPS = {"기준": [], "지역화폐": ["inc"], "콘서트·경기": ["ev"], "월급날": ["pay"], "할인·특보": ["sale", "warn"], "튀는 값 누르기": [],
          "모두": ["inc", "ev", "pay", "sale", "warn"]}
CLIPPED = {"튀는 값 누르기", "모두"}
EVENT_COLS = ["same_concert", "nb_concert", "same_baseball", "same_soccer", "nb_baseball", "nb_soccer"]
RESULT = A.out / f"extra_features_{F.A.target}.csv"


def load_extra():
    """동마다 날짜별 추가 입력 표."""
    q = pd.read_csv(F.PANEL, usecols=["date", "admi_cty_no", "incentive_pct", "특보_아무거나", *EVENT_COLS],
                    dtype={"admi_cty_no": str}, parse_dates=["date"], encoding="utf-8-sig")
    periods = pd.read_csv(A.sales, parse_dates=["start", "end"], encoding="utf-8-sig")
    sale = pd.Series(0.0, index=F.DATES)
    for r in periods[periods.name.isin(["동행축제", "코리아세일페스타"])].itertuples():
        sale[(F.DATES >= r.start) & (F.DATES <= r.end)] = 1
    out = {}
    for d, g in q.groupby("admi_cty_no"):
        g = g.set_index("date").reindex(F.DATES)
        ev = g[EVENT_COLS].fillna(0).astype(float)
        x = pd.DataFrame({"inc": g.incentive_pct.astype(float), "inc_na": g.incentive_pct.isna().astype(float),
                          "ev_same_concert": ev.same_concert, "ev_nb_concert": ev.nb_concert,
                          "ev_same_sports": (ev.same_baseball + ev.same_soccer > 0).astype(float),
                          "ev_nb_sports": (ev.nb_baseball + ev.nb_soccer > 0).astype(float),
                          "sale": sale, "warn": g["특보_아무거나"].fillna(0).astype(float)}, index=F.DATES)
        for k in [1, 5, 10, 15, 20, 25]:
            x[f"pay_{k}"] = (F.DATES.day == k).astype(float)
        x["pay_eom"] = F.DATES.is_month_end.astype(float)
        out[d] = x
    return out


def ridge(X, y, Z):
    """공식 RidgeCV(TimeSeriesSplit 5)와 같은 예측을 벌점 13가지를 한 번에 풀어 빠르게 구한다."""
    X, y, Z = (np.asarray(v, float) for v in (X, y, Z))
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    X, Z = (X - mu) / sd, (Z - mu) / sd

    def path(a, b, z):
        m, bm = a.mean(0), b.mean()
        w, Q = np.linalg.eigh((a - m).T @ (a - m))
        g = Q.T @ ((a - m).T @ (b - bm))
        return ((z - m) @ Q) @ (g[:, None] / (np.maximum(w, 0)[:, None] + ALPHAS)) + bm

    score = np.zeros(len(ALPHAS))
    for i, j in TimeSeriesSplit(5).split(X):
        score += 1 - ((y[j][:, None] - path(X[i], y[i], X[j])) ** 2).sum(0) / ((y[j] - y[j].mean()) ** 2).sum()
    return path(X, y, Z)[:, score.argmax()]


def clip_spikes(y):
    """앞뒤 29일 중앙값에서 크게 벗어난 학습 매출을 누른다. 채점하는 실제 매출에는 쓰지 않는다."""
    m = y.rolling(29, center=True, min_periods=7).median()
    r = y - m
    k = 4 * 1.4826 * (r - r.median()).abs().median()
    return m + r.clip(-k, k)


def run_one(ev, d, s, e, donors, ext):
    tr, pr = F.train_dates(s, d), F.DATES[(F.DATES >= s) & (F.DATES <= e)]
    if len(tr) < F.MIN_TRAIN or F.Y.loc[s:e, d].isna().any():
        return []
    X0, y0, Z0 = F.features(d, donors, tr, pr)
    ext = ext.assign(inc=ext.inc.fillna(ext.inc.loc[tr].median()).fillna(0))
    act, cut, rows = np.expm1(F.Y.loc[pr, d].values), int(len(tr) * 0.8), []
    for name, heads in GROUPS.items():
        c = [x for x in ext.columns if x.split("_")[0] in heads]
        X, Z = pd.concat([X0, ext.loc[tr, c]], axis=1), pd.concat([Z0, ext.loc[pr, c]], axis=1)
        y = clip_spikes(y0) if name in CLIPPED else y0
        r = y.iloc[cut:].values - ridge(X.iloc[:cut], y.iloc[:cut], X.iloc[cut:])
        p = np.expm1(ridge(X, y, Z)) * np.mean(np.exp(r - r.mean()))
        rows.append({"event_id": ev, "pid": d, "model": name, "actual_sum": act.sum(), "pred_sum": p.sum(),
                     "abs_err_sum": np.abs(act - p).sum(), "e": np.log(act.sum() / p.sum())})
    return rows


def run():
    ext, jobs = load_extra(), []
    events = [x for x in F.A.events.split(",") if x] or list(F.f.index)
    for ev in events:
        r = F.f.loc[ev]
        if len(F.train_dates(r.start, r.main_dong)) < F.MIN_TRAIN:
            continue  # 공식 계산에서도 빠지는 회차
        pool = F.donors_for(r.start, r.end, r.city)
        jobs += [(ev, x, r.start, r.end, [y for y in pool if F.city_of[y] != F.city_of[x]], ext[x]) for x in pool]
    print(f"가짜 축제 {len(jobs):,}개 계산", flush=True)
    res = Parallel(n_jobs=F.A.jobs, batch_size=8)(delayed(run_one)(*j) for j in jobs)
    pd.DataFrame([x for r in res for x in r]).to_csv(RESULT, index=False, encoding="utf-8-sig")


def score():
    if not RESULT.exists():
        sys.exit("run을 먼저 실행하세요")
    x = pd.read_csv(RESULT, dtype={"pid": str}, encoding="utf-8-sig")
    g = x.groupby(["model", "event_id"])
    t = pd.DataFrame({"90% 폭": g.e.quantile(0.95) - g.e.quantile(0.05), "편향": g.e.mean().abs(),
                      "WAPE": g.abs_err_sum.sum() / g.actual_sum.sum()})
    w = t["90% 폭"].unstack("model")[list(GROUPS)]
    diff = w.sub(w["기준"], axis=0)
    pick = np.random.default_rng(0).integers(0, len(w), (2000, len(w)))  # 축제를 다시 뽑아 폭 차이의 90% 구간을 구한다
    lo, hi = np.quantile(diff.values[pick].mean(axis=1), [0.05, 0.95], axis=0)
    s = t.groupby("model").mean().loc[list(GROUPS)]
    s["폭 차이"], s["하한"], s["상한"], s["좁아진 축제"] = diff.mean(), lo, hi, (diff < 0).sum()
    print(f"축제 {len(w)}건, 가짜 축제 {len(x) // len(GROUPS):,}개. 폭은 좁을수록 좋음. 폭 차이는 기준과의 차이")
    print(s.round(4).to_string())


if __name__ == "__main__":
    if A.stage == "run":
        run()
    score()
