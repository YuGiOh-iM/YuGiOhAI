# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0"]
# ///
"""축제 80회차의 매출 효과 (공식 분석): 가짜 축제 먼저 → 모델 확정 → 실제 축제.

기준: 노션 분석계획서 「검증 기준」, 모델링 계획서 「최종 모델 구성」 (YGO-EXP-11)
입력 파일, 단계별 설명, 시간대별 매출로 돌리는 방법: analysis/FESTIVAL_EFFECT.md

  - 주 모델과 확인용 모델은 가짜 축제 점수로만 정한다 (12/23 결과: Ridge, LightGBM)
  - 실제 축제는 모델을 확정(choice.json)하기 전에는 계산하지 않는다
  - 급변 동을 겹치는 축제의 비교 동에서 뺀다 (--keep-surge면 빼지 않음)
  - 축제 기간과 함께 앞뒤 7일도 예측한다 (다시 학습하지 않음)
  - 효과는 e = log(실제 합계 / 예측 합계). 단순 이중차분(did)도 함께 계산한다 (공간 위약만)

사용 (순서대로, 저장소 폴더에서. <out>은 data/ 아래로 둔다):
  uv run analysis/festival_effect.py placebo <out>   축제마다 파일 하나로 저장. 멈췄다 다시 돌리면 이어서 계산
  ... score   <out>   가짜 축제 점수만 보기 (모델을 고르지 않음). 다른 매출 열을 비교할 때 쓴다
  ... choose  <out>   가짜 축제 점수로 모델을 고르고 choice.json 저장 (한 번만)
  ... actual  <out>   choice.json이 있어야 실행됨
  ... nearby-placebo <out>   인접 동 합계의 가짜 축제 (주 모델만, 공간 위약만). choice.json이 있어야 실행됨
  ... nearby-actual  <out>   인접 동의 실제 축제와 순증. actual과 nearby-placebo가 끝나야 실행됨
  ... average <out>   여러 축제의 평균. actual이 끝나야 실행됨. 인접 동은 nearby-actual까지 끝났으면 함께 냄
  ... prepost <out>   전후 비교가 얼마나 빗나가는지와 첫 화면 문구. actual이 끝나야 실행됨
  ... robust  <out>   조건을 바꿨을 때 평균이 얼마나 달라지는지. --other <폴더>면 --keep-surge 결과와도 비교
  ... split   <out>   수원화성문화제 2025를 지역화폐 혜택이 바뀐 전후로 나눠 봄. actual이 끝나야 실행됨
음식업은 전체 매출의 choose가 끝난 뒤 같은 폴더에서 --target amt_food로 placebo → actual → prepost (choose는 하지 않음).
--keep-surge 결과는 다른 폴더에 만들고, choose 대신 본 폴더의 choice.json을 복사해 쓴다 (모델까지 바뀌면 비교가 안 됨).
"""
import argparse
import hashlib
import inspect
import json
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SURGE_LABEL_ONLY = {"41194550", "41111598"}  # 범박동, 조원2동: 빼지 않고 주의 표시만
MODELS = ["ridge", "lgbm", "mlp"]
MIN_TRAIN, MIN_SPATIAL, MIN_TEMPORAL, MAX_TEMPORAL = 120, 30, 20, 30
REP5 = {"화성-화성뱃놀이축제-2023", "안양-안양충훈벚꽃축제-2024", "부천-부천국제애니메이션페스티벌-2023",
        "하남-이성산성문화제-2023", "수원-수원화성문화제-2024"}  # 결과를 먼저 본 대표 5건
N_BOOT = 2000
SPLIT = ("수원-수원화성문화제-2025", 4)  # 9/27~30과 10/1~4 (지역화폐 혜택이 바뀐 날)
TOPK, TIE, SEED, DID_WEEKS = 10, 0.10, 0, 8
D = pd.Timedelta

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["placebo", "score", "choose", "actual", "nearby-placebo", "nearby-actual", "average", "prepost", "robust",
                                  "split"])
ap.add_argument("out", type=Path)
ap.add_argument("--events", default="", help="event_id를 쉼표로. 일부만 시험할 때")
ap.add_argument("--target", default="amt_offline", help="예측할 매출 열")
ap.add_argument("--target-file", type=Path, help="매출 열이 학습 패널에 없을 때 읽을 CSV (date, admi_cty_no, 매출 열)")
ap.add_argument("--models", default=",".join(MODELS), help="placebo와 score에서만 줄일 수 있음. 예: ridge")
ap.add_argument("--jobs", type=int, default=-1)
ap.add_argument("--keep-surge", action="store_true")
ap.add_argument("--other", type=Path, help="급변 동을 빼지 않은 결과 폴더")
ap.add_argument("--nb", default="same_city", choices=["same_city", "all_12cities"])
DATA = Path("data")  # 저장소 폴더 기준. .gitignore에 있어 커밋되지 않는다
ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
ap.add_argument("--flags", type=Path, default=DATA / "processed/unified_master/master_festival_flags_by_dong_day.csv")
ap.add_argument("--neighbors", type=Path, default=DATA / "external/boundary/admdong_neighbors.json")
ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
ap.add_argument("--overlap", type=Path, default=DATA / "external/축제_80회차_겹침표.csv", help="robust에서만 씀")
A = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
PANEL, FEST, FLAGS, NEIGHBORS, SURGE = A.panel, A.festivals, A.flags, A.neighbors, A.surge
lost = [str(x) for x in [PANEL, FEST, FLAGS, NEIGHBORS, SURGE, A.target_file] if x and not x.exists()]
if lost:
    sys.exit(f"입력 파일이 없습니다: {lost}. 받는 곳은 analysis/FESTIVAL_EFFECT.md에 있습니다")
if set(A.models.split(",")) - set(MODELS):
    sys.exit(f"--models에는 {MODELS}만 쓸 수 있습니다")
if A.models != ",".join(MODELS) and A.stage not in ["placebo", "score"]:
    sys.exit("--models는 placebo와 score에서만 씁니다. 판정에는 세 모델을 모두 계산한 결과가 필요합니다")
MODELS = [m for m in MODELS if m in A.models.split(",")]
RAW = A.out / f"placebo_{A.target}"
RAW.mkdir(parents=True, exist_ok=True)

# ---------- 데이터 ----------
cols = ["date", "admi_cty_no", "city", "has_card_data", "dow", "ta_avg_f", "rn_day_f", "is_heavy_rain",
        "fest_main", "fest_same", "fest_nb_all", "long_fest_main", "is_clean_control_fest_only",
        "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]


def read_sales(path, use):
    miss = set(use) - set(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
    if miss:
        sys.exit(f"{path}에 {sorted(miss)} 열이 없습니다")
    return pd.read_csv(path, usecols=use, dtype={"admi_cty_no": str}, parse_dates=["date"], encoding="utf-8-sig")


if A.target_file:
    p = read_sales(PANEL, cols).merge(read_sales(A.target_file, ["date", "admi_cty_no", A.target]),
                                      on=["date", "admi_cty_no"], how="left", validate="one_to_one")
    lack = int((p[A.target].isna() & p.has_card_data.eq(1)).sum())
    if lack:
        sys.exit(f"{A.target_file}에 카드 데이터가 있는 동·날짜 {lack}개가 빠져 있습니다")
else:
    p = read_sales(PANEL, cols + [A.target])
p = p[~p.city.isin(["과천", "이천"])]
city_of = p.drop_duplicates("admi_cty_no").set_index("admi_cty_no").city


def wide(c):
    return p.pivot(index="date", columns="admi_cty_no", values=c)


card = wide("has_card_data").fillna(0).astype(bool)
Y = np.log1p(wide(A.target).where(card).clip(lower=0))
clean = wide("is_clean_control_fest_only").fillna(0)
festflag = wide("fest_main").fillna(0)
anyfest = (festflag + wide("fest_same").fillna(0) + wide("fest_nb_all").fillna(0)) > 0
DATES = Y.index
CAL = p.drop_duplicates("date").set_index("date")[
    ["dow", "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]].reindex(DATES)
dong_rows = {k: g.set_index("date").reindex(DATES) for k, g in
             p[["date", "admi_cty_no", "ta_avg_f", "rn_day_f", "is_heavy_rain", "long_fest_main"]]
             .groupby("admi_cty_no")}
first_day, last_day = card.idxmax(), card[::-1].idxmax()

f = pd.read_csv(FEST, dtype={"main_dong": str}, parse_dates=["start", "end"])
f = f[(f.days <= 10) & ~f.city.isin(["과천", "이천"])].set_index("event_id")
assert len(f) == 80 and f.index.is_unique, len(f)

surge = pd.read_csv(SURGE, dtype={"admi_cty_no": str})
surge["lo"] = pd.to_datetime(surge.start_month + "-01")
surge["hi"] = pd.to_datetime(surge.end_month + "-01") + pd.offsets.MonthEnd(0)
assert len(surge) == 26 and set(surge.admi_cty_no) <= set(Y.columns)


# ---------- 비교 동 · 가짜 축제 날짜 ----------
def surged(s, e):
    m = (surge.lo <= e + D(days=7)) & (surge.hi >= s - D(days=365))
    return set(surge.admi_cty_no[m])


def donors_for(s, e, city):
    """다른 시 · 앞뒤 7일 축제 없음 · 학습 기간 내내 카드 데이터 있음 · 급변 기간이 겹치지 않음."""
    lo, hi = s - D(days=7), min(e + D(days=7), DATES[-1])
    w = clean.loc[lo:hi]
    need = max(s - D(days=365), DATES[0])
    drop = set() if A.keep_surge else surged(s, e) - SURGE_LABEL_ONLY
    return [x for x in w.columns[(w.min() == 1).values]
            if city_of[x] != city and first_day[x] <= need and last_day[x] >= hi and x not in drop]


def own_mask(d):
    """d의 자기 축제일 ±7일 = True."""
    m = festflag[d].values.astype(bool)
    out = m.copy()
    for k in range(1, 8):
        out[k:] |= m[:-k]
        out[:-k] |= m[k:]
    return pd.Series(out, index=DATES)


def train_dates(s, d):
    lo = max(s - D(days=365), first_day[d])
    t = DATES[(DATES >= lo) & (DATES <= s - D(days=8)) & ~own_mask(d).values]
    return t[Y[d].loc[t].notna().values]


def temporal_windows(r):
    d, s, e = r.main_dong, r.start, r.end
    sc = CAL.is_seollal_chuseok.fillna(0).astype(bool)
    cands = []
    for k in [k for k in range(-60, 61) if k]:
        ts, te = s + D(days=7 * k), e + D(days=7 * k)
        if ts < first_day[d] + D(days=373) or te + D(days=7) > last_day[d]:
            continue
        if not (te < s - D(days=7) or ts > e + D(days=7)):
            continue
        if anyfest[d].loc[ts - D(days=7): te + D(days=7)].any() or sc.loc[ts:te].any():
            continue
        cands.append((abs(k), ts, te))
    return [(ts, te) for _, ts, te in sorted(cands)[:MAX_TEMPORAL]]


# ---------- 모델 ----------
def features(d, donors, tr, pr):
    use = tr.append(pr)
    dn = Y.loc[use, donors]
    dn = dn.loc[:, dn.notna().all().values]
    yt = Y.loc[tr, d]
    top = list(dn.loc[tr].corrwith(yt).sort_values(ascending=False).index[:TOPK])
    X = pd.DataFrame(index=use)
    X["donor_med"], X["donor_mean"] = dn.median(axis=1), dn.mean(axis=1)
    for i, c in enumerate(top):
        X[f"top{i}"] = dn[c]
    cal, dr = CAL.loc[use], dong_rows[d].loc[use]
    for k in range(7):
        X[f"dow{k}"] = (cal.dow.values == k).astype(float)
    for c in ["is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]:
        X[c] = cal[c].fillna(0).astype(float).values
    X["ta"] = dr.ta_avg_f.astype(float).values
    X["rn"] = np.log1p(dr.rn_day_f.astype(float).clip(lower=0)).values
    X["heavy"] = dr.is_heavy_rain.fillna(0).astype(float).values
    X["longfest"] = dr.long_fest_main.fillna(0).astype(float).values
    X = X.fillna(X.loc[tr].median())
    return X.loc[tr], yt, X.loc[pr]


def fit_predict(model, Xtr, ytr, Xpr):
    if model == "lgbm":
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 random_state=SEED, verbose=-1).fit(Xtr, ytr).predict(Xpr)
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xpr)
    if model == "ridge":
        return RidgeCV(alphas=np.logspace(-3, 3, 13), cv=TimeSeriesSplit(5)).fit(a, ytr).predict(b)
    mu, sd = ytr.mean(), ytr.std()
    return np.mean([MLPRegressor(hidden_layer_sizes=(32,), alpha=1e-2, max_iter=1000, early_stopping=True,
                                 validation_fraction=0.15, random_state=k)
                    .fit(a, (ytr - mu) / sd).predict(b) * sd + mu for k in range(3)], axis=0)


def did(d, donors, s, e):
    """축제일마다 전 8주 같은 요일(시작 전 7일과 자기 축제 ±7일 제외) 대비 변화 − 비교 동 변화의 중앙값 (로그)."""
    days = pd.date_range(s, e)
    skip = int(np.ceil(len(days) / 7))
    own = own_mask(d)
    ch = []
    for t in days:
        ref = [t - D(days=7 * (skip + j)) for j in range(1, DID_WEEKS + 1)]
        ref = [x for x in ref if x in DATES and not own[x] and not np.isnan(Y.at[x, d])]
        if not ref:
            return np.nan
        ch.append(Y.loc[t, donors + [d]] - Y.loc[ref, donors + [d]].mean())
    c = pd.concat(ch, axis=1).mean(axis=1, skipna=False)
    return c[d] - c[donors].median()


def run_one(ev, ptype, pid, d, s, e, donors, models):
    """한 창의 결과 행. window: fest(축제 기간) · before(앞 7일) · after(뒤 7일)."""
    tr = train_dates(s, d)
    pr = DATES[(DATES >= s - D(days=7)) & (DATES <= e + D(days=7))]
    base = {"event_id": ev, "ptype": ptype, "pid": pid, "n_train": len(tr), "n_donors": len(donors)}
    if len(tr) < MIN_TRAIN or Y.loc[s:e, d].isna().any():
        return [{**base, "model": m, "window": "fest", "skip": "학습일 부족 또는 매출 결측"} for m in models]
    Xtr, ytr, Xpr = features(d, donors, tr, pr)
    act = np.expm1(Y.loc[pr, d].values)
    win = {"fest": (pr >= s) & (pr <= e), "before": pr < s, "after": pr > e}
    cut = int(len(tr) * 0.8)
    rows = []
    for m in models:
        ho = fit_predict(m, Xtr.iloc[:cut], ytr.iloc[:cut], Xtr.iloc[cut:])
        res = ytr.iloc[cut:].values - ho
        smear = float(np.mean(np.exp(res - res.mean())))  # 분산 부분만
        pred = np.expm1(fit_predict(m, Xtr, ytr, Xpr)) * smear
        for w, k in win.items():
            a, q = act[k].sum(), pred[k].sum()  # 매출이 하루라도 없으면 NaN
            rows.append({**base, "model": m, "window": w, "n_days": int(k.sum()), "actual_sum": a, "pred_sum": q,
                         "actual_days": ";".join(f"{v:.0f}" for v in act[k]),
                         "pred_days": ";".join(f"{v:.0f}" for v in pred[k]),  # 기간을 나눠 볼 때 사용
                         "abs_err_sum": np.abs(act[k] - pred[k]).sum(), "e": np.log(a / q)})
    if ptype != "temporal":
        rows.append({**base, "model": "did", "window": "fest", "n_days": len(pd.date_range(s, e)),
                     "e": did(d, donors, s, e)})
    return rows


# ---------- 단계 ----------
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# 가짜 축제 숫자를 정하는 부분만 묶은 해시. 판정·출력 코드를 고쳐도 계산해 둔 결과를 계속 쓸 수 있다
CORE = "".join(inspect.getsource(x) for x in [surged, donors_for, own_mask, train_dates, temporal_windows,
                                              features, fit_predict, did, run_one])
CORE += repr((MODELS, MIN_TRAIN, MAX_TEMPORAL, TOPK, SEED, DID_WEEKS, sorted(SURGE_LABEL_ONLY)))
STAMP = {"panel": sha(PANEL), "fest": sha(FEST), "surge": sha(SURGE), "target": A.target,
         "core": hashlib.sha256(CORE.encode()).hexdigest()[:16], "keep_surge": A.keep_surge,
         "libs": {k: version(k) for k in ["pandas", "numpy", "scikit-learn", "lightgbm"]}}
if A.target_file:
    STAMP["target_file"] = sha(A.target_file)


def same_run(name):
    """같은 폴더에 다른 데이터 · 코드 · 옵션의 결과가 섞이지 않게 막는다."""
    path = A.out / f"stamp_{A.target}.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in {**old, **STAMP} if k not in ["file", "started"] and old.get(k) != STAMP.get(k)]
        if diff:
            sys.exit(f"[{name}] 이 폴더의 결과와 {diff}가 다릅니다. 새 폴더를 쓰세요: {A.out}")
    elif name == "placebo":
        path.write_text(json.dumps({**STAMP, "file": sha(__file__), "started": time.strftime("%F %T")}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    else:
        sys.exit(f"[{name}] placebo를 먼저 돌리세요")


def make_meta():
    rows = []
    for ev, r in f.iterrows():
        pool, ntr = donors_for(r.start, r.end, r.city), len(train_dates(r.start, r.main_dong))
        why = [t for t, bad in [("학습일 부족", ntr < MIN_TRAIN), ("공간 위약 부족", len(pool) < MIN_SPATIAL),
                                ("입력 결측", Y.loc[r.start:r.end, r.main_dong].isna().any())] if bad]
        rows.append({"event_id": ev, "year": r.start.year, "type": r.type, "n_train": ntr, "n_pool": len(pool),
                     "n_temporal": len(temporal_windows(r)),
                     "host_surge": r.main_dong in surged(r.start, r.end),
                     "after_days": int((min(r.end + D(days=7), DATES[-1]) - r.end).days),
                     "excluded": " · ".join(why)})
    return pd.DataFrame(rows).set_index("event_id")


def picked(meta):
    ok = list(meta.index[meta.excluded == ""])
    if not A.events:
        return ok
    want = A.events.split(",")
    assert set(want) <= set(ok), set(want) - set(ok)
    return want


def load_placebo(events):
    miss = [e for e in events if not (RAW / f"{e}.csv").exists()]
    if miss:
        sys.exit(f"가짜 축제 계산이 덜 끝났습니다: {len(miss)}건 남음 (예: {miss[0]})")
    x = pd.concat([pd.read_csv(RAW / f"{e}.csv", dtype={"pid": str}) for e in events])
    bad = ~np.isfinite(x.e)  # 매출이 없거나 0인 창 (log를 못 구함)
    print(f"쓰지 못한 가짜 축제 행: {bad.sum()} / {len(x)}")
    return x[~bad]


def stage_placebo(meta, events):
    t0 = time.time()
    with Parallel(n_jobs=A.jobs) as par:
        for i, ev in enumerate(events, 1):
            path = RAW / f"{ev}.csv"
            if path.exists():
                continue
            r = f.loc[ev]
            pool = donors_for(r.start, r.end, r.city)
            jobs = [(ev, "spatial", x, x, r.start, r.end, [y for y in pool if city_of[y] != city_of[x]], MODELS)
                    for x in pool]
            jobs += [(ev, "temporal", str(ts.date()), r.main_dong, ts, te, donors_for(ts, te, r.city), MODELS)
                     for ts, te in temporal_windows(r)]
            out = pd.DataFrame([x for rr in par(delayed(run_one)(*j) for j in jobs) for x in rr])
            tmp = path.with_suffix(".tmp")
            out.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(path)  # 다 쓴 파일만 완료로 본다
            print(f"{i}/{len(events)} {ev}: {len(jobs)}개, 누적 {(time.time() - t0) / 60:.1f}분", flush=True)


def scores(pl):
    """축제별 공간 위약 점수 (전체 매출, 축제 기간)."""
    x = pl[(pl.ptype == "spatial") & (pl.window == "fest")]
    g = x.groupby(["event_id", "model"])
    return pd.DataFrame({"n": g.size(), "width90": g.e.quantile(0.95) - g.e.quantile(0.05),
                         "bias": g.e.mean(), "wape": g.abs_err_sum.sum() / g.actual_sum.sum()}).reset_index()


def decide(avg):
    """12/22 규칙: 폭 → |편향| → WAPE, 10% 안이면 다음 지표."""
    keep = avg.loc[MODELS]
    for c in ["width90", "abs_bias"]:
        keep = keep[keep[c] <= keep[c].min() * (1 + TIE)]
    return keep.wape.idxmin(), list(keep.index)


def stage_score(meta, events):
    """모델을 고르지 않고 가짜 축제 점수만 낸다. 어떤 매출 열이든 쓸 수 있다."""
    s = scores(load_placebo(events))
    s.to_csv(A.out / f"scores_{A.target}.csv", index=False, encoding="utf-8-sig")
    print(f"{A.target}: 축제 {s.event_id.nunique()}건의 공간 위약 점수 평균 (90% 폭과 편향은 로그)")
    print(s.assign(abs_bias=s.bias.abs()).groupby("model")[["width90", "abs_bias", "wape", "n"]].mean().round(4).to_string())


def stage_choose(meta, events):
    path = A.out / "choice.json"
    if path.exists():
        sys.exit(f"이미 모델을 정했습니다: {path.read_text(encoding='utf-8')}")
    if A.target != "amt_offline":
        sys.exit("모델은 전체 매출(amt_offline)로만 고릅니다")
    s = scores(load_placebo(events)).assign(abs_bias=lambda x: x.bias.abs())
    s["year"] = s.event_id.map(meta.year)
    s.to_csv(A.out / "scores_per_event.csv", index=False, encoding="utf-8-sig")
    num = ["width90", "abs_bias", "bias", "wape"]
    avg = s.groupby("model")[num].mean()
    print(avg.round(4).to_string(), "\n\n연도별 90% 폭\n",
          s.pivot_table(index="year", columns="model", values="width90").round(4).to_string())
    main, last = decide(avg)
    check = "ridge" if main == "lgbm" else "lgbm"
    path.write_text(json.dumps({"main": main, "check": check, "last_round": last, "n_events": len(events),
                                "scores": avg.round(5).to_dict("index"), "chosen_at": time.strftime("%F %T")},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n주 모델: {main} (마지막까지 남은 모델: {last}), 확인용: {check}")


def judge(e, sp, tp):
    """편향을 뺀 효과, 90% 구간(공간·시간 위약 중 넓은 쪽), 방향별 p(공간)."""
    adj, c = e - sp.mean(), sp - sp.mean()
    hi, lo = c.quantile(0.95), c.quantile(0.05)
    if len(tp):
        t = tp - tp.mean()
        hi, lo = max(hi, t.quantile(0.95)), min(lo, t.quantile(0.05))
    n = len(c)
    r = {"e_adj": adj, "lo90": adj - hi, "hi90": adj - lo,
         "p_up": (1 + (c >= adj).sum()) / (1 + n), "p_down": (1 + (c <= adj).sum()) / (1 + n)}
    r["verdict"] = ("증가" if r["lo90"] > 0 and r["p_up"] <= 0.05 else
                    "감소" if r["hi90"] < 0 and r["p_down"] <= 0.05 else "효과 불분명")
    return r


def stage_actual(meta, events):
    path = A.out / "choice.json"
    if not path.exists():
        sys.exit("choose로 모델을 먼저 정하세요")
    ch = json.loads(path.read_text(encoding="utf-8"))
    if ch["n_events"] < len(events):
        sys.exit(f"모델을 {ch['n_events']}건으로만 정했습니다. 전체로 다시 정하세요")
    use = [ch["main"], ch["check"]]
    pl = load_placebo(events)
    jobs = [(ev, "actual", f.at[ev, "main_dong"], f.at[ev, "main_dong"], f.at[ev, "start"], f.at[ev, "end"],
             donors_for(f.at[ev, "start"], f.at[ev, "end"], f.at[ev, "city"]), use) for ev in events]
    act = pd.DataFrame([x for rr in Parallel(n_jobs=A.jobs)(delayed(run_one)(*j) for j in jobs) for x in rr])
    rows = []
    for _, a in act.iterrows():
        q = pl[(pl.event_id == a.event_id) & (pl.model == a.model) & (pl.window == a.window)]
        sp, tp = q.e[q.ptype == "spatial"], q.e[q.ptype == "temporal"]
        role = {ch["main"]: "main", ch["check"]: "check"}.get(a.model, "did")
        if a.window != "fest" or role == "did":
            tp = tp.iloc[:0]  # 앞뒤 7일과 이중차분은 공간 위약만
        rows.append({**a.to_dict(), "role": role, "n_sp": len(sp), "n_tp": len(tp), **judge(a.e, sp, tp)})
    r = pd.DataFrame(rows)
    fest = r[r.window == "fest"].set_index(["event_id", "role"])
    out = meta.loc[events].copy()
    for role in ["main", "check", "did"]:
        x = fest.xs(role, level="role")
        for c in ["e_adj", "lo90", "hi90"]:
            out[f"{role}_{c}"] = np.expm1(x[c])  # 화면용 비율
        out[f"{role}_verdict"] = x.verdict
    for w in ["before", "after"]:
        x = r[(r.window == w) & (r.role == "main")].set_index("event_id")
        for c in ["e_adj", "lo90", "hi90"]:
            out[f"{w}_{c}"] = np.expm1(x[c])
    m = fest.xs("main", level="role")
    out["main_p_up"], out["main_p_down"], out["n_sp"], out["n_tp"] = m.p_up, m.p_down, m.n_sp, m.n_tp
    out["actual_sum"] = m.actual_sum
    out["pred_sum_adj"] = m.actual_sum / np.exp(m.e_adj)
    v = out.main_verdict.copy()
    v[(v != "효과 불분명") & (np.sign(out.main_e_adj) != np.sign(out.check_e_adj))] = "효과 불분명"
    out["verdict"] = v.where((out.n_sp >= MIN_SPATIAL) & (out.n_tp >= MIN_TEMPORAL), "검증 부족")
    out["method_differs"] = out.verdict.isin(["증가", "감소"]) & (out.did_verdict != out.verdict)
    if not A.events:  # 계산에서 뺀 회차도 이유와 함께 남긴다
        ex = meta[meta.excluded != ""]
        out = pd.concat([out, ex.assign(verdict="검증 부족")])
        out["method_differs"] = out.method_differs.eq(True)
    r.to_csv(A.out / f"actual_raw_{A.target}.csv", index=False, encoding="utf-8-sig")
    out.to_csv(A.out / f"effects_{A.target}.csv", encoding="utf-8-sig")
    print(out[["main_e_adj", "main_lo90", "main_hi90", "check_e_adj", "did_e_adj", "verdict", "method_differs"]]
          .round(3).to_string())


# ---------- 인접 동 ----------
NB_RAW = A.out / f"nearby_{A.nb}_{A.target}"
NB = {k: [x["admi_cty_no"] for x in v[A.nb] if x["admi_cty_no"] in city_of.index]  # 과천·이천은 여기서 빠진다
      for k, v in json.loads(NEIGHBORS.read_text(encoding="utf-8")).items()}


def fest_days(col):
    """축제가 열린 동(축제장 500m 안)과 날짜. 한 줄에 축제 하나."""
    x = pd.read_csv(FLAGS, dtype=str, parse_dates=["date"], encoding="utf-8-sig").dropna(subset=[col])
    return x.assign(event_id=x[col].str.split(";")).explode("event_id")[["date", "admi_cty_no", "event_id"]]


other = fest_days("event_ids_same")  # 장기 축제는 개최 동과 똑같이 입력 변수로 둔다


def members(host, s, e, own=None):
    """합칠 인접 동과 뺀 인접 동(이유). own: 자기 축제 id. 가짜 축제는 None이라 모든 축제를 본다."""
    lo, hi, need = s - D(days=7), min(e + D(days=7), DATES[-1]), max(s - D(days=365), DATES[0])
    fest = set(other.admi_cty_no[other.date.between(lo, hi) & (other.event_id != own)])
    sg = set() if A.keep_surge else surged(s, e) - SURGE_LABEL_ONLY
    keep, drop = [], {}
    for x in NB[host]:
        why = ("다른 축제" if x in fest else "급변" if x in sg else
               "카드 데이터 없음" if first_day[x] > need or last_day[x] < hi else "")
        if why:
            drop[x] = why
        else:
            keep.append(x)
    return keep, drop


def add_group(key, host, mem):
    """인접 동을 합친 가짜 동을 전역 표에 넣는다."""
    Y[key] = np.log1p(np.expm1(Y[mem]).sum(axis=1, skipna=False))
    festflag[key] = festflag[mem + [host]].max(axis=1)  # 개최 동의 지난 축제일도 학습에서 뺀다
    first_day[key], last_day[key] = first_day[mem].max(), last_day[mem].min()
    dong_rows[key] = dong_rows[host].assign(
        long_fest_main=pd.concat([dong_rows[x].long_fest_main for x in mem], axis=1).max(axis=1))


def drop_group(key):
    del Y[key], festflag[key], dong_rows[key], first_day[key], last_day[key]


def run_group(ev, ptype, host, s, e, donors, model, own=None):
    """인접 동 매출 합계를 동 하나처럼 run_one에 넣는다. pid는 (가짜) 개최 동."""
    mem, _ = members(host, s, e, own)
    if not mem:
        return []
    donors = [x for x in donors if x not in mem]  # 시 경계 너머 인접 동이 비교 동에 섞이지 않게
    key = "_nb"
    add_group(key, host, mem)
    try:
        rows = run_one(ev, ptype, host, key, s, e, donors, [model])
    finally:
        drop_group(key)
    return [{**x, "members": ";".join(mem)} for x in rows if x["model"] == model]


def nearby_ready():
    """모델을 정한 뒤에만 실행하고, 다른 조건의 결과가 섞이지 않게 막는다."""
    path = A.out / "choice.json"
    if not path.exists():
        sys.exit("choose로 모델을 먼저 정하세요")
    main = json.loads(path.read_text(encoding="utf-8"))["main"]
    code = "".join(inspect.getsource(x) for x in [members, add_group, run_group])
    now = {**STAMP, "neighbors": sha(NEIGHBORS), "festival_flags": sha(FLAGS), "nb": A.nb, "main": main,
           "nearby_core": hashlib.sha256(code.encode()).hexdigest()[:16]}
    path = NB_RAW / "stamp.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in now if old.get(k) != now[k]]
        if diff:
            sys.exit(f"[{A.stage}] {NB_RAW}의 결과와 {diff}가 다릅니다. 새 폴더를 쓰세요")
    elif A.stage == "nearby-placebo":
        NB_RAW.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        sys.exit("nearby-placebo를 먼저 돌리세요")
    return main


def stage_nearby_placebo(meta, events):
    main, t0, rows = nearby_ready(), time.time(), []
    for ev, r in f.iterrows():  # 80회차의 구성 동 (매출은 보지 않음)
        mem, drop = members(r.main_dong, r.start, r.end, ev)
        rows.append({"event_id": ev, "n_all": len(NB[r.main_dong]), "n_used": len(mem), "used": ";".join(mem),
                     "dropped": ";".join(f"{k}:{v}" for k, v in drop.items())})
        if mem:
            add_group("_nb", r.main_dong, mem)
            rows[-1]["n_train"] = len(train_dates(r.start, "_nb"))
            rows[-1]["missing"] = bool(Y.loc[r.start:r.end, "_nb"].isna().any())
            drop_group("_nb")
    pd.DataFrame(rows).to_csv(NB_RAW / "members.csv", index=False, encoding="utf-8-sig")
    with Parallel(n_jobs=A.jobs) as par:
        for i, ev in enumerate(events, 1):
            path, r = NB_RAW / f"{ev}.csv", f.loc[ev]
            if path.exists() or not members(r.main_dong, r.start, r.end, ev)[0]:
                continue
            pool = donors_for(r.start, r.end, r.city)
            out = pd.DataFrame([x for rr in par(
                delayed(run_group)(ev, "spatial", x, r.start, r.end,
                                   [y for y in pool if city_of[y] != city_of[x]], main) for x in pool) for x in rr])
            tmp = path.with_suffix(".tmp")
            out.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(path)
            print(f"{i}/{len(events)} {ev}: {out.pid.nunique()}개, 누적 {(time.time() - t0) / 60:.1f}분", flush=True)


def nearby_pairs(host, nb, pl_host, pl_nb):
    """개최 동과 인접 동을 짝지은 실제 표와 가짜 축제 표. 순증은 모델을 새로 돌리지 않고 실제끼리, 예측끼리 더해 구한다.

    네 표 모두 주 모델 행만 받는다. 가짜 축제도 같은 가짜 개최 동끼리 합쳐 구간을 만든다.
    """
    on, val = ["event_id", "window"], ["actual_sum", "pred_sum"]
    act = host[on + val].merge(nb[on + val + ["members", "n_days"]], on=on, suffixes=("_h", "_n"))
    pl = pl_host[on + ["pid"] + val].merge(pl_nb[on + ["pid"] + val], on=on + ["pid"], suffixes=("_h", "_n"))
    for x in [act, pl]:
        x["e_nearby"] = np.log(x.actual_sum_n / x.pred_sum_n)
        x["e_net"] = np.log((x.actual_sum_h + x.actual_sum_n) / (x.pred_sum_h + x.pred_sum_n))
    return act, pl


def nearby_effects(host, nb, pl_host, pl_nb):
    """축제마다 인접 동 효과와 순증을 판정한다."""
    act, pl = nearby_pairs(host, nb, pl_host, pl_nb)
    rows = []
    for _, a in act.iterrows():
        q = pl[(pl.event_id == a.event_id) & (pl.window == a.window)]
        row = {**{k: a[k] for k in ["event_id", "window", "n_days", "members"]}, "n_members": len(a.members.split(";")),
               "size_ratio": a.pred_sum_n / a.pred_sum_h, "n_sp": len(q)}
        for unit, actual in [("nearby", a.actual_sum_n), ("net", a.actual_sum_h + a.actual_sum_n)]:
            sp = q[f"e_{unit}"]
            sp = sp[np.isfinite(sp)]
            j = judge(a[f"e_{unit}"], sp, sp.iloc[:0])
            for c in ["e_adj", "lo90", "hi90"]:
                row[f"{unit}_{c}"] = np.expm1(j[c])
                row[f"{unit}_won_{c}"] = actual * (1 - np.exp(-j[c]))  # 실제 − 축제가 없었을 때의 매출
            word = {"증가": "늘었다", "감소": "줄었다"}.get(j["verdict"], "구분 안 됨")
            row[f"{unit}_verdict"] = word if len(sp) >= MIN_SPATIAL and np.isfinite(j["e_adj"]) else "검증 부족"
        rows.append(row)
    return pd.DataFrame(rows)


def stage_nearby_actual(meta, events):
    main, path = nearby_ready(), A.out / f"actual_raw_{A.target}.csv"
    if not path.exists():
        sys.exit("actual을 먼저 돌리세요")
    none = [ev for ev in events if not members(f.at[ev, "main_dong"], f.at[ev, "start"], f.at[ev, "end"], ev)[0]]
    use = [ev for ev in events if ev not in none]
    miss = [ev for ev in use if not (NB_RAW / f"{ev}.csv").exists()]
    if miss:
        sys.exit(f"인접 동의 가짜 축제 계산이 덜 끝났습니다: {len(miss)}건 남음 (예: {miss[0]})")
    host = pd.read_csv(path)
    host = host[host.role == "main"]
    if set(use) - set(host.event_id):
        sys.exit("actual 결과에 없는 축제가 있습니다. actual을 같은 --events로 다시 돌리세요")
    pl_nb = pd.concat([pd.read_csv(NB_RAW / f"{ev}.csv", dtype={"pid": str}) for ev in use])
    pl_host = load_placebo(use)
    pl_host = pl_host[(pl_host.model == main) & (pl_host.ptype == "spatial")]
    nb = pd.DataFrame([x for rr in Parallel(n_jobs=A.jobs)(
        delayed(run_group)(ev, "actual", f.at[ev, "main_dong"], f.at[ev, "start"], f.at[ev, "end"],
                           donors_for(f.at[ev, "start"], f.at[ev, "end"], f.at[ev, "city"]), main, ev)
        for ev in use) for x in rr])
    out = nearby_effects(host, nb, pl_host, pl_nb)
    out = pd.concat([out, pd.DataFrame({"event_id": none, "window": "fest", "n_members": 0,
                                        "nearby_verdict": "인접 동 없음", "net_verdict": "인접 동 없음"})])
    nb.to_csv(A.out / f"nearby_raw_{A.nb}_{A.target}.csv", index=False, encoding="utf-8-sig")
    out.to_csv(A.out / f"nearby_effects_{A.nb}_{A.target}.csv", index=False, encoding="utf-8-sig")
    print(out[out.window == "fest"][["event_id", "n_members", "nearby_e_adj", "nearby_lo90", "nearby_hi90",
                                     "nearby_verdict", "net_e_adj", "net_lo90", "net_hi90", "net_verdict"]]
          .round(3).to_string(index=False))


# ---------- 여러 축제의 평균 ----------
def fake_means(pools, dong, rng):
    """가짜 평균. pools: 축제 → 평균을 뺀 가짜 효과(index=가짜 동). 개최 동이 같은 축제에는 되도록 같은 가짜 동을 쓴다."""
    total = np.zeros(N_BOOT)
    for d in sorted({dong[e] for e in pools}):
        evs = [e for e in pools if dong[e] == d]
        ids = sorted(set().union(*[pools[e].index for e in evs]))
        pick = rng.integers(len(ids), size=N_BOOT)
        for e in evs:
            v = pools[e].reindex(ids).values[pick]
            no = np.isnan(v)  # 그 해 비교 동에 없으면 그 축제의 가짜 동에서 다시 뽑는다
            v[no] = rng.choice(pools[e].values, no.sum())
            total += v
    return total / len(pools)


def group_mean(e, pools, dong):
    """로그 효과의 평균과 90% 구간. 가짜 평균과 표본 구간 중 방향마다 넓은 쪽을 쓴다."""
    rng = np.random.default_rng(SEED)
    m = e.mean()
    fake = fake_means(pools, dong, rng)
    g = e.groupby([dong[x] for x in e.index]).agg(["sum", "size"]).values  # 개최 동을 한 덩어리로 다시 뽑는다
    k = rng.integers(len(g), size=(N_BOOT, len(g)))
    boot = g[k, 0].sum(axis=1) / g[k, 1].sum(axis=1)
    f_lo, f_hi = m - np.quantile(fake, 0.95), m - np.quantile(fake, 0.05)
    b_lo, b_hi = np.quantile(boot, [0.05, 0.95])
    lo, hi = min(f_lo, b_lo), max(f_hi, b_hi)
    out = {"mean": m, "lo90": lo, "hi90": hi, "fake_lo90": f_lo, "fake_hi90": f_hi, "boot_lo90": b_lo, "boot_hi90": b_hi}
    return {**{c: np.expm1(v) for c, v in out.items()}, "n_dongs": len(g),
            "verdict": "평균적으로 늘었다" if lo > 0 else "평균적으로 줄었다" if hi < 0 else "구분 안 됨"}


def center(e, q):
    """축제별 효과(e)와 가짜 효과(q: 축제 → 값)에서 가짜 축제 평균을 뺀다. 쓸 수 없는 축제는 뺀다."""
    ok = [ev for ev in e.index if np.isfinite(e[ev]) and len(q.get(ev, ())) >= MIN_SPATIAL]
    return pd.Series({ev: e[ev] - q[ev].mean() for ev in ok}, dtype=float), {ev: q[ev] - q[ev].mean() for ev in ok}


def average_table(meta, act, pl):
    """act, pl: event_id · unit · e (pl은 pid도). 축제마다 가짜 축제 평균을 뺀 뒤 묶음별로 평균한다."""
    dong = f.main_dong.to_dict()
    kind = meta.type
    groups = {"주말 단발형 (중심)": lambda x: kind[x] == "주말 단발형", "전체": lambda x: True,
              "연휴·주간형 (표본 적음)": lambda x: kind[x] != "주말 단발형",
              "주말 단발형, 대표 5건 제외": lambda x: kind[x] == "주말 단발형" and x not in REP5,
              "전체, 대표 5건 제외": lambda x: x not in REP5}
    rows = []
    for unit, a in act.groupby("unit", sort=False):
        q = pl[(pl.unit == unit) & np.isfinite(pl.e)]
        q = {ev: g.set_index("pid").e for ev, g in q.groupby("event_id")}
        e = a.set_index("event_id").e
        adj, q = center(e, q)
        out = sorted(set(e.index) - set(adj.index))
        if out:
            print(f"[{unit}] 평균에서 뺀 축제: {out}")
        for name, keep in groups.items():
            use = [ev for ev in adj.index if keep(ev)]
            if len(use) > 1:
                rows.append({"unit": unit, "group": name, "n_events": len(use),
                             **group_mean(adj[use], {ev: q[ev] for ev in use}, dong)})
    return pd.DataFrame(rows)


def stage_average(meta, events):
    path = A.out / f"actual_raw_{A.target}.csv"
    if not path.exists():
        sys.exit("actual을 먼저 돌리세요")
    host = pd.read_csv(path)
    if set(events) - set(host.event_id):
        sys.exit(f"actual 결과에 없는 축제가 있습니다: {len(set(events) - set(host.event_id))}건")
    host = host[host.event_id.isin(events)]
    pl = load_placebo(events)
    pl = pl[pl.ptype == "spatial"]
    act_all, pl_all = [], []

    def put(unit, a, q, col="e"):
        act_all.append(a[["event_id"]].assign(unit=unit, e=a[col]))
        pl_all.append(q[["event_id", "pid"]].assign(unit=unit, e=q[col]))

    for role, win, unit in [("main", "fest", "개최 동"), ("check", "fest", "개최 동 (확인용 모델)"), ("did", "fest", "개최 동 (이중차분)"),
                            ("main", "before", "개최 동 앞 7일"), ("main", "after", "개최 동 뒤 7일")]:
        a = host[(host.role == role) & (host.window == win)]
        put(unit, a, pl[(pl.model == a.model.iloc[0]) & (pl.window == win)])
    path = A.out / f"nearby_raw_{A.nb}_{A.target}.csv"
    if path.exists():
        main = nearby_ready()
        nb = pd.read_csv(path)
        nb = nb[nb.event_id.isin(events)]
        none = [ev for ev in events
                if not members(f.at[ev, "main_dong"], f.at[ev, "start"], f.at[ev, "end"], ev)[0]]
        miss = set(events) - set(none) - set(nb.event_id)
        if miss:
            sys.exit(f"nearby-actual 결과에 없는 축제가 있습니다: {len(miss)}건")
        print(f"인접 동 없음 (인접 동 · 순증 평균에서 뺌): {none}")
        pl_nb = pd.concat([pd.read_csv(NB_RAW / f"{ev}.csv", dtype={"pid": str}) for ev in nb.event_id.unique()])
        a, q = nearby_pairs(host[host.role == "main"], nb, pl[pl.model == main], pl_nb)
        a, q = a[a.window == "fest"], q[q.window == "fest"]
        put("개최 동 (인접 동 있는 축제만)", a.assign(e=np.log(a.actual_sum_h / a.pred_sum_h)),
            q.assign(e=np.log(q.actual_sum_h / q.pred_sum_h)))
        put("인접 동 합계", a, q, "e_nearby")
        put("순증 (개최 동 + 인접 동)", a, q, "e_net")
    else:
        print("인접 동 결과가 없어 개최 동만 평균합니다")
    t = average_table(meta, pd.concat(act_all), pd.concat(pl_all))
    out = A.out / f"average_{A.nb}_{A.target}.csv"
    t.to_csv(out, index=False, encoding="utf-8-sig")
    print(t[["unit", "group", "n_events", "n_dongs", "mean", "lo90", "hi90", "verdict"]].round(3).to_string(index=False))


# ---------- 전후 비교 ----------
def naive(sales, s, e):
    """전후 비교 세 가지 (비율, 동마다). 매출이 없는 날이 있으면 NaN."""
    fest = sales.loc[s:e].mean(skipna=False)
    week = D(days=7 * int(np.ceil(((e - s).days + 1) / 7)))  # 축제와 겹치지 않는 가장 가까운 주
    base = {"pre7": sales.loc[s - D(days=7): s - D(days=1)], "week": sales.loc[s - week: e - week],
            "pre28": sales.loc[s - D(days=28): s - D(days=1)]}
    want = {"pre7": 7, "week": (e - s).days + 1, "pre28": 28}
    return pd.DataFrame({k: (fest / v.mean(skipna=False) - 1) if len(v) == want[k] else np.nan
                         for k, v in base.items()}).replace([np.inf, -np.inf], np.nan)


def median_ci(x, dong):
    """중앙값의 90% 구간. 개최 동을 한 덩어리로 다시 뽑는다."""
    rng = np.random.default_rng(SEED)
    g = [v.values for _, v in x.groupby([dong[ev] for ev in x.index])]
    boot = [np.median(np.concatenate([g[i] for i in rng.integers(len(g), size=len(g))])) for _ in range(N_BOOT)]
    return x.median(), *np.quantile(boot, [0.05, 0.95])


def prepost_words(med, lo, hi, size, others):
    text = (f"전후 비교는 효과를 보통 {med * 100:.1f}%p 부풀립니다" if lo > 0 else
            f"전후 비교는 효과를 보통 {-med * 100:.1f}%p 작게 봅니다" if hi < 0 else
            f"전후 비교는 축제마다 다른 방향으로, 보통 {size * 100:.1f}%p 빗나갑니다")
    return text + (". 비교 방식에 따라 달라집니다" if any(o * med < 0 for o in others) else "")


def prepost_result(host, pl, effect):
    """host: 축제별 전후 비교, pl: 가짜 축제의 전후 비교(event_id·pre7…), effect: 주 모델의 효과(비율)."""
    dong = f.main_dong.to_dict()
    t = host.assign(effect=effect)
    for k in ["pre7", "week", "pre28"]:
        t[f"diff_{k}"] = t[k] - t.effect
    x = t.diff_pre7.dropna()
    if len(x) < len(t):
        print(f"전후 비교를 못 구한 축제: {sorted(set(t.index) - set(x.index))}")
    med, lo, hi = median_ci(x, dong)
    size = x.abs().median()
    y = x[~x.index.isin(REP5)]
    g = pl.dropna().groupby("event_id")
    out = {"n": len(x), "median": med, "lo90": lo, "hi90": hi, "abs_median": size, "min": x.min(), "max": x.max(),
           "median_week": t.diff_week.median(), "median_pre28": t.diff_pre28.median(),
           "text": prepost_words(med, lo, hi, size, [t.diff_week.median(), t.diff_pre28.median()]),
           "without_rep5": dict(zip(["n", "median", "lo90", "hi90"], [len(y), *median_ci(y, dong)])) if len(y) else None,
           "fake": {k: {"width90": float((g[k].quantile(0.95) - g[k].quantile(0.05)).mean()),
                        "abs_median": float(g[k].apply(lambda v: v.abs().median()).mean())}
                    for k in ["pre7", "week", "pre28", "model"]}}
    return t, json.loads(json.dumps(out, default=float))


def stage_prepost(meta, events):
    path = A.out / f"effects_{A.target}.csv"
    if not path.exists():
        sys.exit("actual을 먼저 돌리세요")
    eff = pd.read_csv(path, index_col="event_id").main_e_adj
    if set(events) - set(eff.index):
        sys.exit(f"actual 결과에 없는 축제가 있습니다: {len(set(events) - set(eff.index))}건")
    main = json.loads((A.out / "choice.json").read_text(encoding="utf-8"))["main"]
    q = load_placebo(events)
    q = q[(q.model == main) & (q.ptype == "spatial") & (q.window == "fest")]
    sales, host, fake = np.expm1(Y), {}, []
    for ev in events:
        n = naive(sales, f.at[ev, "start"], f.at[ev, "end"])
        host[ev] = n.loc[f.at[ev, "main_dong"]]
        e = q[q.event_id == ev].set_index("pid").e
        fake.append(n.loc[e.index].assign(event_id=ev, model=np.expm1(e - e.mean())))  # 같은 가짜 축제에서 비교
    t, out = prepost_result(pd.DataFrame(host).T, pd.concat(fake), eff[events])
    t.to_csv(A.out / f"prepost_{A.target}.csv", index_label="event_id", encoding="utf-8-sig")
    (A.out / f"prepost_{A.target}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


# ---------- 흔들림 확인 ----------
def host_effects(folder, events, main):
    """개최 동의 축제 기간 효과와 가짜 축제 (주 모델, 가짜 축제 평균을 뺀 값)."""
    a = pd.read_csv(folder / f"actual_raw_{A.target}.csv")
    a = a[(a.role == "main") & (a.window == "fest")].set_index("event_id")
    if set(events) - set(a.index) or set(a.model) != {main}:
        sys.exit(f"{folder}의 actual 결과가 덜 됐거나 주 모델이 다릅니다")
    q = {}
    for ev in events:
        x = pd.read_csv(folder / f"placebo_{A.target}/{ev}.csv", dtype={"pid": str})
        x = x[(x.model == main) & (x.ptype == "spatial") & (x.window == "fest")].set_index("pid").e
        q[ev] = x[np.isfinite(x)]
    return center(a.e[events], q)


def robust_table(meta, adj, q, other=None):
    """조건마다 평균을 다시 구한다. other: 급변 동을 빼지 않은 (adj, q)."""
    dong = f.main_dong.to_dict()
    weak = pd.read_csv(A.overlap, encoding="utf-8-sig")
    weak = weak.event_id[weak["혜택등급"].isin(["C", "확인 못 함"])]  # 혜택률이 추정이거나 모름
    assert len(weak) == 19 and set(weak) <= set(f.index)
    long = fest_days("long_event_ids_same")
    with_long = {ev for ev, r in f.iterrows()
                 if ((long.admi_cty_no == r.main_dong) & long.date.between(r.start, r.end)).any()}
    drops = {"기준": set(), "지역화폐 혜택률이 추정·모름인 축제 제외": set(weak),
             "2022년 축제 제외": set(meta.index[meta.year == 2022]), "장기 축제와 겹친 축제 제외": with_long,
             "개최 동이 급변한 축제 제외": set(meta.index[meta.host_surge]), "대표 5건 제외": REP5}
    rows = []
    for group in ["주말 단발형", "전체"]:
        base = [ev for ev in adj.index if group == "전체" or meta.type[ev] == group]
        cases = [(name, adj, q, [ev for ev in base if ev not in drop]) for name, drop in drops.items()]
        if other:
            cases.append(("비교 동에서 급변 동을 빼지 않음", *other, [ev for ev in base if ev in other[0].index]))
        for name, a, p, use in cases:
            if len(use) > 1:
                rows.append({"group": group, "case": name, "n_events": len(use), "n_dropped": len(base) - len(use),
                             **group_mean(a[use], {ev: p[ev] for ev in use}, dong)})
    t = pd.DataFrame(rows)
    first = t[t.case == "기준"].set_index("group")
    t["change"] = t["mean"] - t.group.map(first["mean"])
    t["verdict_changed"] = t.verdict != t.group.map(first.verdict)
    return t


def stage_robust(meta, events):
    if not (A.out / f"actual_raw_{A.target}.csv").exists():
        sys.exit("actual을 먼저 돌리세요")
    main = json.loads((A.out / "choice.json").read_text(encoding="utf-8"))["main"]
    other = None
    if A.other:
        old = json.loads((A.other / f"stamp_{A.target}.json").read_text(encoding="utf-8"))
        diff = [k for k in STAMP if old.get(k) != STAMP[k]]
        if diff != ["keep_surge"]:
            sys.exit(f"--other는 keep_surge만 달라야 합니다. 다른 항목: {diff}")
        other = host_effects(A.other, events, main)
    t = robust_table(meta, *host_effects(A.out, events, main), other)
    t.to_csv(A.out / f"robust_{A.target}.csv", index=False, encoding="utf-8-sig")
    print(t[["group", "case", "n_events", "n_dropped", "mean", "lo90", "hi90", "change", "verdict", "verdict_changed"]]
          .round(3).to_string(index=False))


# ---------- 기간을 나눠 보기 ----------
def stage_split(meta, events):
    path, (ev, k) = A.out / f"actual_raw_{A.target}.csv", SPLIT
    if not path.exists():
        sys.exit("actual을 먼저 돌리세요")
    a = pd.read_csv(path)
    a = a[(a.event_id == ev) & (a.role == "main") & (a.window == "fest")].iloc[0]
    q = load_placebo([ev])
    q = q[(q.model == a.model) & (q.ptype == "spatial") & (q.window == "fest")]
    rows = []
    for name, part in [("9/27~30", slice(None, k)), ("10/1~4", slice(k, None))]:
        def e(x):
            real, pred = (np.array(x[c].split(";"), dtype=float)[part].sum() for c in ["actual_days", "pred_days"])
            return np.log(real / pred)
        sp = q.apply(e, axis=1)
        j = judge(e(a), sp[np.isfinite(sp)], sp.iloc[:0])  # 공간 위약만
        rows.append({"event_id": ev, "period": name, **{c: np.expm1(j[c]) for c in ["e_adj", "lo90", "hi90"]},
                     "p_up": j["p_up"], "p_down": j["p_down"], "verdict": j["verdict"]})
    t = pd.DataFrame(rows)
    t.to_csv(A.out / f"split_{A.target}.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    same_run(A.stage)
    M = make_meta()
    M.to_csv(A.out / f"meta_{A.target}.csv", encoding="utf-8-sig")
    EV = picked(M)
    print(f"{A.stage}: {len(EV)}건, 제외 {M.excluded[M.excluded != ''].to_dict()}, "
          f"비교 동 최소 {M.n_pool.min()}, 시간 위약 최소 {M.n_temporal.min()}, "
          f"개최 동 급변 {M.index[M.host_surge].tolist()}", flush=True)
    {"placebo": stage_placebo, "score": stage_score, "choose": stage_choose, "actual": stage_actual,
     "nearby-placebo": stage_nearby_placebo, "nearby-actual": stage_nearby_actual,
     "average": stage_average, "prepost": stage_prepost, "robust": stage_robust,
     "split": stage_split}[A.stage](M, EV)
