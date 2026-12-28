# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
실험 1: 공식 PR #24 Ridge와 동일한 79회차 가짜 축제 조건에서
'지역화폐(+모름 표시 열)'만 단독 추가했을 때의 성능 변화 검증.

실행 예 (저장소 루트 폴더에서):
  uv run analysis/exp_localpay_official_79.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SURGE_LABEL_ONLY = {"41194550", "41111598"}
MIN_TRAIN, TOPK = 120, 10
D = pd.Timedelta


def load_data(panel_path: Path, fest_path: Path, surge_path: Path):
    cols = [
        "date", "admi_cty_no", "city", "has_card_data", "dow",
        "ta_avg_f", "rn_day_f", "is_heavy_rain",
        "fest_main", "long_fest_main", "is_clean_control_fest_only",
        "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025",
        "incentive_pct", "charge_limit_manwon", "cashback_pct",
        "amt_offline",
    ]
    p = pd.read_csv(panel_path, usecols=cols, dtype={"admi_cty_no": str}, parse_dates=["date"], encoding="utf-8-sig")
    p = p[~p.city.isin(["과천", "이천"])]
    city_of = p.drop_duplicates("admi_cty_no").set_index("admi_cty_no").city

    def wide(c):
        return p.pivot(index="date", columns="admi_cty_no", values=c)

    card = wide("has_card_data").fillna(0).astype(bool)
    Y = np.log1p(wide("amt_offline").where(card).clip(lower=0))
    clean = wide("is_clean_control_fest_only").fillna(0)
    festflag = wide("fest_main").fillna(0)
    DATES = Y.index
    CAL = p.drop_duplicates("date").set_index("date")[
        ["dow", "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]
    ].reindex(DATES)
    dong_rows = {
        k: g.set_index("date").reindex(DATES)
        for k, g in p[["date", "admi_cty_no", "ta_avg_f", "rn_day_f", "is_heavy_rain", "long_fest_main",
                       "incentive_pct", "charge_limit_manwon", "cashback_pct"]].groupby("admi_cty_no")
    }
    first_day, last_day = card.idxmax(), card[::-1].idxmax()

    f = pd.read_csv(fest_path, dtype={"main_dong": str}, parse_dates=["start", "end"])
    f = f[(f.days <= 10) & ~f.city.isin(["과천", "이천"])].set_index("event_id")

    surge = pd.read_csv(surge_path, dtype={"admi_cty_no": str})
    surge["lo"] = pd.to_datetime(surge.start_month + "-01")
    surge["hi"] = pd.to_datetime(surge.end_month + "-01") + pd.offsets.MonthEnd(0)

    own_mask = {}
    for d in Y.columns:
        m = festflag[d].values.astype(bool)
        out = m.copy()
        for k in range(1, 8):
            out[k:] |= m[:-k]
            out[:-k] |= m[k:]
        own_mask[d] = out

    return {
        "Y": Y, "clean": clean, "DATES": DATES, "CAL": CAL, "dong_rows": dong_rows,
        "city_of": city_of, "first_day": first_day, "last_day": last_day,
        "f": f, "surge": surge, "own_mask": own_mask,
    }


def fit_ridge_official(Xtr, ytr, Xpr):
    sc = StandardScaler().fit(Xtr)
    return RidgeCV(alphas=np.logspace(-3, 3, 13), cv=TimeSeriesSplit(5)).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xpr))


def eval_event(ctx, ev):
    Y, clean, DATES, CAL, dong_rows = ctx["Y"], ctx["clean"], ctx["DATES"], ctx["CAL"], ctx["dong_rows"]
    city_of, first_day, last_day, surge, own_mask = ctx["city_of"], ctx["first_day"], ctx["last_day"], ctx["surge"], ctx["own_mask"]
    r = ctx["f"].loc[ev]
    s, e = r.start, r.end

    def train_dates(d):
        lo = max(s - D(days=365), first_day[d])
        t = DATES[(DATES >= lo) & (DATES <= s - D(days=8)) & ~own_mask[d]]
        return t[Y[d].loc[t].notna().values]

    if len(train_dates(r.main_dong)) < MIN_TRAIN:
        return []

    lo_w, hi_w = s - D(days=7), min(e + D(days=7), DATES[-1])
    w = clean.loc[lo_w:hi_w]
    need = max(s - D(days=365), DATES[0])
    drop = set(surge.admi_cty_no[(surge.lo <= e + D(days=7)) & (surge.hi >= s - D(days=365))]) - SURGE_LABEL_ONLY
    pool = [x for x in w.columns[(w.min() == 1).values]
            if city_of[x] != r.city and first_day[x] <= need and last_day[x] >= hi_w and x not in drop]
    pr = DATES[(DATES >= s) & (DATES <= e)]
    rows = []

    for x in pool:
        tr = train_dates(x)
        if len(tr) < MIN_TRAIN or Y.loc[s:e, x].isna().any():
            continue
        donors = [y for y in pool if city_of[y] != city_of[x]]
        use = tr.append(pr)
        dn = Y.loc[use, donors]
        dn = dn.loc[:, dn.notna().all().values]
        ytr = Y.loc[tr, x]
        top = list(dn.loc[tr].corrwith(ytr).sort_values(ascending=False).index[:TOPK])
        X_base = pd.DataFrame(index=use)
        X_base["donor_med"], X_base["donor_mean"] = dn.median(axis=1), dn.mean(axis=1)
        for i, c in enumerate(top):
            X_base[f"top{i}"] = dn[c]
        cal, dr = CAL.loc[use], dong_rows[x].loc[use]
        for k in range(7):
            X_base[f"dow{k}"] = (cal.dow.values == k).astype(float)
        for c in ["is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]:
            X_base[c] = cal[c].fillna(0).astype(float).values
        X_base["ta"] = dr.ta_avg_f.astype(float).values
        X_base["rn"] = np.log1p(dr.rn_day_f.astype(float).clip(lower=0)).values
        X_base["heavy"] = dr.is_heavy_rain.fillna(0).astype(float).values
        X_base["longfest"] = dr.long_fest_main.fillna(0).astype(float).values
        X_base = X_base.fillna(X_base.loc[tr].median())

        n_tr = len(tr)
        act = np.expm1(Y.loc[pr, x].values)
        a_sum = float(act.sum())
        if not np.isfinite(a_sum) or a_sum <= 0:
            continue

        # 지역화폐 혜택률 + 모름 표시 열
        inc_raw = dr.incentive_pct.astype(float)
        inc_med = float(inc_raw.iloc[:n_tr].median()) if inc_raw.iloc[:n_tr].notna().any() else 0.0
        X_inc = X_base.copy()
        X_inc["inc_pct"] = inc_raw.fillna(inc_med).values
        X_inc["inc_missing"] = inc_raw.isna().astype(float).values

        # 지역화폐 전체 (혜택률 + 충전한도 + 캐시백 + 각 모름 열)
        lim_raw = dr.charge_limit_manwon.astype(float)
        lim_med = float(lim_raw.iloc[:n_tr].median()) if lim_raw.iloc[:n_tr].notna().any() else 0.0
        X_lp = X_inc.copy()
        X_lp["chg_limit"] = lim_raw.fillna(lim_med).values
        X_lp["chg_limit_missing"] = lim_raw.isna().astype(float).values
        X_lp["cashback_pct"] = dr.cashback_pct.fillna(0.0).astype(float).values

        cut = int(n_tr * 0.8)
        for name, Xdf in [
            ("01_official_ridge_pr24", X_base),
            ("02_official_plus_incentive_miss", X_inc),
            ("03_official_plus_localpay_full", X_lp),
        ]:
            Xtr_v, Xpr_v, y_v = Xdf.iloc[:n_tr].values, Xdf.iloc[n_tr:].values, ytr.values
            ho = fit_ridge_official(Xtr_v[:cut], y_v[:cut], Xtr_v[cut:])
            res = y_v[cut:] - ho
            smear = float(np.mean(np.exp(res - res.mean())))
            pred = np.expm1(fit_ridge_official(Xtr_v, y_v, Xpr_v)) * smear
            q_sum = float(pred.sum())
            if np.isfinite(q_sum) and q_sum > 0:
                rows.append((ev, name, a_sum, q_sum, float(np.abs(act - pred).sum()), float(np.log(a_sum / q_sum))))
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="공식 PR #24 Ridge 기준 지역화폐 단독 추가 검증")
    DATA = Path("data")
    ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
    ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
    ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    for pth in [args.panel, args.festivals, args.surge]:
        if not pth.exists():
            sys.exit(f"입력 파일이 없습니다: {pth}")

    t0 = time.time()
    ctx = load_data(args.panel, args.festivals, args.surge)
    events = list(ctx["f"].index)
    res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(eval_event)(ctx, ev) for ev in events)
    df = pd.DataFrame([r for sub in res_lists for r in sub], columns=["event_id", "model", "actual_sum", "pred_sum", "abs_err_sum", "e"])
    print(f"Done in {time.time() - t0:.1f}s, Events: {df.event_id.nunique()}", flush=True)

    g = df.groupby(["event_id", "model"])
    sc = pd.DataFrame({
        "n": g.size(),
        "width90": g.e.quantile(0.95) - g.e.quantile(0.05),
        "bias": g.e.mean(),
        "wape": g.abs_err_sum.sum() / g.actual_sum.sum(),
    }).reset_index()
    sc["abs_bias"] = sc["bias"].abs()
    summary = sc.groupby("model")[["width90", "abs_bias", "bias", "wape", "n"]].mean()
    base_w = summary.loc["01_official_ridge_pr24", "width90"]
    summary["vs_official_%"] = (summary["width90"] / base_w - 1.0) * 100
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
