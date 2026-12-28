# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
실험 2: 100% 사전 데이터 전용(Leak-Free) Ridge 단계별 개선 검증 (79회차 공간 위약).
  - 전체 클린 비교 동 투입 (~185개 L2 축소): 0.2476 -> 0.2278
  - 2단계 Huber IRLS + 전체 사전 기간: -> 0.2248
  - Adaptive Ridge + Two-Scale 28일 국소 레벨 보정: -> 0.2204 (단일) / 0.2198 (블렌드)

실행 예 (저장소 루트 폴더에서):
  uv run analysis/exp_ridge_pre_ablation_79.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

SURGE_LABEL_ONLY = {"41194550", "41111598"}
MIN_TRAIN = 120
ALPHAS = np.logspace(-1, 5, 19)
D = pd.Timedelta


def fast_ridge_gcv_full(Xtr, ytr, Xpr, sw=None, feat_scale=None, irls_steps=0, huber_k=2.0):
    n = len(ytr)
    w = np.ones(n, dtype=float) if sw is None else (sw / np.mean(sw))
    w_sum = w.sum()
    x_mean = (w[:, None] * Xtr).sum(axis=0) / w_sum
    x_var = (w[:, None] * (Xtr - x_mean) ** 2).sum(axis=0) / w_sum
    x_std = np.where(x_var > 1e-12, np.sqrt(x_var), 1.0)

    Xtr_s = (Xtr - x_mean) / x_std
    Xpr_s = (Xpr - x_mean) / x_std
    if feat_scale is not None:
        Xtr_s = Xtr_s * feat_scale[None, :]
        Xpr_s = Xpr_s * feat_scale[None, :]

    def solve_once(cur_w):
        cw = cur_w / np.mean(cur_w)
        cw_sum = cw.sum()
        ym = (cw * ytr).sum() / cw_sum
        xm = (cw[:, None] * Xtr_s).sum(axis=0) / cw_sum
        sw_sq = np.sqrt(cw)
        A = (Xtr_s - xm) * sw_sq[:, None]
        yc = (ytr - ym) * sw_sq
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        s2 = s ** 2
        uty = U.T @ yc
        yc_norm2 = float(np.dot(yc, yc))
        proj_norm2 = float(np.dot(uty, uty))
        perp_norm2 = max(0.0, yc_norm2 - proj_norm2)

        best_gcv, best_al = np.inf, ALPHAS[len(ALPHAS) // 2]
        for al in ALPHAS:
            shrink = s2 / (s2 + al)
            df_eff = 1.0 + shrink.sum()
            if df_eff >= n - 1:
                continue
            resid2 = perp_norm2 + float(np.sum(((1.0 - shrink) * uty) ** 2))
            gcv = resid2 / ((n - df_eff) ** 2)
            if gcv < best_gcv:
                best_gcv, best_al = gcv, al
        coef = Vt.T @ ((s / (s2 + best_al)) * uty)
        return ym + (Xtr_s - xm) @ coef, ym + (Xpr_s - xm) @ coef

    pred_tr, pred_pr = solve_once(w)
    cur_w = w
    for _ in range(irls_steps):
        r = ytr - pred_tr
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        abs_r = np.abs(r)
        cur_w = w * np.where(abs_r <= huber_k * mad, 1.0, (huber_k * mad) / abs_r)
        pred_tr, pred_pr = solve_once(cur_w)
    return pred_tr, pred_pr


def recalibrate_intercept(pred_tr, ytr, pred_pr, tr_i, s_idx, rec_hl=28.0, shrink=0.85):
    res = ytr - pred_tr
    age = (s_idx - tr_i).astype(float)
    rw = np.exp(-np.log(2.0) * (age - 8.0) / rec_hl)
    mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
    res_c = np.clip(res, np.median(res) - 2.5 * mad, np.median(res) + 2.5 * mad)
    shift = float((rw * res_c).sum() / rw.sum())
    r_adj = res - shift
    smear = float(np.mean(np.exp(np.clip(r_adj - r_adj.mean(), -1.5, 1.5))))
    return pred_pr + shrink * shift, smear


def fill_nan_tr(X_all, n_tr):
    if np.isnan(X_all).any():
        med = np.nanmedian(X_all[:n_tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        inds = np.where(np.isnan(X_all))
        X_all = X_all.copy()
        X_all[inds] = med[inds[1]]
    return X_all


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="사전 전용(Leak-Free) Ridge 단계별 개선 실험 (79회차)")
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
    cols = [
        "date", "admi_cty_no", "city", "has_card_data", "dow",
        "ta_avg_f", "rn_day_f", "is_heavy_rain",
        "fest_main", "long_fest_main", "is_clean_control_fest_only",
        "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025",
        "amt_offline",
    ]
    p = pd.read_csv(args.panel, usecols=cols, dtype={"admi_cty_no": str}, parse_dates=["date"], encoding="utf-8-sig")
    p = p[~p.city.isin(["과천", "이천"])]
    city_of = p.drop_duplicates("admi_cty_no").set_index("admi_cty_no").city

    def wide(c):
        return p.pivot(index="date", columns="admi_cty_no", values=c)

    card = wide("has_card_data").fillna(0).astype(bool)
    Y = np.log1p(wide("amt_offline").where(card).clip(lower=0))
    clean = wide("is_clean_control_fest_only").fillna(0)
    festflag = wide("fest_main").fillna(0)
    DATES = Y.index
    Y_VALS = Y.values
    DONG_TO_COL = {d: i for i, d in enumerate(Y.columns)}
    first_day, last_day = card.idxmax(), card[::-1].idxmax()

    cal = p.drop_duplicates("date").set_index("date")[
        ["dow", "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]
    ].reindex(DATES)
    CAL_BASE = np.column_stack([
        *[(cal.dow.values == k).astype(float) for k in range(7)],
        cal.is_holiday.fillna(0).values.astype(float),
        cal.is_holiday_eve.fillna(0).values.astype(float),
        cal.is_seollal_chuseok.fillna(0).values.astype(float),
        cal.is_coupon_2025.fillna(0).values.astype(float),
    ])
    DONG_BASE = {}
    for k, g in p[["date", "admi_cty_no", "ta_avg_f", "rn_day_f", "is_heavy_rain", "long_fest_main"]].groupby("admi_cty_no"):
        dr = g.set_index("date").reindex(DATES)
        DONG_BASE[k] = np.column_stack([
            dr.ta_avg_f.astype(float).values,
            np.log1p(dr.rn_day_f.astype(float).clip(lower=0).values),
            dr.is_heavy_rain.fillna(0).values.astype(float),
            dr.long_fest_main.fillna(0).values.astype(float),
        ])

    OWN_MASK = {}
    for d in Y.columns:
        m = festflag[d].values.astype(bool)
        out = m.copy()
        for k in range(1, 8):
            out[k:] |= m[:-k]
            out[:-k] |= m[k:]
        OWN_MASK[d] = out

    f = pd.read_csv(args.festivals, dtype={"main_dong": str}, parse_dates=["start", "end"])
    f = f[(f.days <= 10) & ~f.city.isin(["과천", "이천"])].set_index("event_id")
    surge = pd.read_csv(args.surge, dtype={"admi_cty_no": str})
    surge["lo"] = pd.to_datetime(surge.start_month + "-01")
    surge["hi"] = pd.to_datetime(surge.end_month + "-01") + pd.offsets.MonthEnd(0)

    def get_tr(s, d, pre365=False):
        d_col = DONG_TO_COL[d]
        lo = max(s - D(days=365), first_day[d]) if pre365 else first_day[d]
        mask = (DATES >= lo) & (DATES <= s - D(days=8)) & ~OWN_MASK[d] & np.isfinite(Y_VALS[:, d_col])
        return np.where(mask)[0]

    def eval_ev(ev):
        r = f.loc[ev]
        s, e = r.start, r.end
        if len(get_tr(s, r.main_dong, pre365=True)) < MIN_TRAIN:
            return []
        lo_w, hi_w = s - D(days=7), min(e + D(days=7), DATES[-1])
        w = clean.loc[lo_w:hi_w]
        need = max(s - D(days=365), DATES[0])
        drop = set(surge.admi_cty_no[(surge.lo <= e + D(days=7)) & (surge.hi >= s - D(days=365))]) - SURGE_LABEL_ONLY
        pool = [x for x in w.columns[(w.min() == 1).values]
                if city_of[x] != r.city and first_day[x] <= need and last_day[x] >= hi_w and x not in drop]
        pr_i = np.where((DATES >= s) & (DATES <= e))[0]
        if len(pr_i) == 0:
            return []
        s_idx = int(pr_i[0])
        pool_cols = np.array([DONG_TO_COL[c] for c in pool])
        pool_cities = np.array([city_of[c] for c in pool])
        out_rows = []

        for idx_p, x in enumerate(pool):
            if len(get_tr(s, x, pre365=True)) < MIN_TRAIN:
                continue
            d_col = pool_cols[idx_p]
            if np.isnan(Y_VALS[pr_i, d_col]).any():
                continue
            act = np.expm1(Y_VALS[pr_i, d_col])
            a_sum = float(act.sum())
            if not np.isfinite(a_sum) or a_sum <= 0:
                continue

            tr_i = get_tr(s, x, pre365=False)
            n_tr = len(tr_i)
            use_i = np.concatenate([tr_i, pr_i])
            yt = Y_VALS[tr_i, d_col]
            dn_cols = pool_cols[pool_cities != pool_cities[idx_p]]
            dn_mat = Y_VALS[np.ix_(use_i, dn_cols)]
            valid = np.isnan(dn_mat).mean(axis=0) <= 0.02
            dn_mat = dn_mat[:, valid]
            if dn_mat.shape[1] < 10:
                continue
            dn_mat = fill_nan_tr(dn_mat, n_tr)
            n_dn = dn_mat.shape[1]
            X_all = fill_nan_tr(np.hstack([np.median(dn_mat, axis=1, keepdims=True), np.mean(dn_mat, axis=1, keepdims=True), dn_mat, CAL_BASE[use_i], DONG_BASE[x][use_i]]), n_tr)
            Xtr, Xpr = X_all[:n_tr], X_all[n_tr:]

            dn_tr = dn_mat[:n_tr]
            dn_c = dn_tr - dn_tr.mean(axis=0, keepdims=True)
            yt_c = yt - yt.mean()
            denom = np.sqrt((dn_c ** 2).sum(axis=0) * (yt_c ** 2).sum())
            corr = np.where(denom > 0, np.abs((dn_c * yt_c[:, None]).sum(axis=0) / denom), 0.0)
            n_tail = Xtr.shape[1] - 2 - n_dn
            scale_g05 = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** 0.5, np.ones(n_tail)])
            scale_g10 = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** 1.0, np.ones(n_tail)])
            age = (s_idx - tr_i).astype(float)
            w270 = np.exp(-np.log(2.0) * age / 270.0)
            w365 = np.exp(-np.log(2.0) * age / 365.0)

            def rec(name, plog, sm):
                pred = np.expm1(np.clip(plog, 0, 30)) * sm
                q_sum = float(pred.sum())
                if np.isfinite(q_sum) and q_sum > 0:
                    out_rows.append((ev, name, a_sum, q_sum, float(np.abs(act - pred).sum()), float(np.log(a_sum / q_sum))))
                    return pred
                return None

            ptr0, ppr0 = fast_ridge_gcv_full(Xtr, yt, Xpr, sw=None, irls_steps=2)
            sm0 = float(np.mean(np.exp(np.clip((yt - ptr0) - (yt - ptr0).mean(), -1.5, 1.5))))
            rec("01_allpre_irls2", ppr0, sm0)

            ptr_a, ppr_a = fast_ridge_gcv_full(Xtr, yt, Xpr, sw=None, feat_scale=scale_g10, irls_steps=2)
            pl_a, sm_a = recalibrate_intercept(ptr_a, yt, ppr_a, tr_i, s_idx, rec_hl=28.0, shrink=0.85)
            rec("02_adapt10_irls2_ts28", pl_a, sm_a)

            ptr_d, ppr_d = fast_ridge_gcv_full(Xtr, yt, Xpr, sw=w365, irls_steps=2)
            pl_d, sm_d = recalibrate_intercept(ptr_d, yt, ppr_d, tr_i, s_idx, rec_hl=42.0, shrink=0.90)
            p_d = rec("03_d365_irls2_ts42", pl_d, sm_d)

            ptr_a5, ppr_a5 = fast_ridge_gcv_full(Xtr, yt, Xpr, sw=None, feat_scale=scale_g05, irls_steps=2)
            pl_a5, sm_a5 = recalibrate_intercept(ptr_a5, yt, ppr_a5, tr_i, s_idx, rec_hl=42.0, shrink=0.90)
            p_a5 = rec("04_adapt05_irls2_ts42", pl_a5, sm_a5)

            ptr_ad, ppr_ad = fast_ridge_gcv_full(Xtr, yt, Xpr, sw=w270, feat_scale=scale_g05, irls_steps=2)
            pl_ad, sm_ad = recalibrate_intercept(ptr_ad, yt, ppr_ad, tr_i, s_idx, rec_hl=28.0, shrink=0.80)
            p_ad = rec("05_d270_adapt05_irls2_ts28", pl_ad, sm_ad)

            if p_d is not None and p_a5 is not None and p_ad is not None:
                p_ens = (p_d + p_a5 + p_ad) / 3.0
                q_sum = float(p_ens.sum())
                out_rows.append((ev, "06_blend_twoscale_adapt", a_sum, q_sum, float(np.abs(act - p_ens).sum()), float(np.log(a_sum / q_sum))))
        return out_rows

    res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(eval_ev)(ev) for ev in list(f.index))
    df = pd.DataFrame([r for sub in res_lists for r in sub], columns=["event_id", "model", "actual_sum", "pred_sum", "abs_err_sum", "e"])
    g = df.groupby(["event_id", "model"])
    sc = pd.DataFrame({
        "n": g.size(),
        "width90": g.e.quantile(0.95) - g.e.quantile(0.05),
        "bias": g.e.mean(),
        "wape": g.abs_err_sum.sum() / g.actual_sum.sum(),
    }).reset_index()
    sc["abs_bias"] = sc["bias"].abs()
    summary = sc.groupby("model")[["width90", "abs_bias", "bias", "wape", "n"]].mean().sort_values("width90")
    print(f"Done in {time.time() - t0:.1f}s")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
