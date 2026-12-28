# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
실험 3: 앞뒤 ±365일 모델(E02)에서 PR #26 최종 설정(0.2054, WAPE 5.94%)을 도출한 8종 업그레이드 비교 실험.
기존 79회차 공간 위약만 사용 (새 주말 78개 홀드아웃 미접촉).

실행 예 (저장소 루트 폴더에서):
  uv run analysis/exp_ridge_prepost_ablation_79.py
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ridge_adaptive_prepost as PR26  # noqa: E402

ALPHAS = PR26.ALPHAS


def solve_variant(Xtr, ytr, Xpr, sw, feat_scale=None, irls_steps=0, huber_k=2.0, winsor_k=None):
    n = len(ytr)
    w = sw / np.mean(sw)
    w_sum = w.sum()
    x_mean = (w[:, None] * Xtr).sum(axis=0) / w_sum
    x_var = (w[:, None] * (Xtr - x_mean) ** 2).sum(axis=0) / w_sum
    x_std = np.where(x_var > 1e-12, np.sqrt(x_var), 1.0)
    Xtr_s, Xpr_s = (Xtr - x_mean) / x_std, (Xpr - x_mean) / x_std
    if feat_scale is not None:
        Xtr_s = Xtr_s * feat_scale[None, :]
        Xpr_s = Xpr_s * feat_scale[None, :]

    def solve_once(cur_w, cur_y):
        cw = cur_w / np.mean(cur_w)
        cw_sum = cw.sum()
        ym = (cw * cur_y).sum() / cw_sum
        xm = (cw[:, None] * Xtr_s).sum(axis=0) / cw_sum
        sw_sq = np.sqrt(cw)
        A = (Xtr_s - xm) * sw_sq[:, None]
        yc = (cur_y - ym) * sw_sq
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        s2 = s ** 2
        uty = U.T @ yc
        perp = max(0.0, float(np.dot(yc, yc)) - float(np.dot(uty, uty)))
        best_gcv, best_al = np.inf, ALPHAS[len(ALPHAS) // 2]
        for al in ALPHAS:
            shrink = s2 / (s2 + al)
            df_eff = 1.0 + shrink.sum()
            if df_eff >= n - 1:
                continue
            gcv = (perp + float(np.sum(((1.0 - shrink) * uty) ** 2))) / ((n - df_eff) ** 2)
            if gcv < best_gcv:
                best_gcv, best_al = gcv, al
        coef = Vt.T @ ((s / (s2 + best_al)) * uty)
        return ym + (Xtr_s - xm) @ coef, ym + (Xpr_s - xm) @ coef

    ptr, ppr = solve_once(w, ytr)
    if winsor_k is not None:
        r = ytr - ptr
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        ptr, ppr = solve_once(w, np.clip(ytr, ptr - winsor_k * mad, ptr + winsor_k * mad))
    else:
        cur_w = w
        for _ in range(irls_steps):
            r = ytr - ptr
            mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
            abs_r = np.abs(r)
            cur_w = w * np.where(abs_r <= huber_k * mad, 1.0, (huber_k * mad) / abs_r)
            ptr, ppr = solve_once(cur_w, ytr)
    return ptr, ppr


def eval_event(data: PR26.PanelData, ev: str):
    r = data.festivals.loc[ev]
    s, e = r.start, r.end
    if len(data.get_train_idx(s, e, r.main_dong, pre_only=True)) < PR26.MIN_TRAIN:
        return []
    pool = data.donors_for(s, e, r.city)
    pr_i = np.where((data.DATES >= s) & (data.DATES <= e))[0]
    if len(pr_i) == 0:
        return []
    mid_idx = 0.5 * (int(pr_i[0]) + int(pr_i[-1]))
    pool_cols = np.array([data.DONG_TO_COL[c] for c in pool])
    pool_cities = np.array([data.city_of[c] for c in pool])
    out_rows = []

    for idx_p, x in enumerate(pool):
        if len(data.get_train_idx(s, e, x, pre_only=True)) < PR26.MIN_TRAIN:
            continue
        d_col = pool_cols[idx_p]
        if np.isnan(data.Y_VALS[pr_i, d_col]).any():
            continue
        act = np.expm1(data.Y_VALS[pr_i, d_col])
        a_sum = float(act.sum())
        if not np.isfinite(a_sum) or a_sum <= 0:
            continue

        tr_i = data.get_train_idx(s, e, x, pre_only=False)
        n_tr = len(tr_i)
        use_i = np.concatenate([tr_i, pr_i])
        yt = data.Y_VALS[tr_i, d_col]
        dn_cols = pool_cols[pool_cities != pool_cities[idx_p]]
        dn_mat = data.Y_VALS[np.ix_(use_i, dn_cols)]
        valid = np.isnan(dn_mat).mean(axis=0) <= 0.02
        dn_mat = dn_mat[:, valid]
        if dn_mat.shape[1] < 10:
            continue
        dn_mat = PR26.fill_nan_tr(dn_mat, n_tr)
        n_dn = dn_mat.shape[1]
        X_all = PR26.fill_nan_tr(np.hstack([np.median(dn_mat, axis=1, keepdims=True), np.mean(dn_mat, axis=1, keepdims=True), dn_mat, data.CAL_BASE[use_i], data.DONG_BASE[x][use_i]]), n_tr)
        Xtr, Xpr = X_all[:n_tr], X_all[n_tr:]

        dn_tr = dn_mat[:n_tr]
        dn_c = dn_tr - dn_tr.mean(axis=0, keepdims=True)
        yt_c = yt - yt.mean()
        denom = np.sqrt((dn_c ** 2).sum(axis=0) * (yt_c ** 2).sum())
        corr = np.where(denom > 0, np.abs((dn_c * yt_c[:, None]).sum(axis=0) / denom), 0.0)
        n_tail = Xtr.shape[1] - 2 - n_dn
        scale_g05 = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** 0.5, np.ones(n_tail)])
        scale_g10 = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** 1.0, np.ones(n_tail)])
        dist = np.abs(mid_idx - tr_i).astype(float)
        w180 = np.exp(-np.log(2.0) * dist / 180.0)
        w150 = np.exp(-np.log(2.0) * dist / 150.0)

        def rec(name, ptr, ppr, ts_hl=None):
            res = yt - ptr
            if ts_hl is not None:
                rw = np.exp(-np.log(2.0) * np.maximum(dist - 8.0, 0.0) / ts_hl)
                mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
                rc = np.clip(res, np.median(res) - 2.5 * mad, np.median(res) + 2.5 * mad)
                shift = float((rw * rc).sum() / rw.sum())
                ppr = ppr + 0.7 * shift
                res = res - shift
            sm = float(np.mean(np.exp(np.clip(res - res.mean(), -1.5, 1.5))))
            pred = np.expm1(np.clip(ppr, 0, 30)) * sm
            q_sum = float(pred.sum())
            if np.isfinite(q_sum) and q_sum > 0:
                out_rows.append((ev, name, a_sum, q_sum, float(np.abs(act - pred).sum()), float(np.log(a_sum / q_sum))))

        ptr0, ppr0 = solve_variant(Xtr, yt, Xpr, w180, winsor_k=2.5)
        rec("01_E02_base_w25_d180", ptr0, ppr0)

        ptr1, ppr1 = solve_variant(Xtr, yt, Xpr, w180, irls_steps=2)
        rec("02_E02_irls2_d180", ptr1, ppr1)

        ptr2, ppr2 = solve_variant(Xtr, yt, Xpr, w180, feat_scale=scale_g05, irls_steps=2)
        rec("03_E02_adapt05_irls2_d180", ptr2, ppr2)
        rec("04_E02_adapt05_irls2_d180_ts28", ptr2, ppr2, ts_hl=28.0)

        ptr3, ppr3 = solve_variant(Xtr, yt, Xpr, w180, feat_scale=scale_g10, irls_steps=2)
        rec("05_E02_adapt10_irls2_d180", ptr3, ppr3)
        rec("06_E02_adapt10_irls2_d180_ts28", ptr3, ppr3, ts_hl=28.0)

        ptr4, ppr4 = solve_variant(Xtr, yt, Xpr, w150, feat_scale=scale_g05, irls_steps=2)
        rec("07_E02_adapt05_irls2_d150", ptr4, ppr4)
    return out_rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="앞뒤 ±365일 Ridge 업그레이드 비교 실험 (79회차)")
    DATA = Path("data")
    ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
    ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
    ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    data = PR26.PanelData(args.panel, args.festivals, args.surge)
    res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(eval_event)(data, ev) for ev in list(data.festivals.index))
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
