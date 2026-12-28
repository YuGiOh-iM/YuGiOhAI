# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
실험 4: 공식 Ridge(PR #24) vs 확정 모델 PR #26(gap8) vs 종료 29일 뒤부터(gap29)
실제 79회차 판정 비교(공간+시간 위약, 공식 judge 규칙 동일 적용) 및 여파 민감도 검증.

실행 예 (저장소 루트 폴더에서):
  uv run analysis/exp_pr26_actual_gap29_79.py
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ridge_adaptive_prepost as PR26  # noqa: E402

D = pd.Timedelta
MAX_TEMPORAL, TOPK = 30, 10


def judge(e, sp, tp):
    adj, c = e - sp.mean(), sp - sp.mean()
    hi, lo = c.quantile(0.95), c.quantile(0.05)
    if len(tp):
        t = tp - tp.mean()
        hi, lo = max(hi, t.quantile(0.95)), min(lo, t.quantile(0.05))
    n = len(c)
    lo90, hi90 = adj - hi, adj - lo
    p_up = (1 + (c >= adj).sum()) / (1 + n)
    p_down = (1 + (c <= adj).sum()) / (1 + n)
    verdict = ("증가" if lo90 > 0 and p_up <= 0.05 else
               "감소" if hi90 < 0 and p_down <= 0.05 else "효과 불분명")
    return {"e_adj": adj, "lo90": lo90, "hi90": hi90, "verdict": verdict}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="공식 Ridge vs PR #26 (gap8 / gap29) 실제 79회차 판정 비교")
    DATA = Path("data")
    ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
    ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
    ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=None, help="선택: 비교 결과 CSV 저장 경로 (data/ 아래 권장)")
    args = ap.parse_args()

    t0 = time.time()
    data = PR26.PanelData(args.panel, args.festivals, args.surge, target="amt_offline")
    p_fl = pd.read_csv(
        args.panel,
        usecols=["date", "admi_cty_no", "city", "fest_main", "fest_same", "fest_nb_all", "is_seollal_chuseok"],
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p_fl = p_fl[~p_fl.city.isin(["과천", "이천"])]
    anyfest = (
        p_fl.pivot(index="date", columns="admi_cty_no", values="fest_main").fillna(0)
        + p_fl.pivot(index="date", columns="admi_cty_no", values="fest_same").fillna(0)
        + p_fl.pivot(index="date", columns="admi_cty_no", values="fest_nb_all").fillna(0)
    ) > 0
    sc_flag = p_fl.drop_duplicates("date").set_index("date")["is_seollal_chuseok"].reindex(data.DATES).fillna(0).astype(bool)

    def temporal_windows(r):
        d, s, e = r.main_dong, r.start, r.end
        cands = []
        for k in [k for k in range(-60, 61) if k]:
            ts, te = s + D(days=7 * k), e + D(days=7 * k)
            if ts < data.first_day[d] + D(days=373) or te + D(days=7) > data.last_day[d]:
                continue
            if not (te < s - D(days=7) or ts > e + D(days=7)):
                continue
            if anyfest[d].loc[ts - D(days=7): te + D(days=7)].any() or sc_flag.loc[ts:te].any():
                continue
            cands.append((abs(k), ts, te))
        return [(ts, te) for _, ts, te in sorted(cands)[:MAX_TEMPORAL]]

    def pred_official(d, donors, s, e):
        pr_i = np.where((data.DATES >= s) & (data.DATES <= e))[0]
        d_col = data.DONG_TO_COL[d]
        if len(pr_i) == 0 or np.isnan(data.Y_VALS[pr_i, d_col]).any():
            return None
        tr_i = data.get_train_idx(s, e, d, pre_only=True)
        if len(tr_i) < PR26.MIN_TRAIN:
            return None
        n_tr = len(tr_i)
        use_i = np.concatenate([tr_i, pr_i])
        yt = data.Y_VALS[tr_i, d_col]
        dn_mat = data.Y_VALS[np.ix_(use_i, [data.DONG_TO_COL[c] for c in donors])]
        dn_mat = dn_mat[:, ~np.isnan(dn_mat).any(axis=0)]
        if dn_mat.shape[1] < TOPK:
            return None
        dn_tr = dn_mat[:n_tr]
        dn_c, yt_c = dn_tr - dn_tr.mean(axis=0, keepdims=True), yt - yt.mean()
        denom = np.sqrt((dn_c ** 2).sum(axis=0) * (yt_c ** 2).sum())
        corr = np.where(denom > 0, (dn_c * yt_c[:, None]).sum(axis=0) / denom, -1.0)
        X_all = PR26.fill_nan_tr(np.hstack([np.median(dn_mat, axis=1, keepdims=True), np.mean(dn_mat, axis=1, keepdims=True), dn_mat[:, np.argsort(-corr)[:TOPK]], data.CAL_BASE[use_i], data.DONG_BASE[d][use_i]]), n_tr)
        Xtr, Xpr = X_all[:n_tr], X_all[n_tr:]
        cut = int(n_tr * 0.8)

        def fit_p(Xa, ya, Xb):
            sc = StandardScaler().fit(Xa)
            return RidgeCV(alphas=np.logspace(-3, 3, 13), cv=TimeSeriesSplit(5)).fit(sc.transform(Xa), ya).predict(sc.transform(Xb))

        ho = fit_p(Xtr[:cut], yt[:cut], Xtr[cut:])
        res = yt[cut:] - ho
        smear = float(np.mean(np.exp(res - res.mean())))
        return np.expm1(data.Y_VALS[pr_i, d_col]), np.expm1(fit_p(Xtr, yt, Xpr)) * smear

    def pred_pr26_gap(d, donors, s, e, gap=8):
        if gap == 8:
            return data.predict_window(d, donors, s, e)
        pr_i = np.where((data.DATES >= s) & (data.DATES <= e))[0]
        d_col = data.DONG_TO_COL[d]
        if len(pr_i) == 0 or np.isnan(data.Y_VALS[pr_i, d_col]).any() or len(data.get_train_idx(s, e, d, pre_only=True)) < PR26.MIN_TRAIN:
            return None
        ok = ~data.OWN_MASK[d] & np.isfinite(data.Y_VALS[:, d_col])
        lo, hi = max(s - D(days=365), data.first_day[d]), min(e + D(days=365), data.last_day[d])
        m = ((data.DATES >= lo) & (data.DATES <= s - D(days=8))) | ((data.DATES >= e + D(days=gap)) & (data.DATES <= hi))
        tr_i = np.where(m & ok)[0]
        n_tr = len(tr_i)
        use_i = np.concatenate([tr_i, pr_i])
        yt = data.Y_VALS[tr_i, d_col]
        dn_mat = data.Y_VALS[np.ix_(use_i, [data.DONG_TO_COL[c] for c in donors])]
        dn_mat = dn_mat[:, np.isnan(dn_mat).mean(axis=0) <= 0.02]
        if dn_mat.shape[1] < 10:
            return None
        dn_mat = PR26.fill_nan_tr(dn_mat, n_tr)
        n_dn = dn_mat.shape[1]
        X_all = PR26.fill_nan_tr(np.hstack([np.median(dn_mat, axis=1, keepdims=True), np.mean(dn_mat, axis=1, keepdims=True), dn_mat, data.CAL_BASE[use_i], data.DONG_BASE[d][use_i]]), n_tr)
        Xtr, Xpr = X_all[:n_tr], X_all[n_tr:]
        dn_tr = dn_mat[:n_tr]
        dn_c, yt_c = dn_tr - dn_tr.mean(axis=0, keepdims=True), yt - yt.mean()
        denom = np.sqrt((dn_c ** 2).sum(axis=0) * (yt_c ** 2).sum())
        corr = np.where(denom > 0, np.abs((dn_c * yt_c[:, None]).sum(axis=0) / denom), 0.0)
        feat_scale = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** PR26.ADAPT_GAMMA, np.ones(Xtr.shape[1] - 2 - n_dn)])
        mid_idx = 0.5 * (int(pr_i[0]) + int(pr_i[-1]))
        dist = np.abs(mid_idx - tr_i).astype(float)
        sw = np.exp(-np.log(2.0) * dist / PR26.HALF_LIFE_MAIN)
        ptr, ppr = PR26.solve_adaptive_irls_ridge(Xtr, yt, Xpr, sw=sw, feat_scale=feat_scale)
        res = yt - ptr
        rw = np.exp(-np.log(2.0) * np.maximum(dist - 8.0, 0.0) / PR26.HALF_LIFE_TS)
        mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
        shift = float((rw * np.clip(res, np.median(res) - 2.5 * mad, np.median(res) + 2.5 * mad)).sum() / rw.sum())
        ppr = ppr + PR26.TS_SHRINK * shift
        res_adj = res - shift
        smear = float(np.mean(np.exp(np.clip(res_adj - res_adj.mean(), -1.5, 1.5))))
        return np.expm1(data.Y_VALS[pr_i, d_col]), np.expm1(np.clip(ppr, 0, 30)) * smear

    def run_ev(ev):
        r = data.festivals.loc[ev]
        s, e = r.start, r.end
        if len(data.get_train_idx(s, e, r.main_dong, pre_only=True)) < PR26.MIN_TRAIN:
            return []
        pool = data.donors_for(s, e, r.city)
        jobs = [("actual", r.main_dong, r.main_dong, s, e, pool)]
        jobs += [("spatial", x, x, s, e, [y for y in pool if data.city_of[y] != data.city_of[x]]) for x in pool]
        jobs += [("temporal", str(ts.date()), r.main_dong, ts, te, data.donors_for(ts, te, r.city)) for ts, te in temporal_windows(r)]
        rows = []
        for ptype, pid, d, ws, we, dn in jobs:
            for mname, fn in [("공식", lambda: pred_official(d, dn, ws, we)), ("PR26_gap8", lambda: pred_pr26_gap(d, dn, ws, we, 8)), ("PR26_gap29", lambda: pred_pr26_gap(d, dn, ws, we, 29))]:
                out = fn()
                if out is None:
                    continue
                act, pred = out
                a_sum, q_sum = float(act.sum()), float(pred.sum())
                if np.isfinite(a_sum) and np.isfinite(q_sum) and a_sum > 0 and q_sum > 0:
                    rows.append((ev, ptype, pid, mname, float(np.log(a_sum / q_sum))))
        return rows

    res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_ev)(ev) for ev in list(data.festivals.index))
    df = pd.DataFrame([r for sub in res_lists for r in sub], columns=["event_id", "ptype", "pid", "model", "e"])
    valid_evs = sorted(df[df.ptype == "actual"].event_id.unique())
    out = pd.DataFrame(index=valid_evs)
    for m in ["공식", "PR26_gap8", "PR26_gap29"]:
        z = df[df.model == m]
        for ev in valid_evs:
            g = z[z.event_id == ev]
            j = judge(g.e[g.ptype == "actual"].iloc[0], g.e[g.ptype == "spatial"], g.e[g.ptype == "temporal"])
            out.loc[ev, f"{m}_pct"] = np.expm1(j["e_adj"]) * 100
            out.loc[ev, f"{m}_판정"] = j["verdict"]
            out.loc[ev, f"{m}_폭"] = float(g.e[g.ptype == "spatial"].quantile(0.95) - g.e[g.ptype == "spatial"].quantile(0.05))

    print(f"Done in {(time.time() - t0)/60:.1f} min")
    for m in ["공식", "PR26_gap8", "PR26_gap29"]:
        print(m, out[f"{m}_판정"].value_counts().to_dict(), "폭:", round(out[f"{m}_폭"].mean(), 4))
    diff = out[out["공식_판정"] != out["PR26_gap8_판정"]]
    print(f"\n공식 vs PR26_gap8 판정 변경 ({len(diff)}건):")
    print(diff[["공식_pct", "공식_판정", "PR26_gap8_pct", "PR26_gap8_판정", "PR26_gap29_pct", "PR26_gap29_판정"]].round(2).to_string())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.out, index_label="event_id", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
