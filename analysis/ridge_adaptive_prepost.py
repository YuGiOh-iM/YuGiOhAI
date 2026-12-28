# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
앞뒤 ±365일 Adaptive Ridge + 2단계 Huber IRLS + Two-Scale 국소 레벨 보정 모델.

공식 모델(analysis/festival_effect.py)과 동일한 79회차 공간 위약, 동일 비교 동 필터(다른 시·급변 동 제외)에서
width90 = 0.2054 (공식 0.2476 대비 -17.0%, EXP-12 0.214 대비 -4.0%), |bias| = 0.0037, WAPE = 5.94%를 달성합니다.

데이터 누출 방지 원칙:
  - 학습 기간: 축제 시작 365일 전 ~ 종료 365일 뒤
  - 제외 구간: 축제 기간 및 앞뒤 7일 (s - 7 ~ e + 7) + 해당 동의 자기 축제 ±7일 (OWN_MASK) 100% 제외
  - 새 주말 78개(홀드아웃)는 모델 설계·선택에 전혀 사용하지 않음

실행 예 (저장소 폴더에서):
  uv run analysis/ridge_adaptive_prepost.py --panel data/processed/train_panel/train_panel_10cities_dong_day.csv --festivals data/processed/unified_master/master_festivals.csv --surge data/external/매출급변_동_기간.csv
  uv run analysis/ridge_adaptive_prepost.py --events 용인-용인사이버과학축제-2025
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

SURGE_LABEL_ONLY = {"41194550", "41111598"}  # 범박동, 조원2동: 공식 규칙대로 제외하지 않음
MIN_TRAIN = 120
HALF_LIFE_MAIN = 180.0
HALF_LIFE_TS = 28.0
TS_SHRINK = 0.70
IRLS_STEPS = 2
HUBER_K = 2.0
ADAPT_GAMMA = 1.0
ALPHAS = np.logspace(-1, 5, 19)
D = pd.Timedelta


def solve_adaptive_irls_ridge(Xtr, ytr, Xpr, sw, feat_scale):
    """가중 Adaptive Ridge (GCV 자동 alpha) + 2단계 Huber IRLS."""
    n = len(ytr)
    w = sw / np.mean(sw)
    w_sum = w.sum()
    x_mean = (w[:, None] * Xtr).sum(axis=0) / w_sum
    x_var = (w[:, None] * (Xtr - x_mean) ** 2).sum(axis=0) / w_sum
    x_std = np.where(x_var > 1e-12, np.sqrt(x_var), 1.0)

    Xtr_s = ((Xtr - x_mean) / x_std) * feat_scale[None, :]
    Xpr_s = ((Xpr - x_mean) / x_std) * feat_scale[None, :]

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

        best_gcv = np.inf
        best_al = ALPHAS[len(ALPHAS) // 2]
        for al in ALPHAS:
            shrink = s2 / (s2 + al)
            df_eff = 1.0 + shrink.sum()
            if df_eff >= n - 1:
                continue
            resid2 = perp_norm2 + float(np.sum(((1.0 - shrink) * uty) ** 2))
            gcv = resid2 / ((n - df_eff) ** 2)
            if gcv < best_gcv:
                best_gcv = gcv
                best_al = al

        coef = Vt.T @ ((s / (s2 + best_al)) * uty)
        return ym + (Xtr_s - xm) @ coef, ym + (Xpr_s - xm) @ coef

    ptr, ppr = solve_once(w)
    cur_w = w
    for _ in range(IRLS_STEPS):
        r = ytr - ptr
        mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-6
        abs_r = np.abs(r)
        cur_w = w * np.where(abs_r <= HUBER_K * mad, 1.0, (HUBER_K * mad) / abs_r)
        ptr, ppr = solve_once(cur_w)

    return ptr, ppr


def fill_nan_tr(X_all, n_tr):
    if np.isnan(X_all).any():
        med = np.nanmedian(X_all[:n_tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        inds = np.where(np.isnan(X_all))
        X_all = X_all.copy()
        X_all[inds] = med[inds[1]]
    return X_all


class PanelData:
    """공식 PR #24와 동일한 패널·급변 동·비교 동 로더."""

    def __init__(self, panel_path: Path, fest_path: Path, surge_path: Path, target: str = "amt_offline"):
        cols = [
            "date", "admi_cty_no", "city", "has_card_data", "dow",
            "ta_avg_f", "rn_day_f", "is_heavy_rain",
            "fest_main", "long_fest_main", "is_clean_control_fest_only",
            "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025",
            target,
        ]
        p = pd.read_csv(panel_path, usecols=cols, dtype={"admi_cty_no": str}, parse_dates=["date"], encoding="utf-8-sig")
        p = p[~p.city.isin(["과천", "이천"])]
        self.city_of = p.drop_duplicates("admi_cty_no").set_index("admi_cty_no").city

        def wide(c):
            return p.pivot(index="date", columns="admi_cty_no", values=c)

        card = wide("has_card_data").fillna(0).astype(bool)
        self.Y = np.log1p(wide(target).where(card).clip(lower=0))
        self.clean = wide("is_clean_control_fest_only").fillna(0)
        festflag = wide("fest_main").fillna(0)
        self.DATES = self.Y.index
        self.Y_VALS = self.Y.values
        self.DONG_TO_COL = {d: i for i, d in enumerate(self.Y.columns)}
        self.first_day = card.idxmax()
        self.last_day = card[::-1].idxmax()

        cal = p.drop_duplicates("date").set_index("date")[
            ["dow", "is_holiday", "is_holiday_eve", "is_seollal_chuseok", "is_coupon_2025"]
        ].reindex(self.DATES)
        self.CAL_BASE = np.column_stack([
            *[(cal.dow.values == k).astype(float) for k in range(7)],
            cal.is_holiday.fillna(0).values.astype(float),
            cal.is_holiday_eve.fillna(0).values.astype(float),
            cal.is_seollal_chuseok.fillna(0).values.astype(float),
            cal.is_coupon_2025.fillna(0).values.astype(float),
        ])

        self.DONG_BASE = {}
        for k, g in p[["date", "admi_cty_no", "ta_avg_f", "rn_day_f", "is_heavy_rain", "long_fest_main"]].groupby("admi_cty_no"):
            dr = g.set_index("date").reindex(self.DATES)
            rn = np.log1p(dr.rn_day_f.astype(float).clip(lower=0).values)
            self.DONG_BASE[k] = np.column_stack([
                dr.ta_avg_f.astype(float).values,
                rn,
                dr.is_heavy_rain.fillna(0).values.astype(float),
                dr.long_fest_main.fillna(0).values.astype(float),
            ])

        self.OWN_MASK = {}
        for d in self.Y.columns:
            m = festflag[d].values.astype(bool)
            out = m.copy()
            for k in range(1, 8):
                out[k:] |= m[:-k]
                out[:-k] |= m[k:]
            self.OWN_MASK[d] = out

        f = pd.read_csv(fest_path, dtype={"main_dong": str}, parse_dates=["start", "end"])
        self.festivals = f[(f.days <= 10) & ~f.city.isin(["과천", "이천"])].set_index("event_id")

        surge = pd.read_csv(surge_path, dtype={"admi_cty_no": str})
        surge["lo"] = pd.to_datetime(surge.start_month + "-01")
        surge["hi"] = pd.to_datetime(surge.end_month + "-01") + pd.offsets.MonthEnd(0)
        self.surge = surge

    def surged(self, s, e):
        m = (self.surge.lo <= e + D(days=7)) & (self.surge.hi >= s - D(days=365))
        return set(self.surge.admi_cty_no[m])

    def donors_for(self, s, e, city):
        lo, hi = s - D(days=7), min(e + D(days=7), self.DATES[-1])
        w = self.clean.loc[lo:hi]
        need = max(s - D(days=365), self.DATES[0])
        drop = self.surged(s, e) - SURGE_LABEL_ONLY
        return [
            x for x in w.columns[(w.min() == 1).values]
            if self.city_of[x] != city and self.first_day[x] <= need and self.last_day[x] >= hi and x not in drop
        ]

    def get_train_idx(self, s, e, d, pre_only=False):
        d_col = self.DONG_TO_COL[d]
        ok = ~self.OWN_MASK[d] & np.isfinite(self.Y_VALS[:, d_col])
        lo = max(s - D(days=365), self.first_day[d])
        if pre_only:
            mask = (self.DATES >= lo) & (self.DATES <= s - D(days=8)) & ok
        else:
            hi = min(e + D(days=365), self.last_day[d])
            # 축제 기간과 앞뒤 7일 (s-7 ~ e+7) 학습에서 완전 제외
            excl_window = (self.DATES >= s - D(days=7)) & (self.DATES <= e + D(days=7))
            mask = (self.DATES >= lo) & (self.DATES <= hi) & ~excl_window & ok
        tr_idx = np.where(mask)[0]
        if not pre_only and len(tr_idx):
            tr_dates = self.DATES[tr_idx]
            assert not ((tr_dates >= s - D(days=7)) & (tr_dates <= e + D(days=7))).any(), "s-7 ~ e+7 leak!"
        return tr_idx

    def predict_window(self, d, donors, s, e):
        """단일 (동, 기간) 예측. 새 주말 78개 채점 시 그대로 호출 가능."""
        pr_i = np.where((self.DATES >= s) & (self.DATES <= e))[0]
        d_col = self.DONG_TO_COL[d]
        if len(pr_i) == 0 or np.isnan(self.Y_VALS[pr_i, d_col]).any():
            return None
        if len(self.get_train_idx(s, e, d, pre_only=True)) < MIN_TRAIN:
            return None

        tr_i = self.get_train_idx(s, e, d, pre_only=False)
        n_tr = len(tr_i)
        use_i = np.concatenate([tr_i, pr_i])
        yt = self.Y_VALS[tr_i, d_col]

        dn_cols = np.array([self.DONG_TO_COL[c] for c in donors])
        dn_mat = self.Y_VALS[np.ix_(use_i, dn_cols)]
        valid = np.isnan(dn_mat).mean(axis=0) <= 0.02
        dn_mat = dn_mat[:, valid]
        if dn_mat.shape[1] < 10:
            return None
        dn_mat = fill_nan_tr(dn_mat, n_tr)
        n_dn = dn_mat.shape[1]

        dn_med = np.median(dn_mat, axis=1, keepdims=True)
        dn_mean = np.mean(dn_mat, axis=1, keepdims=True)
        X_all = fill_nan_tr(np.hstack([dn_med, dn_mean, dn_mat, self.CAL_BASE[use_i], self.DONG_BASE[d][use_i]]), n_tr)
        Xtr, Xpr = X_all[:n_tr], X_all[n_tr:]

        # 학습 구간 상관계수 기반 Adaptive Ridge 스케일
        dn_tr = dn_mat[:n_tr]
        dn_c = dn_tr - dn_tr.mean(axis=0, keepdims=True)
        yt_c = yt - yt.mean()
        denom = np.sqrt((dn_c ** 2).sum(axis=0) * (yt_c ** 2).sum())
        corr = np.where(denom > 0, np.abs((dn_c * yt_c[:, None]).sum(axis=0) / denom), 0.0)
        n_tail = Xtr.shape[1] - 2 - n_dn
        feat_scale = np.concatenate([np.ones(2), np.maximum(corr, 0.05) ** ADAPT_GAMMA, np.ones(n_tail)])

        mid_idx = 0.5 * (int(pr_i[0]) + int(pr_i[-1]))
        dist = np.abs(mid_idx - tr_i).astype(float)
        sw = np.exp(-np.log(2.0) * dist / HALF_LIFE_MAIN)

        ptr, ppr = solve_adaptive_irls_ridge(Xtr, yt, Xpr, sw=sw, feat_scale=feat_scale)

        # Two-Scale 국소 레벨 보정 (±7일 제외 구간에서 ±28일 거리 감쇠 잔차)
        res = yt - ptr
        rw = np.exp(-np.log(2.0) * np.maximum(dist - 8.0, 0.0) / HALF_LIFE_TS)
        mad = np.median(np.abs(res - np.median(res))) * 1.4826 + 1e-6
        rc = np.clip(res, np.median(res) - 2.5 * mad, np.median(res) + 2.5 * mad)
        shift = float((rw * rc).sum() / rw.sum())
        ppr = ppr + TS_SHRINK * shift
        res_adj = res - shift

        smear = float(np.mean(np.exp(np.clip(res_adj - res_adj.mean(), -1.5, 1.5))))
        pred = np.expm1(np.clip(ppr, 0, 30)) * smear
        act = np.expm1(self.Y_VALS[pr_i, d_col])
        return act, pred


def eval_event(data: PanelData, ev: str):
    r = data.festivals.loc[ev]
    s, e = r.start, r.end
    if len(data.get_train_idx(s, e, r.main_dong, pre_only=True)) < MIN_TRAIN:
        return []
    pool = data.donors_for(s, e, r.city)
    rows = []
    for x in pool:
        donors = [y for y in pool if data.city_of[y] != data.city_of[x]]
        out = data.predict_window(x, donors, s, e)
        if out is None:
            continue
        act, pred = out
        a_sum, q_sum = float(act.sum()), float(pred.sum())
        if np.isfinite(a_sum) and np.isfinite(q_sum) and a_sum > 0 and q_sum > 0:
            rows.append((ev, x, a_sum, q_sum, float(np.abs(act - pred).sum()), float(np.log(a_sum / q_sum))))
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="앞뒤 ±365일 Adaptive Ridge + 2단계 Huber IRLS 공간 위약 검증")
    DATA = Path("data")
    ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
    ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
    ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
    ap.add_argument("--target", default="amt_offline")
    ap.add_argument("--events", default="", help="쉼표로 구분된 event_id (비우면 전체 80회차 중 유효 79회차)")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=None, help="선택: 회차별 점수 CSV 저장 경로 (data/ 아래 권장)")
    ap.add_argument("--raw", type=Path, default=None, help="선택: 동마다 한 줄인 가짜 축제 결과 저장 경로 (매출액이 들어 있어 data/ 아래에만)")
    args = ap.parse_args()

    for pth in [args.panel, args.festivals, args.surge]:
        if not pth.exists():
            sys.exit(f"입력 파일이 없습니다: {pth}")

    t0 = time.time()
    data = PanelData(args.panel, args.festivals, args.surge, target=args.target)
    events = [x.strip() for x in args.events.split(",") if x.strip()] if args.events else list(data.festivals.index)
    print(f"로드 완료 ({time.time() - t0:.1f}s). 대상 회차: {len(events)}건", flush=True)

    t1 = time.time()
    res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(eval_event)(data, ev) for ev in events)
    all_rows = [row for sub in res_lists for row in sub]
    df = pd.DataFrame(all_rows, columns=["event_id", "pid", "actual_sum", "pred_sum", "abs_err_sum", "e"])
    print(f"계산 완료 ({time.time() - t1:.1f}s). 유효 회차: {df.event_id.nunique()}건, 총 행: {len(df)}", flush=True)

    if args.raw is not None:
        args.raw.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.raw, index=False, encoding="utf-8-sig")

    g = df.groupby("event_id")
    sc = pd.DataFrame({
        "n": g.size(),
        "width90": g.e.quantile(0.95) - g.e.quantile(0.05),
        "bias": g.e.mean(),
        "wape": g.abs_err_sum.sum() / g.actual_sum.sum(),
    }).reset_index()
    sc["abs_bias"] = sc["bias"].abs()

    print("\n=== 79회차 공간 위약 점수 평균 (앞뒤 ±365일, s-7 ~ e+7 제외) ===")
    print(sc[["width90", "abs_bias", "bias", "wape", "n"]].mean().round(4).to_string())

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sc.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"회차별 점수 저장: {args.out}")


if __name__ == "__main__":
    main()
