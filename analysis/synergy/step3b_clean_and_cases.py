import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(".")


def demean_twfe(mat, dong_idx, date_idx, n_dong, n_date, tol=1e-7, max_iter=40):
    X = mat.astype(np.float64, copy=True)
    dong_cnt = np.where(np.bincount(dong_idx, minlength=n_dong) == 0, 1.0, np.bincount(dong_idx, minlength=n_dong))
    date_cnt = np.where(np.bincount(date_idx, minlength=n_date) == 0, 1.0, np.bincount(date_idx, minlength=n_date))
    for _ in range(max_iter):
        d_mean = np.zeros((n_dong, X.shape[1]))
        np.add.at(d_mean, dong_idx, X)
        X -= (d_mean / dong_cnt[:, None])[dong_idx]
        t_mean = np.zeros((n_date, X.shape[1]))
        np.add.at(t_mean, date_idx, X)
        t_mean /= date_cnt[:, None]
        X -= t_mean[date_idx]
        if np.max(np.abs(t_mean)) < tol:
            break
    return X


def ols_cluster_se(y_d, X_d, dong_idx, n_dong):
    XtX_inv = np.linalg.pinv(X_d.T @ X_d)
    beta = XtX_inv @ (X_d.T @ y_d)
    resid = y_d - X_d @ beta
    n, k = X_d.shape
    csum = np.zeros((n_dong, k))
    np.add.at(csum, dong_idx, X_d * resid[:, None])
    dof_scale = (n_dong / max(n_dong - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = dof_scale * (XtX_inv @ (csum.T @ csum) @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    p = 2.0 * stats.t.sf(np.abs(beta / se), df=max(n_dong - 1, 1))
    return beta, se, p


def main():
    p = pd.read_csv(
        ROOT / "train_panel_data/train_panel_10cities_dong_day.csv",
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p = p[(~p.city.isin(["과천", "이천"])) & (p.has_card_data == 1)].copy()
    air = pd.read_csv(
        ROOT / "extra_data_pop_air/air_quality_10cities_daily.csv",
        usecols=["date", "city", "pm10_avg_f", "pm25_avg_f"],
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    pop = pd.read_csv(
        ROOT / "extra_data_pop_air/pop_admdong_age_10cities_202510.csv",
        usecols=["admi_cty_no", "pop_total"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    p = p.merge(air, on=["date", "city"], how="left").merge(pop, on="admi_cty_no", how="left")

    pop_q25 = p["pop_total"].quantile(0.25)
    p["F"] = (p["fest_main"].fillna(0) > 0).astype(float)
    p["pop_small_q25"] = (p["pop_total"] <= pop_q25).fillna(False).astype(float)
    p["charge_limit_ge50"] = (p["charge_limit_manwon"].fillna(0) >= 50).astype(float)
    p["coupon_2025"] = (p["is_coupon_2025"].fillna(0) > 0).astype(float)
    p["is_weekend"] = (p["is_weekend"].fillna(0) > 0).astype(float)
    p["long_fest_same"] = (p["long_fest_same"].fillna(0) > 0).astype(float)
    p["pm25_mod_ge25"] = (p["pm25_avg_f"].fillna(0) >= 25).astype(float)

    # 1) 공선성 정리 후 3종 타깃 동시 투입 TWFE
    dong_idx, dongs = pd.factorize(p["admi_cty_no"])
    date_idx, dates = pd.factorize(p["date"])
    n_dong, n_date = len(dongs), len(dates)

    inter_vars = ["pop_small_q25", "charge_limit_ge50", "coupon_2025", "is_weekend", "long_fest_same", "pm25_mod_ge25"]
    main_vars = ["F", "charge_limit_ge50", "long_fest_same", "pm25_mod_ge25"]
    col_names = main_vars + [f"F*{k}" for k in inter_vars]

    X_raw = np.column_stack(
        [p[c].values for c in main_vars] + [p["F"].values * p[k].values for k in inter_vars]
    )
    targets = ["amt_offline", "amt_food", "cnt_offline"]
    Y_raw = np.column_stack([np.log1p(p[t].fillna(0).clip(lower=0).values) for t in targets])

    mat_d = demean_twfe(np.hstack([Y_raw, X_raw]), dong_idx, date_idx, n_dong, n_date)
    X_d = mat_d[:, len(targets):]

    rows = []
    for ti, tname in enumerate(targets):
        beta, se, pv = ols_cluster_se(mat_d[:, ti], X_d, dong_idx, n_dong)
        for ci, cname in enumerate(col_names):
            if not cname.startswith("F*"):
                continue
            rows.append({
                "target": tname,
                "term": cname,
                "pp": round(beta[ci] * 100.0, 2),
                "se_pp": round(se[ci] * 100.0, 2),
                "p": round(float(pv[ci]), 4),
                "sig": "***" if pv[ci] < 0.001 else "**" if pv[ci] < 0.01 else "*" if pv[ci] < 0.05 else "." if pv[ci] < 0.1 else "",
            })
    clean_df = pd.DataFrame(rows)
    print("=== [1] 공선성 정리 후 3종 타깃 동시 투입 TWFE (순수 시너지 항) ===")
    print(clean_df.pivot(index="term", columns="target", values="pp").to_string())
    print("\n--- 상세 p-value ---")
    print(clean_df.to_string(index=False))
    clean_df.to_csv(ROOT / "scratch/step3b_clean_joint_3targets.csv", index=False, encoding="utf-8-sig")

    # 2) Within-Festival 1:1 사례 비교표 생성 (79회차 PR #26 기준)
    pr26 = pd.read_csv(ROOT / "scratch/pr26_multitarget_79.csv", encoding="utf-8-sig")
    fest = pd.read_csv(ROOT / "unified_master_data/master_festivals.csv", dtype={"main_dong": str}, parse_dates=["start", "end"], encoding="utf-8-sig")
    m = pr26.merge(fest, on="event_id", how="left")

    # 회차별 실제 기간 평균 미세먼지·지역화폐·강수 집계
    ev_stats = []
    for _, r in m.iterrows():
        sub = p[(p["admi_cty_no"] == str(r["main_dong"])) & (p["date"] >= r["start"]) & (p["date"] <= r["end"])]
        ev_stats.append({
            "event_id": r["event_id"],
            "mean_pm10": round(sub["pm10_avg_f"].mean(), 1) if len(sub) else np.nan,
            "max_pm10": round(sub["pm10_avg_f"].max(), 1) if len(sub) else np.nan,
            "mean_pm25": round(sub["pm25_avg_f"].mean(), 1) if len(sub) else np.nan,
            "incentive_pct": round(sub["incentive_pct"].mean(), 1) if len(sub) else np.nan,
            "charge_limit": round(sub["charge_limit_manwon"].mean(), 0) if len(sub) else np.nan,
            "coupon_2025": int((sub["is_coupon_2025"].fillna(0) > 0).any()) if len(sub) else 0,
            "max_rain_mm": round(sub["rn_day_f"].max(), 1) if len(sub) else np.nan,
        })
    m = m.merge(pd.DataFrame(ev_stats), on="event_id", how="left")

    # 2회 이상 반복 개최된 축제 중 조건 변동이 큰 대표 사례 추출
    cnt_by_name = m.groupby(["city", "name"]).size()
    multi = m.set_index(["city", "name"]).loc[cnt_by_name[cnt_by_name >= 2].index].reset_index()

    show_cols = [
        "city", "name", "year", "amt_offline_pct", "amt_food_pct", "cnt_offline_pct",
        "max_rain_mm", "max_pm10", "mean_pm25", "incentive_pct", "charge_limit", "coupon_2025",
        "overlap_sports_days", "overlap_concert_days",
    ]
    multi_out = multi[show_cols].sort_values(["city", "name", "year"])
    multi_out.to_csv(ROOT / "scratch/step3b_within_festival_cases.csv", index=False, encoding="utf-8-sig")

    print("\n=== [2] PM10 나쁨(>=81) 겹친 축제 회차 확인 ===")
    print(m[m["max_pm10"] >= 81][show_cols].to_string(index=False))

    print("\n=== [3] 반복 개최 축제 중 매출 변동 폭 TOP 6 축제 (Within-Festival 후보) ===")
    spread = multi.groupby(["city", "name"])["amt_offline_pct"].agg(lambda x: x.max() - x.min()).sort_values(ascending=False)
    top_names = spread.head(6).index
    print(multi_out.set_index(["city", "name"]).loc[top_names].reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
