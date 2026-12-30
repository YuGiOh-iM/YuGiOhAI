import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(".")
OUT_EXTRA = ROOT / "scratch/step2b_extra_twfe_synergy.csv"
OUT_ALL = ROOT / "scratch/step2_all_factors_twfe.csv"
TARGETS = ["amt_offline", "amt_food", "amt_retail", "amt_leisure", "cnt_offline"]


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


def pct(b: float) -> float:
    return (np.exp(b) - 1.0) * 100.0


def main():
    print("1) 데이터 로드 및 시(city) 단위 집계 변수 생성 중...")
    p = pd.read_csv(
        ROOT / "train_panel_data/train_panel_10cities_dong_day.csv",
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p = p[(~p.city.isin(["과천", "이천"])) & (p.has_card_data == 1)].copy()

    air = pd.read_csv(
        ROOT / "extra_data_pop_air/air_quality_10cities_daily.csv",
        usecols=["date", "city", "pm10_max_f", "air_bad_any"],
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    pop = pd.read_csv(
        ROOT / "extra_data_pop_air/pop_admdong_age_10cities_202510.csv",
        usecols=["admi_cty_no", "ratio_00_10s", "ratio_4050", "mean_age"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    p = p.merge(air, on=["date", "city"], how="left").merge(pop, on="admi_cty_no", how="left")

    # 같은 시(city) × 날짜(date) 기준 집계 변수
    grp = p.groupby(["date", "city"])
    p["city_baseball"] = grp["same_baseball"].transform("max").fillna(0)
    p["city_soccer"] = grp["same_soccer"].transform("max").fillna(0)
    p["city_concert"] = grp["same_concert"].transform("max").fillna(0)
    p["city_sports_att_max"] = grp["same_sports_attendance"].transform("max").fillna(0)
    p["city_concert_seats_max"] = grp["same_concert_venue_seats"].transform("max").fillna(0)
    p["long_fest_city"] = grp["long_fest_main"].transform("max").fillna(0)
    p["city_fest_cnt"] = grp["fest_main"].transform("sum").fillna(0)

    F = (p["fest_main"].fillna(0).values > 0).astype(np.float64)

    r0010_q75 = p["ratio_00_10s"].quantile(0.75)
    r4050_q75 = p["ratio_4050"].quantile(0.75)
    mage_q75 = p["mean_age"].quantile(0.75)

    factors = {
        # 1. 스포츠·콘서트 (시 전체 & 통합 & 규모별)
        "same_nb_sports_any": ((p["same_baseball"].fillna(0) + p["nb_baseball"].fillna(0) + p["same_soccer"].fillna(0) + p["nb_soccer"].fillna(0)) > 0).values.astype(float),
        "city_baseball": (p["city_baseball"] > 0).values.astype(float),
        "city_soccer": (p["city_soccer"] > 0).values.astype(float),
        "city_sports_any": ((p["city_baseball"] + p["city_soccer"]) > 0).values.astype(float),
        "city_concert": (p["city_concert"] > 0).values.astype(float),
        "city_sports_big_10k": (p["city_sports_att_max"] >= 10000).values.astype(float),
        "city_concert_big_5k": (p["city_concert_seats_max"] >= 5000).values.astype(float),
        # 2. 기상 세부 구간 & 개별 특보
        "temp_hot_avg25": (p["ta_avg_f"].fillna(-99) >= 25).values.astype(float),
        "temp_hot_max28": (p["ta_max_f"].fillna(-99) >= 28).values.astype(float),
        "temp_cool_le12": (p["ta_avg_f"].fillna(99) <= 12).values.astype(float),
        "temp_cold_le5": (p["ta_avg_f"].fillna(99) <= 5).values.astype(float),
        "warn_heat": (p["폭염"].fillna(0) > 0).values.astype(float),
        "warn_rain": (p["호우"].fillna(0) > 0).values.astype(float),
        "warn_wind": (p["강풍"].fillna(0) > 0).values.astype(float),
        "warn_dry": (p["건조"].fillna(0) > 0).values.astype(float),
        # 3. 달력·미세먼지 확장
        "is_holiday_eve": (p["is_holiday_eve"].fillna(0) > 0).values.astype(float),
        "air_bad_any": (p["air_bad_any"].fillna(0) > 0).values.astype(float),
        "pm10_max_ge100": (p["pm10_max_f"].fillna(0) >= 100).values.astype(float),
        # 4. 축제 겹침 확장
        "long_fest_city": (p["long_fest_city"] > 0).values.astype(float),
        "long_fest_nb": (p["long_fest_nb"].fillna(0) > 0).values.astype(float),
        "multi_fest_city": (p["city_fest_cnt"] >= 2).values.astype(float),
        # 5. 인구·지역화폐 확장
        "ratio_00_10s_high": (p["ratio_00_10s"] >= r0010_q75).fillna(False).values.astype(float),
        "ratio_4050_high": (p["ratio_4050"] >= r4050_q75).fillna(False).values.astype(float),
        "mean_age_high": (p["mean_age"] >= mage_q75).fillna(False).values.astype(float),
        "charge_limit_ge70": (p["charge_limit_manwon"].fillna(0) >= 70).values.astype(float),
    }

    # 소비쿠폰 차수별 자동 추가
    phases = p["coupon_phase_2025"].dropna().astype(str).unique()
    for ph in sorted(phases):
        if ph.strip() in ("", "0", "0.0", "none", "None"):
            continue
        factors[f"coupon_phase_{ph}"] = (p["coupon_phase_2025"].astype(str) == ph).values.astype(float)

    dong_idx, dongs = pd.factorize(p["admi_cty_no"])
    date_idx, dates = pd.factorize(p["date"])
    n_dong, n_date = len(dongs), len(dates)

    print("2) 타깃 5종 TWFE demean 중...")
    Y_raw = np.column_stack([np.log1p(p[t].fillna(0).clip(lower=0).values) for t in TARGETS])
    Y_d = demean_twfe(Y_raw, dong_idx, date_idx, n_dong, n_date)

    print(f"3) 추가 외부 요인 {len(factors)}종 × 타깃 5종 추정 중...")
    rows, skipped = [], []
    for fname, Z in factors.items():
        n_overlap = int((F * Z).sum())
        if n_overlap < 5:
            skipped.append((fname, n_overlap))
            continue

        X_d = demean_twfe(np.column_stack([F, Z, F * Z]), dong_idx, date_idx, n_dong, n_date)
        keep_z = X_d.var(axis=0)[1] > 1e-10
        X_use = X_d[:, [0, 1, 2]] if keep_z else X_d[:, [0, 2]]

        for ti, tname in enumerate(TARGETS):
            beta, se, pv = ols_cluster_se(Y_d[:, ti], X_use, dong_idx, n_dong)
            if keep_z:
                b_f, b_z, b_fz, se_fz, p_fz = beta[0], beta[1], beta[2], se[2], pv[2]
            else:
                b_f, b_z, b_fz, se_fz, p_fz = beta[0], np.nan, beta[1], se[1], pv[1]
            rows.append({
                "factor": fname,
                "target": tname,
                "overlap_days": n_overlap,
                "fest_only_pct": round(pct(b_f), 3),
                "factor_only_pct": round(pct(b_z), 3) if np.isfinite(b_z) else np.nan,
                "synergy_pp": round(b_fz * 100.0, 3),
                "synergy_se_pp": round(se_fz * 100.0, 3),
                "synergy_p": round(float(p_fz), 5),
                "sig": "***" if p_fz < 0.001 else "**" if p_fz < 0.01 else "*" if p_fz < 0.05 else "",
            })

    extra_df = pd.DataFrame(rows)
    extra_df.to_csv(OUT_EXTRA, index=False, encoding="utf-8-sig")

    # 기존 step2 결과와 통합 저장
    base_path = ROOT / "scratch/step2_twfe_synergy.csv"
    if base_path.exists():
        base_df = pd.read_csv(base_path, encoding="utf-8-sig")
        all_df = pd.concat([base_df, extra_df], ignore_index=True).drop_duplicates(subset=["factor", "target"], keep="last")
        all_df.to_csv(OUT_ALL, index=False, encoding="utf-8-sig")
        print(f"통합 저장 완료: {OUT_ALL} ({len(all_df)}행)")

    print("\n=== [1] 겹침 5일 미만 제외 요인 목록 ===")
    for k, n_ov in skipped:
        print(f"  - {k}: {n_ov}일")

    print("\n=== [2] 추가 요인 중 p < 0.05 유의 시너지 (전 업종) ===")
    sig_df = extra_df[extra_df["synergy_p"] < 0.05].sort_values(["target", "synergy_p"])
    if len(sig_df):
        print(sig_df.to_string(index=False))
    else:
        print("  (p < 0.05 없음)")

    print("\n=== [3] 추가 요인 [전체매출 amt_offline] 상위 12개 (p순) ===")
    print(extra_df[extra_df["target"] == "amt_offline"].sort_values("synergy_p").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
