import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(".")
OUT_CSV = ROOT / "scratch/step2_twfe_synergy.csv"
TARGETS = ["amt_offline", "amt_food", "amt_retail", "amt_leisure", "cnt_offline"]


def demean_twfe(mat: np.ndarray, dong_idx: np.ndarray, date_idx: np.ndarray, n_dong: int, n_date: int, tol: float = 1e-7, max_iter: int = 40):
    """동 FE + 날짜 FE 이원고정효과(TWFE) 교대 투영 demean."""
    X = mat.astype(np.float64, copy=True)
    dong_cnt = np.bincount(dong_idx, minlength=n_dong).astype(np.float64)
    date_cnt = np.bincount(date_idx, minlength=n_date).astype(np.float64)
    dong_cnt = np.where(dong_cnt == 0, 1.0, dong_cnt)
    date_cnt = np.where(date_cnt == 0, 1.0, date_cnt)

    for _ in range(max_iter):
        # 1) 동 평균 제거
        d_mean = np.zeros((n_dong, X.shape[1]), dtype=np.float64)
        np.add.at(d_mean, dong_idx, X)
        d_mean /= dong_cnt[:, None]
        X -= d_mean[dong_idx]

        # 2) 날짜 평균 제거
        t_mean = np.zeros((n_date, X.shape[1]), dtype=np.float64)
        np.add.at(t_mean, date_idx, X)
        t_mean /= date_cnt[:, None]
        X -= t_mean[date_idx]

        if np.max(np.abs(t_mean)) < tol:
            break
    return X


def ols_cluster_se(y_d: np.ndarray, X_d: np.ndarray, dong_idx: np.ndarray, n_dong: int):
    """FWL demean된 데이터에서 OLS 계수 및 동별 클러스터 표준오차(CR1) 계산."""
    XtX = X_d.T @ X_d
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X_d.T @ y_d)
    resid = y_d - X_d @ beta

    n, k = X_d.shape
    score = X_d * resid[:, None]
    cluster_sum = np.zeros((n_dong, k), dtype=np.float64)
    np.add.at(cluster_sum, dong_idx, score)
    meat = cluster_sum.T @ cluster_sum

    # CR1 유한표본 보정
    G = n_dong
    dof_scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = dof_scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stat = beta / se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=max(G - 1, 1))
    return beta, se, t_stat, p_val


def pct(b: float) -> float:
    return (np.exp(b) - 1.0) * 100.0


def main():
    print("1) 데이터 로드 및 병합 중...")
    p = pd.read_csv(
        ROOT / "train_panel_data/train_panel_10cities_dong_day.csv",
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p = p[(~p.city.isin(["과천", "이천"])) & (p.has_card_data == 1)].copy()

    # 미세먼지 병합
    air = pd.read_csv(
        ROOT / "extra_data_pop_air/air_quality_10cities_daily.csv",
        usecols=["date", "city", "pm10_avg_f", "pm25_avg_f", "pm10_bad", "pm25_bad"],
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p = p.merge(air, on=["date", "city"], how="left")

    # 인구 구조 병합
    pop = pd.read_csv(
        ROOT / "extra_data_pop_air/pop_admdong_age_10cities_202510.csv",
        usecols=["admi_cty_no", "pop_total", "ratio_2030", "ratio_60plus"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    p = p.merge(pop, on="admi_cty_no", how="left")

    # 상권 급변 동·기간 플래그 생성
    surge = pd.read_csv(ROOT / "hourly_panel_data/매출급변_동_기간.csv", dtype={"admi_cty_no": str}, encoding="utf-8-sig")
    surge["lo"] = pd.to_datetime(surge.start_month + "-01")
    surge["hi"] = pd.to_datetime(surge.end_month + "-01") + pd.offsets.MonthEnd(0)
    is_surge = np.zeros(len(p), dtype=np.int8)
    for _, r in surge.iterrows():
        m = (p["admi_cty_no"].values == r["admi_cty_no"]) & (p["date"].values >= r["lo"].to_datetime64()) & (p["date"].values <= r["hi"].to_datetime64())
        is_surge |= m.astype(np.int8)
    p["is_surge"] = is_surge

    print(f"분석 행 수: {len(p):,}행, 동 수: {p['admi_cty_no'].nunique()}개, 날짜 수: {p['date'].nunique()}일")

    # 축제 변수 (F)
    F = (p["fest_main"].fillna(0).values > 0).astype(np.float64)

    # 외부 요인 6개 군 (Z)
    pop_q25, pop_q75 = p["pop_total"].quantile(0.25), p["pop_total"].quantile(0.75)
    r2030_q75 = p["ratio_2030"].quantile(0.75)
    r60_q75 = p["ratio_60plus"].quantile(0.75)

    factors = {
        # 1. 정책·지역화폐
        "charge_limit_ge50": (p["charge_limit_manwon"].fillna(0) >= 50).values.astype(float),
        "cashback_special": (p["cashback_pct"].fillna(0) > 0).values.astype(float),
        "localpay_grade_A": (p["localpay_grade"].fillna("") == "A").values.astype(float),
        "incentive_ge10": (p["incentive_pct"].fillna(0) >= 10).values.astype(float),
        "coupon_2025": (p["is_coupon_2025"].fillna(0) > 0).values.astype(float),
        # 2. 스포츠·콘서트 (개최+인접)
        "same_nb_baseball": ((p["same_baseball"].fillna(0) + p["nb_baseball"].fillna(0)) > 0).values.astype(float),
        "same_nb_soccer": ((p["same_soccer"].fillna(0) + p["nb_soccer"].fillna(0)) > 0).values.astype(float),
        "same_nb_concert": ((p["same_concert"].fillna(0) + p["nb_concert"].fillna(0)) > 0).values.astype(float),
        # 3. 미세먼지
        "air_good": ((p["pm10_avg_f"].fillna(999) <= 30) & (p["pm25_avg_f"].fillna(999) <= 15)).values.astype(float),
        "pm10_bad_ge81": (p["pm10_avg_f"].fillna(0) >= 81).values.astype(float),
        "pm25_mod_ge25": (p["pm25_avg_f"].fillna(0) >= 25).values.astype(float),
        "pm25_bad_ge36": (p["pm25_avg_f"].fillna(0) >= 36).values.astype(float),
        # 4. 기상·달력
        "temp_pleasant_15_25": ((p["ta_avg_f"].fillna(-99) >= 15) & (p["ta_avg_f"].fillna(-99) <= 25)).values.astype(float),
        "is_rainy": (p["is_rainy"].fillna(0) > 0).values.astype(float),
        "is_heavy_rain_20": (p["is_heavy_rain"].fillna(0) > 0).values.astype(float),
        "weather_warning": (p["특보_아무거나"].fillna(0) > 0).values.astype(float),
        "is_weekend": (p["is_weekend"].fillna(0) > 0).values.astype(float),
        "is_holiday": (p["is_holiday"].fillna(0) > 0).values.astype(float),
        "mourning": (p["mourning"].fillna(0) > 0).values.astype(float),
        # 5. 겹침·상권 변화
        "long_fest_same": (p["long_fest_same"].fillna(0) > 0).values.astype(float),
        "is_surge_dong": p["is_surge"].values.astype(float),
        # 6. 인구 구조 (교호작용 전용 — 동 FE와 공선성이므로 Z 자체는 FE에 흡수됨)
        "pop_small_q25": (p["pop_total"] <= pop_q25).fillna(False).values.astype(float),
        "pop_large_q75": (p["pop_total"] >= pop_q75).fillna(False).values.astype(float),
        "ratio_2030_high": (p["ratio_2030"] >= r2030_q75).fillna(False).values.astype(float),
        "ratio_60plus_high": (p["ratio_60plus"] >= r60_q75).fillna(False).values.astype(float),
    }

    dong_idx, dong_uniques = pd.factorize(p["admi_cty_no"])
    date_idx, date_uniques = pd.factorize(p["date"])
    n_dong, n_date = len(dong_uniques), len(date_uniques)

    # 타깃 log1p 변환 및 일괄 demean
    print("2) 타깃 변수 TWFE demean 중...")
    Y_raw = np.column_stack([np.log1p(p[t].fillna(0).clip(lower=0).values) for t in TARGETS])
    Y_d = demean_twfe(Y_raw, dong_idx, date_idx, n_dong, n_date)

    # 요인별 순수 시너지 (F x Z) 추정
    print("3) 외부 요인 25종 × 타깃 5종 순수 시너지 추정 중...")
    rows = []
    for fname, Z in factors.items():
        n_overlap = int((F * Z).sum())
        if n_overlap < 5:
            continue

        FZ = F * Z
        X_raw = np.column_stack([F, Z, FZ])
        X_d = demean_twfe(X_raw, dong_idx, date_idx, n_dong, n_date)

        # 인구/달력 등 FE와 공선인 Z 열은 분산이 ~0 이므로 자동 제외
        col_var = X_d.var(axis=0)
        keep_z = col_var[1] > 1e-10
        X_use = X_d[:, [0, 1, 2]] if keep_z else X_d[:, [0, 2]]

        for ti, tname in enumerate(TARGETS):
            beta, se, t_stat, p_val = ols_cluster_se(Y_d[:, ti], X_use, dong_idx, n_dong)
            if keep_z:
                b_f, b_z, b_fz = beta[0], beta[1], beta[2]
                se_fz, p_fz = se[2], p_val[2]
            else:
                b_f, b_z, b_fz = beta[0], np.nan, beta[1]
                se_fz, p_fz = se[1], p_val[1]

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

    res = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {OUT_CSV} ({len(res)}행)")

    print("\n=== [전체매출 amt_offline] 유의한 순수 시너지 TOP 12 (p순) ===")
    sub = res[res["target"] == "amt_offline"].sort_values("synergy_p")
    print(sub.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
