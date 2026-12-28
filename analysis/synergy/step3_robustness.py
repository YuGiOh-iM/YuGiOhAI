import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(".")
KEY_FACTORS = ["pop_small_q25", "ratio_60plus_high", "charge_limit_ge50", "is_weekend", "pm10_bad_ge81"]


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
    XtX = X_d.T @ X_d
    XtX_inv = np.linalg.pinv(XtX)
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


def load_panel():
    p = pd.read_csv(
        ROOT / "train_panel_data/train_panel_10cities_dong_day.csv",
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p = p[(~p.city.isin(["과천", "이천"])) & (p.has_card_data == 1)].copy()
    air = pd.read_csv(
        ROOT / "extra_data_pop_air/air_quality_10cities_daily.csv",
        usecols=["date", "city", "pm10_avg_f"],
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    pop = pd.read_csv(
        ROOT / "extra_data_pop_air/pop_admdong_age_10cities_202510.csv",
        usecols=["admi_cty_no", "pop_total", "ratio_60plus"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    p = p.merge(air, on=["date", "city"], how="left").merge(pop, on="admi_cty_no", how="left")

    pop_q25 = p["pop_total"].quantile(0.25)
    r60_q75 = p["ratio_60plus"].quantile(0.75)
    p["F"] = (p["fest_main"].fillna(0) > 0).astype(float)
    p["pop_small_q25"] = (p["pop_total"] <= pop_q25).fillna(False).astype(float)
    p["ratio_60plus_high"] = (p["ratio_60plus"] >= r60_q75).fillna(False).astype(float)
    p["charge_limit_ge50"] = (p["charge_limit_manwon"].fillna(0) >= 50).astype(float)
    p["is_weekend"] = (p["is_weekend"].fillna(0) > 0).astype(float)
    p["pm10_bad_ge81"] = (p["pm10_avg_f"].fillna(0) >= 81).astype(float)
    return p


def run_joint(df, target="amt_offline"):
    dong_idx, dongs = pd.factorize(df["admi_cty_no"])
    date_idx, dates = pd.factorize(df["date"])
    n_dong, n_date = len(dongs), len(dates)

    cols = ["F", "charge_limit_ge50", "pm10_bad_ge81"] + [f"F*{k}" for k in KEY_FACTORS]
    X_raw = np.column_stack([
        df["F"].values,
        df["charge_limit_ge50"].values,
        df["pm10_bad_ge81"].values,
        *[df["F"].values * df[k].values for k in KEY_FACTORS],
    ])
    y_raw = np.log1p(df[target].fillna(0).clip(lower=0).values)[:, None]
    mat_d = demean_twfe(np.hstack([y_raw, X_raw]), dong_idx, date_idx, n_dong, n_date)
    beta, se, p = ols_cluster_se(mat_d[:, 0], mat_d[:, 1:], dong_idx, n_dong)
    return pd.DataFrame({
        "term": cols,
        "pp": np.round(beta * 100.0, 2),
        "se_pp": np.round(se * 100.0, 2),
        "p": np.round(p, 5),
        "sig": ["***" if x < 0.001 else "**" if x < 0.01 else "*" if x < 0.05 else "" for x in p],
    })


def main():
    # 1) 5개 업종 전체 유의 결과 요약
    s2 = pd.read_csv(ROOT / "scratch/step2_twfe_synergy.csv", encoding="utf-8-sig")
    print("=== [1] Step 2 전 업종 p < 0.05 유의 시너지 ===")
    print(s2[s2["synergy_p"] < 0.05].sort_values(["target", "synergy_p"]).to_string(index=False))

    # 2) 다중 요인 동시 투입 회귀
    p = load_panel()
    print("\n=== [2] 다중 요인 동시 투입 TWFE (amt_offline) ===")
    joint = run_joint(p, "amt_offline")
    print(joint.to_string(index=False))

    # 3) Leave-One-City-Out 민감도 (F*pop_small_q25, F*ratio_60plus_high, F*charge_limit_ge50, F*pm10_bad_ge81)
    print("\n=== [3] Leave-One-City-Out 민감도 (동시 투입 기준, %p) ===")
    loco_rows = []
    for city in sorted(p["city"].unique()):
        sub = p[p["city"] != city]
        j = run_joint(sub, "amt_offline").set_index("term")
        row = {"drop_city": city}
        for k in ["F*pop_small_q25", "F*ratio_60plus_high", "F*charge_limit_ge50", "F*is_weekend", "F*pm10_bad_ge81"]:
            row[k.replace("F*", "")] = f"{j.loc[k, 'pp']:+.1f}({j.loc[k, 'sig'] or '-'})"
        loco_rows.append(row)
    loco_df = pd.DataFrame(loco_rows)
    print(loco_df.to_string(index=False))

    joint.to_csv(ROOT / "scratch/step3_joint_twfe.csv", index=False, encoding="utf-8-sig")
    loco_df.to_csv(ROOT / "scratch/step3_loco_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("\n저장 완료: scratch/step3_joint_twfe.csv, scratch/step3_loco_sensitivity.csv")


if __name__ == "__main__":
    main()
