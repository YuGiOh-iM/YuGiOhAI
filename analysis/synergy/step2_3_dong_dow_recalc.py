# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scipy"]
# ///
"""
PR #38 리뷰 [필수] 반영:
기존 '동 + 날짜' 고정효과를 '동×요일(dong_idx * 7 + dow) + 날짜' 고정효과로 교체하고
동별 클러스터 표준오차(CR1)를 유지해 Step 2(핵심 단일 요인) 및 Step 3b(공선성 정리 동시 투입) 재계산.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

panel = pd.read_csv(
    "train_panel_data/train_panel_10cities_dong_day.csv",
    dtype={"admi_cty_no": str},
    parse_dates=["date"],
    encoding="utf-8-sig",
)
panel = panel[(panel.has_card_data == 1) & (~panel.city.isin(["과천", "이천"]))].copy()

air = pd.read_csv("extra_data_pop_air/air_quality_10cities_daily.csv", encoding="utf-8-sig")
air["date"] = pd.to_datetime(air["date"])
air["city"] = air["city"].astype(str).str.replace("시$", "", regex=True)
panel = panel.merge(air[["city", "date", "pm10_avg", "pm10_max", "pm25_avg"]].drop_duplicates(["city", "date"]), on=["city", "date"], how="left")

pop = pd.read_csv("extra_data_pop_air/pop_admdong_age_10cities_202510.csv", dtype={"admi_cty_no": str}, encoding="utf-8-sig")
pop["admi_cty_no"] = pop["admi_cty_no"].astype(str).str.strip().str.replace(".0", "", regex=False)
panel = panel.merge(pop[["admi_cty_no", "pop_total", "ratio_00_10s", "ratio_4050", "ratio_60plus"]].drop_duplicates("admi_cty_no"), on="admi_cty_no", how="left")

# City-level events
cs = panel.groupby(["city", "date"])[["same_baseball", "same_soccer", "same_concert", "long_fest_same"]].max().reset_index()
cs["city_soccer"] = (cs.same_soccer.fillna(0) > 0).astype(float)
cs["city_sports_any"] = ((cs.same_baseball.fillna(0) + cs.same_soccer.fillna(0)) > 0).astype(float)
cs["city_concert"] = (cs.same_concert.fillna(0) > 0).astype(float)
cs["long_fest_city"] = (cs.long_fest_same.fillna(0) > 0).astype(float)
panel = panel.merge(cs[["city", "date", "city_soccer", "city_sports_any", "city_concert", "long_fest_city"]], on=["city", "date"], how="left")

# Indicators
panel["F"] = (panel.fest_main.fillna(0) > 0).astype(float)
panel["pop_small_q25"] = (panel.pop_total <= panel.pop_total.quantile(0.25)).astype(float)
panel["pop_large_q75"] = (panel.pop_total >= panel.pop_total.quantile(0.75)).astype(float)
panel["ratio_60plus_high"] = (panel.ratio_60plus >= panel.ratio_60plus.quantile(0.75)).astype(float)
panel["ratio_00_10s_high"] = (panel.ratio_00_10s >= panel.ratio_00_10s.quantile(0.75)).astype(float)
panel["is_weekend"] = (panel.is_weekend.fillna(0) > 0).astype(float)
panel["charge_limit_ge50"] = (panel.charge_limit_manwon.fillna(-1) >= 50).astype(float)
panel["coupon_2025"] = (panel.is_coupon_2025.fillna(0) > 0).astype(float)
panel["coupon_phase_1"] = (panel.coupon_phase_2025.fillna(0) == 1).astype(float)
panel["pm10_bad_ge81"] = (panel.pm10_avg.fillna(-1) >= 81).astype(float)
panel["pm10_max_ge100"] = (panel.pm10_max.fillna(-1) >= 100).astype(float)
panel["pm25_mod_ge25"] = (panel.pm25_avg.fillna(-1) >= 25).astype(float)

# Codes: dong_dow = dong_idx * 7 + dow, cluster = dong_idx
dong_codes, _ = pd.factorize(panel["admi_cty_no"])
dow_codes = panel["dow"].astype(int).values
dd_codes = dong_codes * 7 + dow_codes
date_codes, _ = pd.factorize(panel["date"])
n_dong = int(dong_codes.max() + 1)
n_dd = int(dd_codes.max() + 1)
n_date = int(date_codes.max() + 1)
dong_slices = [np.where(dong_codes == g)[0] for g in range(n_dong)]


def twfe_demean_dd(arr, n_iter=8):
    x = arr.astype(float).copy()
    dd_cnt = np.bincount(dd_codes, minlength=n_dd)
    dt_cnt = np.bincount(date_codes, minlength=n_date)
    for _ in range(n_iter):
        m1 = np.bincount(dd_codes, weights=x, minlength=n_dd) / np.maximum(dd_cnt, 1)
        x -= m1[dd_codes]
        m2 = np.bincount(date_codes, weights=x, minlength=n_date) / np.maximum(dt_cnt, 1)
        x -= m2[date_codes]
    return x


TARGETS = ["amt_offline", "amt_food", "amt_retail", "amt_leisure", "cnt_offline"]
Y_dm = {t: twfe_demean_dd(np.log1p(panel[t].clip(lower=0).values)) for t in TARGETS}
F_vec = panel["F"].values
F_dm = twfe_demean_dd(F_vec)

# 1. Single-factor TWFE (dong x dow + date FE)
SINGLE_FACTORS = [
    "pop_small_q25", "pop_large_q75", "ratio_60plus_high", "ratio_00_10s_high",
    "is_weekend", "charge_limit_ge50", "coupon_2025", "coupon_phase_1",
    "city_soccer", "city_sports_any", "city_concert", "long_fest_city",
    "pm10_bad_ge81", "pm10_max_ge100", "pm25_mod_ge25",
]

print("=== [동×요일 + 날짜 FE] 단일 요인 순수 시너지 (F × Z, **p<0.05, *p<0.10) ===")
rows = []
for zcol in SINGLE_FACTORS:
    z = panel[zcol].fillna(0).values
    fz = F_vec * z
    n_both = int(fz.sum())
    z_dm = twfe_demean_dd(z)
    fz_dm = twfe_demean_dd(fz)
    z_id = np.std(z_dm) > 1e-6
    X = np.column_stack([F_dm, z_dm, fz_dm]) if z_id else np.column_stack([F_dm, fz_dm])
    XtX_inv = np.linalg.inv(X.T @ X)
    idx_fz = 2 if z_id else 1
    row = {"요인": zcol, "겹침일": n_both}
    for t in TARGETS:
        y = Y_dm[t]
        beta = XtX_inv @ (X.T @ y)
        resid = y - X @ beta
        G = np.zeros((n_dong, X.shape[1]))
        for gi, idxs in enumerate(dong_slices):
            G[gi] = (X[idxs] * resid[idxs, None]).sum(axis=0)
        V = (n_dong / (n_dong - 1)) * (XtX_inv @ (G.T @ G) @ XtX_inv)
        b_fz = beta[idx_fz]
        p_fz = float(2 * (1 - stats.t.cdf(abs(b_fz / np.sqrt(V[idx_fz, idx_fz])), df=n_dong - 1)))
        sig = "**" if p_fz < 0.05 else ("*" if p_fz < 0.10 else "")
        row[t] = f"{np.expm1(b_fz)*100:+.1f}%p{sig} ({p_fz:.3f})"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

# 2. Joint 3-target TWFE (Step 3b exact spec, but with dong x dow + date FE!)
JOINT_Z = ["pop_small_q25", "is_weekend", "charge_limit_ge50", "coupon_2025", "pm25_mod_ge25"]
print("\n=== [동×요일 + 날짜 FE] 동시 투입(Step 3b) 3종 타깃 독립 시너지 ===")
cols_X = [F_dm]
names_X = ["F"]
for zcol in JOINT_Z:
    z = panel[zcol].fillna(0).values
    z_dm = twfe_demean_dd(z)
    if np.std(z_dm) > 1e-6:
        cols_X.append(z_dm)
        names_X.append(zcol)
    cols_X.append(twfe_demean_dd(F_vec * z))
    names_X.append(f"F*{zcol}")

X_j = np.column_stack(cols_X)
XtX_inv = np.linalg.inv(X_j.T @ X_j)
j_rows = []
for zcol in JOINT_Z:
    idx = names_X.index(f"F*{zcol}")
    r = {"교호작용": f"F * {zcol}"}
    for t in ["amt_offline", "amt_food", "cnt_offline"]:
        y = Y_dm[t]
        beta = XtX_inv @ (X_j.T @ y)
        resid = y - X_j @ beta
        G = np.zeros((n_dong, X_j.shape[1]))
        for gi, idxs in enumerate(dong_slices):
            G[gi] = (X_j[idxs] * resid[idxs, None]).sum(axis=0)
        V = (n_dong / (n_dong - 1)) * (XtX_inv @ (G.T @ G) @ XtX_inv)
        b_fz = beta[idx]
        p_fz = float(2 * (1 - stats.t.cdf(abs(b_fz / np.sqrt(V[idx, idx])), df=n_dong - 1)))
        sig = "**" if p_fz < 0.05 else ("*" if p_fz < 0.10 else "")
        r[t] = f"{np.expm1(b_fz)*100:+.2f}%p{sig} (p={p_fz:.4f})"
    j_rows.append(r)
print(pd.DataFrame(j_rows).to_string(index=False))
