import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(".")


def build_event_dataset():
    pr26 = pd.read_csv(ROOT / "scratch/pr26_multitarget_79.csv", encoding="utf-8-sig")
    fest = pd.read_csv(
        ROOT / "unified_master_data/master_festivals.csv",
        dtype={"main_dong": str},
        parse_dates=["start", "end"],
        encoding="utf-8-sig",
    )
    pop = pd.read_csv(
        ROOT / "extra_data_pop_air/pop_admdong_age_10cities_202510.csv",
        usecols=["admi_cty_no", "pop_total", "ratio_2030", "ratio_60plus"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    panel = pd.read_csv(
        ROOT / "train_panel_data/train_panel_10cities_dong_day.csv",
        usecols=["admi_cty_no", "has_card_data", "fest_main", "amt_offline", "amt_food"],
        dtype={"admi_cty_no": str},
        encoding="utf-8-sig",
    )
    clean_p = panel[(panel["has_card_data"] == 1) & (panel["fest_main"].fillna(0) == 0)].copy()
    dong_base = clean_p.groupby("admi_cty_no").agg(
        dong_daily_amt=("amt_offline", "median"),
        dong_daily_food=("amt_food", "median"),
    ).reset_index()
    dong_base["food_share"] = dong_base["dong_daily_food"] / dong_base["dong_daily_amt"].clip(lower=1.0)

    df = pr26.merge(fest, on="event_id", how="left", suffixes=("", "_m"))
    df["main_dong"] = df["main_dong"].astype(str)
    df = df.merge(dong_base, left_on="main_dong", right_on="admi_cty_no", how="left")
    df = df.merge(pop, left_on="main_dong", right_on="admi_cty_no", how="left", suffixes=("", "_pop"))

    df["month"] = df["start"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["log_dong_amt"] = np.log1p(df["dong_daily_amt"].clip(lower=0))
    df["log_pop"] = np.log1p(df["pop_total"].clip(lower=0))
    df["budget_missing"] = df["total_cost_won"].isna().astype(int)
    df["budget_eok"] = df["total_cost_won"] / 1e8
    df["log_budget"] = np.log1p(df["budget_eok"].fillna(0).clip(lower=0))
    df["ticket_chg_pct"] = ((1.0 + df["amt_offline_pct"] / 100.0) / (1.0 + df["cnt_offline_pct"] / 100.0) - 1.0) * 100.0
    df["w_wls"] = 1.0 / (df["amt_offline_폭"].clip(lower=0.05) ** 2)

    def to_bin(s):
        if pd.api.types.is_numeric_dtype(s):
            return (s.fillna(0) > 0).astype(int)
        v = s.fillna("").astype(str).str.strip().str.lower()
        return (~v.isin(["", "0", "0.0", "false", "n", "no", "x", "nan", "none", "없음", "평일", "미포함"])).astype(int)

    df["weekend"] = to_bin(df["weekend"])
    df["holiday_overlap"] = to_bin(df["holiday_overlap"])
    return df


def run_step1(df: pd.DataFrame):
    print("=== [Step 1-1] 상권 규모(3분위) × 음식업 비중(중앙값) 교차 매트릭스 ===")
    df["scale_grp"] = pd.qcut(df["dong_daily_amt"], q=3, labels=["소규모(하위33%)", "중규모(중위33%)", "대규모(상위33%)"])
    df["food_grp"] = np.where(df["food_share"] >= df["food_share"].median(), "음식업높음", "음식업낮음")
    mat = df.groupby(["scale_grp", "food_grp"], observed=False).agg(
        n=("event_id", "size"),
        amt_offline_mean=("amt_offline_pct", "mean"),
        amt_food_mean=("amt_food_pct", "mean"),
        cnt_offline_mean=("cnt_offline_pct", "mean"),
        any_inc_rate=("any_inc", lambda x: x.mean() * 100.0),
    ).round(2)
    print(mat.to_string())

    print("\n=== [Step 1-2] 예산(결산액) 구간별 효과 & 상관관계 ===")
    bins = [-1, 1, 5, 10, 1e6]
    labels = ["1억 미만", "1~5억", "5~10억", "10억 이상"]
    df["budget_grp"] = pd.cut(df["budget_eok"], bins=bins, labels=labels).astype(object).fillna("미공시")
    b_tbl = df.groupby("budget_grp").agg(
        n=("event_id", "size"),
        amt_offline_mean=("amt_offline_pct", "mean"),
        amt_food_mean=("amt_food_pct", "mean"),
        cnt_offline_mean=("cnt_offline_pct", "mean"),
        ticket_chg_mean=("ticket_chg_pct", "mean"),
    ).round(2)
    print(b_tbl.to_string())

    b_sub = df.dropna(subset=["total_cost_won"])
    for col in ["amt_offline_pct", "amt_food_pct", "cnt_offline_pct"]:
        r, p = stats.spearmanr(b_sub["total_cost_won"], b_sub[col])
        print(f"  Spearman(예산, {col}): r={r:+.3f}, p={p:.4f} (n={len(b_sub)})")

    print("\n=== [Step 1-3] 테마(type)별 평균 효과 및 객단가 변화 ===")
    t_tbl = df.groupby("type").agg(
        n=("event_id", "size"),
        amt_offline_mean=("amt_offline_pct", "mean"),
        amt_food_mean=("amt_food_pct", "mean"),
        cnt_offline_mean=("cnt_offline_pct", "mean"),
        ticket_chg_mean=("ticket_chg_pct", "mean"),
    ).sort_values("amt_offline_mean", ascending=False).round(2)
    print(t_tbl.to_string())

    print("\n=== [Step 1-4] 역분산 가중 WLS (weight = 1 / width90^2) ===")
    feat_cols = ["log_dong_amt", "food_share", "log_pop", "days", "weekend", "holiday_overlap", "log_budget", "budget_missing"]
    X = df[feat_cols].fillna(df[feat_cols].median()).values
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    X_des = np.column_stack([np.ones(len(df)), X_std])
    y = df["amt_offline_pct"].values
    w = df["w_wls"].values
    W_sq = np.sqrt(w)[:, None]
    beta = np.linalg.lstsq(X_des * W_sq, y * np.sqrt(w), rcond=None)[0]
    pred = X_des @ beta
    y_wmean = np.average(y, weights=w)
    w_r2 = 1.0 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - y_wmean) ** 2)
    print(f"  Weighted R² = {w_r2:.4f}")
    wls_df = pd.DataFrame({"feature": ["intercept"] + feat_cols, "std_coef_pp": np.round(beta, 2)})
    print(wls_df.to_string(index=False))


def run_step4_simulator(df: pd.DataFrame):
    print("\n=== [Step 4-1] What-If 시뮬레이터 79회차 LOOCV 검증 (타깃: amt_offline_pct) ===")
    num_cols = ["log_dong_amt", "food_share", "log_pop", "days", "month_sin", "month_cos", "weekend", "holiday_overlap", "log_budget", "budget_missing"]
    cat_cols = ["type"]
    X = df[num_cols + cat_cols].copy()
    y = df["amt_offline_pct"].values

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    models = {
        "Ridge(alpha=10)": Pipeline([("pre", pre), ("reg", Ridge(alpha=10.0))]),
        "GBR(depth=2, n=60)": Pipeline([("pre", pre), ("reg", GradientBoostingRegressor(max_depth=2, n_estimators=60, learning_rate=0.05, subsample=0.8, random_state=42))]),
        "GBR(depth=3, n=80)": Pipeline([("pre", pre), ("reg", GradientBoostingRegressor(max_depth=3, n_estimators=80, learning_rate=0.05, subsample=0.8, random_state=42))]),
    }

    loo = LeaveOneOut()
    best_name, best_r2, best_pipe, best_preds = None, -999, None, None
    for name, pipe in models.items():
        preds = np.zeros(len(df))
        for tr, te in loo.split(X):
            pipe.fit(X.iloc[tr], y[tr])
            preds[te[0]] = pipe.predict(X.iloc[te])[0]
        mae = mean_absolute_error(y, preds)
        rmse = np.sqrt(mean_squared_error(y, preds))
        r2 = r2_score(y, preds)
        sp = stats.spearmanr(y, preds).statistic
        print(f"  {name:20s} | MAE={mae:5.2f}%p | RMSE={rmse:5.2f}%p | LOOCV R²={r2:+.4f} | Spearman r={sp:+.4f}")
        if r2 > best_r2:
            best_name, best_r2, best_pipe, best_preds = name, r2, pipe, preds

    # 전체 79회차로 3종 타깃 최종 적합
    fitted = {}
    for t in ["amt_offline_pct", "amt_food_pct", "cnt_offline_pct"]:
        m = Pipeline([
            ("pre", pre),
            ("reg", GradientBoostingRegressor(max_depth=2, n_estimators=60, learning_rate=0.05, subsample=0.8, random_state=42)),
        ])
        m.fit(X, df[t].values)
        fitted[t] = m

    # 유사 과거 축제 검색용 표준화 벡터
    sim_cols = ["log_dong_amt", "food_share", "log_pop", "days", "weekend", "log_budget"]
    sim_sc = StandardScaler().fit(df[sim_cols].fillna(df[sim_cols].median()))
    hist_vec = sim_sc.transform(df[sim_cols].fillna(df[sim_cols].median()))

    def simulate(scenario_name: str, cfg: dict):
        row = pd.DataFrame([{
            "log_dong_amt": np.log1p(cfg["dong_daily_amt"]),
            "food_share": cfg["food_share"],
            "log_pop": np.log1p(cfg["pop_total"]),
            "days": cfg["days"],
            "month_sin": np.sin(2 * np.pi * cfg["month"] / 12.0),
            "month_cos": np.cos(2 * np.pi * cfg["month"] / 12.0),
            "weekend": cfg["weekend"],
            "holiday_overlap": cfg["holiday_overlap"],
            "log_budget": np.log1p(cfg["budget_eok"]),
            "budget_missing": 0,
            "type": cfg["type"],
        }])
        preds = {t: round(float(fitted[t].predict(row)[0]), 2) for t in fitted}

        # Step 2/3 검증 기반 리스크·시너지 배지
        badges = []
        if cfg["pop_total"] <= df["pop_total"].quantile(0.25):
            badges.append({"type": "SYNERGY", "label": "소규모 상권 집중 효과", "note": "TWFE 순수 시너지 +25.2%p (음식업 +31.7%p, p<0.01)"})
        if cfg["weekend"] == 1:
            badges.append({"type": "SYNERGY", "label": "주말 개최 시너지", "note": "TWFE 음식업 순수 시너지 +22.6%p (p=0.013)"})
        if cfg.get("charge_limit_manwon", 30) >= 50:
            badges.append({"type": "POLICY", "label": "지역화폐 충전한도 ≥50만", "note": "음식업·결제건수 양(+)의 보조 시너지 (+4~9%p 방향)"})
        if cfg.get("heavy_rain_risk", False):
            badges.append({"type": "RISK", "label": "강수(≥20mm) 리스크", "note": "하남 이성산성·부천 비보이 사례: 큰비 시 15~20%p 하락 가능"})
        if cfg.get("pm10_bad_risk", False):
            badges.append({"type": "CAUTION", "label": "미세먼지(PM10≥81) 주의", "note": "표본 5건 한계 — 야외 체류형은 주의, 봄꽃 축제는 영향 제한적"})

        # 유사 과거 축제 TOP 3
        q_vec = sim_sc.transform(row[sim_cols])
        dists = np.linalg.norm(hist_vec - q_vec, axis=1)
        top3_idx = np.argsort(dists)[:3]
        top3 = []
        for idx in top3_idx:
            r = df.iloc[idx]
            top3.append({
                "event_id": r["event_id"],
                "amt_offline_pct": round(float(r["amt_offline_pct"]), 1),
                "amt_food_pct": round(float(r["amt_food_pct"]), 1),
                "cnt_offline_pct": round(float(r["cnt_offline_pct"]), 1),
            })

        return {
            "scenario": scenario_name,
            "input": cfg,
            "predicted_lift_pct": preds,
            "typical_uncertainty_band_pp": round(float(mean_absolute_error(y, best_preds)), 1),
            "badges": badges,
            "similar_festivals_top3": top3,
        }

    # 시나리오 A vs B 데모
    demo = {
        "best_loocv_model": best_name,
        "best_loocv_r2": round(float(best_r2), 4),
        "scenarios": [
            simulate("시나리오 A (외곽 소규모 동 + 주말 + 지역화폐 50만 + 5억)", {
                "dong_daily_amt": float(df["dong_daily_amt"].quantile(0.20)),
                "food_share": float(df["food_share"].quantile(0.75)),
                "pop_total": float(df["pop_total"].quantile(0.20)),
                "days": 3, "month": 10, "weekend": 1, "holiday_overlap": 0,
                "budget_eok": 5.0, "type": str(df["type"].mode()[0]),
                "charge_limit_manwon": 50, "heavy_rain_risk": False, "pm10_bad_risk": False,
            }),
            simulate("시나리오 B (도심 대규모 동 + 평일 중심 + 큰비 리스크 + 2억)", {
                "dong_daily_amt": float(df["dong_daily_amt"].quantile(0.85)),
                "food_share": float(df["food_share"].quantile(0.25)),
                "pop_total": float(df["pop_total"].quantile(0.85)),
                "days": 3, "month": 10, "weekend": 0, "holiday_overlap": 0,
                "budget_eok": 2.0, "type": str(df["type"].mode()[0]),
                "charge_limit_manwon": 30, "heavy_rain_risk": True, "pm10_bad_risk": False,
            }),
        ],
    }

    out_json = ROOT / "scratch/step4_whatif_demo.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(demo, f, ensure_ascii=False, indent=2)
    print(f"\n저장 완료: {out_json}")
    print("\n=== [Step 4-2] 시나리오 A vs B 요약 ===")
    for sc in demo["scenarios"]:
        print(f"\n▶ {sc['scenario']}")
        print(f"  예측 순증률: 전체 {sc['predicted_lift_pct']['amt_offline_pct']:+.1f}% | 음식업 {sc['predicted_lift_pct']['amt_food_pct']:+.1f}% | 결제건수 {sc['predicted_lift_pct']['cnt_offline_pct']:+.1f}% (±{sc['typical_uncertainty_band_pp']}%p)")
        print(f"  배지: {[b['label'] for b in sc['badges']]}")
        print(f"  유사 축제 TOP 3: {[x['event_id'] for x in sc['similar_festivals_top3']]}")


def main():
    df = build_event_dataset()
    print(f"79회차 통합 데이터셋 로드 완료: {len(df)}건\n")
    run_step1(df)
    run_step4_simulator(df)


if __name__ == "__main__":
    main()
