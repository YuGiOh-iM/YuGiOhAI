"""
축제 시간대별 가짜 축제(공간 위약) 오차 폭 예비 비교 스크립트
- 목적: 하루 전체(00~24시) 대비 특정 축제 시간대(11~23시, 주간 11~17시, 저녁·야간 17~23시, 야간 19~24시)로
        제한했을 때 가짜 축제 90% 오차 폭 · 편향 · WAPE가 줄어드는지 사전 검증
- 원칙:
  - 실제 축제 효과는 계산하지 않고, 오직 가짜 축제(공간 위약)로만 오차 지표를 비교함
  - 학습 기간: 시작 365일 전 ~ 8일 전 (is_clean_control_fest_only == 1)
  - 비교 모델: 기준선(비교 동 중앙값 + 최근 56일 차이) 및 Ridge (numpy closed-form, 표준화 + L2)
  - 동재 님 공식 모델 코드 PR 병합 후 동일 기준으로 최종 재검증 예정
"""

from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PANEL = BASE_DIR / "train_panel_data" / "train_panel_10cities_dong_day.csv"
HOURLY_PANEL = BASE_DIR / "hourly_panel_data" / "card_hourly_10cities_dong_day.csv"
FESTIVALS = BASE_DIR / "unified_master_data" / "master_festivals.csv"
OUT_REPORT = Path(__file__).resolve().parent / "HOURLY_PLACEBO_PRELIM_REPORT.md"

TOP5_EVENTS = [
    "화성-화성뱃놀이축제-2023",
    "안양-안양충훈벚꽃축제-2024",
    "부천-부천국제애니메이션페스티벌-2023",
    "하남-이성산성문화제-2023",
    "수원-수원화성문화제-2024",
]

TARGETS = [
    ("off_all_sum", "오프라인 전체 (00~24시 · 기준)"),
    ("off_active_11_23", "오프라인 활동시간 (11~23시)"),
    ("off_day_11_17", "오프라인 주간 (11~17시)"),
    ("off_eve_17_23", "오프라인 저녁·야간 (17~23시)"),
    ("off_night_19_24", "오프라인 야간 (19~24시)"),
    ("food_all_sum", "음식업 전체 (00~24시 · 기준)"),
    ("food_active_11_23", "음식업 활동시간 (11~23시)"),
    ("food_day_11_17", "음식업 주간 (11~17시)"),
    ("food_eve_17_23", "음식업 저녁·야간 (17~23시)"),
]


def d_range(s: str, e: str) -> list[str]:
    d0 = datetime.strptime(s, "%Y-%m-%d").date()
    d1 = datetime.strptime(e, "%Y-%m-%d").date()
    out = []
    cur = d0
    while cur <= d1:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alphas=(1.0, 10.0, 50.0, 200.0)) -> np.ndarray:
    """Standardized Ridge with simple 4-fold time-blocked CV for alpha selection."""
    n, p = X_tr.shape
    mu_x = X_tr.mean(axis=0)
    sd_x = X_tr.std(axis=0)
    sd_x[sd_x < 1e-8] = 1.0
    Xs = (X_tr - mu_x) / sd_x
    Xte_s = (X_te - mu_x) / sd_x
    mu_y = float(y_tr.mean())
    yc = y_tr - mu_y

    # 4-block CV on training set
    best_a = alphas[1]
    best_mse = float("inf")
    fold_sz = max(1, n // 4)
    I = np.eye(p)
    for a in alphas:
        errs = []
        for k in range(4):
            va_s = k * fold_sz
            va_e = n if k == 3 else (k + 1) * fold_sz
            mask = np.ones(n, dtype=bool)
            mask[va_s:va_e] = False
            if mask.sum() < p + 2 or (~mask).sum() < 2:
                continue
            Xt = Xs[mask]
            yt = yc[mask]
            w = np.linalg.solve(Xt.T @ Xt + a * I, Xt.T @ yt)
            pred_v = Xs[~mask] @ w
            errs.append(float(np.mean((yc[~mask] - pred_v) ** 2)))
        if errs:
            m = float(np.mean(errs))
            if m < best_mse:
                best_mse = m
                best_a = a

    w_final = np.linalg.solve(Xs.T @ Xs + best_a * I, Xs.T @ yc)
    return Xte_s @ w_final + mu_y


def main():
    t0 = time.time()
    print("Loading festivals, train_panel, and hourly_panel...", flush=True)

    # 1. Load Top 5 festivals
    fests = []
    with open(FESTIVALS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["event_id"] in TOP5_EVENTS:
                fests.append(r)
    fests.sort(key=lambda x: TOP5_EVENTS.index(x["event_id"]))

    # 2. Load date/dong metadata from train_panel & hourly sales from hourly_panel
    all_dates_set = set()
    dong_city = {}
    meta_by_date_dong = {}  # (date, dong) -> (has_card, clean_fest, dow, is_hol, is_eve, is_maj, is_cpn, ta, rn, hrain)

    with open(TRAIN_PANEL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dt = r["date"]
            dg = r["admi_cty_no"]
            all_dates_set.add(dt)
            dong_city[dg] = r["city_nm"]
            meta_by_date_dong[(dt, dg)] = (
                int(r["has_card_data"]),
                int(r["is_clean_control_fest_only"]),
                int(r["dow"]),
                int(r["is_holiday"]),
                int(r["is_holiday_eve"]),
                int(r["is_seollal_chuseok"]),
                int(r["is_coupon_2025"]),
                float(r["ta_avg_f"] or 0.0),
                float(r["rn_day_f"] or 0.0),
                int(r["is_heavy_rain"] or 0),
            )

    all_dates = sorted(all_dates_set)
    date_to_i = {d: i for i, d in enumerate(all_dates)}
    all_dongs = sorted(dong_city.keys())
    dong_to_j = {dg: j for j, dg in enumerate(all_dongs)}
    n_d, n_g = len(all_dates), len(all_dongs)

    # Dense arrays for fast vectorized placebo evaluation
    has_card_arr = np.zeros((n_d, n_g), dtype=np.int8)
    clean_arr = np.zeros((n_d, n_g), dtype=np.int8)
    # Per-date-dong calendar/weather features: shape (n_d, n_g, 13)
    # [dow0..dow5 (6), is_hol, is_eve, is_maj, is_cpn, ta, log1p(rn), hrain]
    feat_arr = np.zeros((n_d, n_g, 13), dtype=np.float32)

    for (dt, dg), m in meta_by_date_dong.items():
        i, j = date_to_i[dt], dong_to_j[dg]
        has_card_arr[i, j] = m[0]
        clean_arr[i, j] = m[1]
        if m[2] < 6:
            feat_arr[i, j, m[2]] = 1.0
        feat_arr[i, j, 6] = m[3]
        feat_arr[i, j, 7] = m[4]
        feat_arr[i, j, 8] = m[5]
        feat_arr[i, j, 9] = m[6]
        feat_arr[i, j, 10] = m[7]
        feat_arr[i, j, 11] = math.log1p(max(0.0, m[8]))
        feat_arr[i, j, 12] = m[9]
    del meta_by_date_dong

    target_cols = [c for c, _ in TARGETS]
    sales_arr = {c: np.full((n_d, n_g), np.nan, dtype=np.float64) for c in target_cols}
    with open(HOURLY_PANEL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["has_card_data"] != "1":
                continue
            i = date_to_i[r["date"]]
            j = dong_to_j[r["admi_cty_no"]]
            for c in target_cols:
                v = float(r[c])
                sales_arr[c][i, j] = v

    print(f"Loaded arrays ({n_d}d x {n_g} dongs) in {time.time() - t0:.1f}s. Running spatial placebos...", flush=True)

    # Precompute control pools per representative festival (clean & has_card throughout [start-7d, end+7d], other city)
    fest_pools = []
    for f in fests:
        s_d = datetime.strptime(f["start"], "%Y-%m-%d").date()
        e_d = datetime.strptime(f["end"], "%Y-%m-%d").date()
        fest_is = [date_to_i[d] for d in d_range(f["start"], f["end"])]
        win_is = [date_to_i[d] for d in d_range((s_d - timedelta(days=7)).strftime("%Y-%m-%d"), (e_d + timedelta(days=7)).strftime("%Y-%m-%d")) if d in date_to_i]
        tr_s = max(datetime(2022, 1, 1).date(), s_d - timedelta(days=365)).strftime("%Y-%m-%d")
        tr_e = (s_d - timedelta(days=8)).strftime("%Y-%m-%d")
        tr_is = [date_to_i[d] for d in d_range(tr_s, tr_e) if d in date_to_i]

        pool_js = []
        for j, dg in enumerate(all_dongs):
            if dong_city[dg] == f["city_nm"]:
                continue
            if np.all(has_card_arr[win_is, j] == 1) and np.all(clean_arr[win_is, j] == 1):
                pool_js.append(j)
        fest_pools.append((f, tr_is, fest_is, np.array(pool_js, dtype=int)))
        print(f"  {f['event_id']}: train_window={len(tr_is)}d, fest_days={len(fest_is)}d, placebo_pool={len(pool_js)} dongs", flush=True)

    # Evaluate each target column across all spatial placebos (5 festivals averaged equally)
    results = []
    for col, label in TARGETS:
        S = sales_arr[col]
        L = np.where(S > 0, np.log(S), np.nan)

        ridge_widths, ridge_biases, ridge_wapes = [], [], []
        did_widths, did_biases, did_wapes = [], [], []
        zero_skipped = 0
        total_placebos = 0

        for f, tr_is, fest_is, pool_js in fest_pools:
            ev_r_errs, ev_d_errs = [], []
            ev_r_abs, ev_d_abs, ev_act_sum = 0.0, 0.0, 0.0

            tr_idx = np.array(tr_is, dtype=int)
            fe_idx = np.array(fest_is, dtype=int)

            # Pre-extract pool log matrix on train & fest days
            # Shape: (len(tr_idx), len(pool_js))
            L_pool_tr = L[np.ix_(tr_idx, pool_js)]
            L_pool_fe = L[np.ix_(fe_idx, pool_js)]
            clean_pool_tr = clean_arr[np.ix_(tr_idx, pool_js)] == 1

            for p_pos, j_fake in enumerate(pool_js):
                # Fake treated dong j_fake; controls = pool_js excluding same city as j_fake
                fake_city = dong_city[all_dongs[j_fake]]
                ctrl_mask = np.array([dong_city[all_dongs[jj]] != fake_city for jj in pool_js], dtype=bool)
                if ctrl_mask.sum() < 20:
                    continue

                y_fe_raw = S[fe_idx, j_fake]
                if np.any(np.isnan(y_fe_raw)) or np.any(y_fe_raw <= 0):
                    zero_skipped += 1
                    continue

                y_tr_all = L[tr_idx, j_fake]
                valid_tr = (~np.isnan(y_tr_all)) & (clean_arr[tr_idx, j_fake] == 1) & (has_card_arr[tr_idx, j_fake] == 1)
                if valid_tr.sum() < 60:
                    zero_skipped += 1
                    continue

                # Control matrix on valid train days (mask out non-clean control days)
                C_tr = np.where(clean_pool_tr[valid_tr][:, ctrl_mask], L_pool_tr[valid_tr][:, ctrl_mask], np.nan)
                C_fe = L_pool_fe[:, ctrl_mask]

                c_med_tr = np.nanmedian(C_tr, axis=1)
                c_mean_tr = np.nanmean(C_tr, axis=1)
                c_med_fe = np.nanmedian(C_fe, axis=1)
                c_mean_fe = np.nanmean(C_fe, axis=1)
                if np.any(np.isnan(c_med_tr)) or np.any(np.isnan(c_med_fe)):
                    continue

                y_tr = y_tr_all[valid_tr]

                # Top-10 correlated controls
                yc = y_tr - y_tr.mean()
                Cc = C_tr - np.nanmean(C_tr, axis=0, keepdims=True)
                Cc_z = np.where(np.isnan(Cc), 0.0, Cc)
                denom = np.sqrt((yc * yc).sum() * (Cc_z * Cc_z).sum(axis=0))
                corrs = np.where(denom > 1e-9, (yc[:, None] * Cc_z).sum(axis=0) / denom, -1.0)
                top10 = np.argsort(corrs)[-10:]
                c_top_tr = np.nanmean(C_tr[:, top10], axis=1)
                c_top_fe = np.nanmean(C_fe[:, top10], axis=1)
                if np.any(np.isnan(c_top_tr)) or np.any(np.isnan(c_top_fe)):
                    c_top_tr = c_mean_tr
                    c_top_fe = c_mean_fe

                # Baseline (DiD): control median + recent 56 clean days mean diff
                diff_recent = (y_tr[-56:] - c_med_tr[-56:]).mean()
                pred_did_log = c_med_fe + diff_recent
                pred_did_amt = np.exp(pred_did_log)

                # Ridge features
                t_tr = np.arange(len(tr_idx), dtype=np.float64)[valid_tr] / 365.0
                t_fe = (len(tr_idx) + 7 + np.arange(len(fe_idx), dtype=np.float64)) / 365.0
                X_tr = np.column_stack([c_med_tr, c_mean_tr, c_top_tr, t_tr, feat_arr[tr_idx[valid_tr], j_fake, :]])
                X_fe = np.column_stack([c_med_fe, c_mean_fe, c_top_fe, t_fe, feat_arr[fe_idx, j_fake, :]])

                pred_r_log = fit_predict_ridge(X_tr, y_tr, X_fe)
                pred_r_amt = np.exp(pred_r_log)

                act_sum = float(y_fe_raw.sum())
                r_err = (act_sum - float(pred_r_amt.sum())) / float(pred_r_amt.sum())
                d_err = (act_sum - float(pred_did_amt.sum())) / float(pred_did_amt.sum())

                ev_r_errs.append(r_err)
                ev_d_errs.append(d_err)
                ev_r_abs += float(np.abs(y_fe_raw - pred_r_amt).sum())
                ev_d_abs += float(np.abs(y_fe_raw - pred_did_amt).sum())
                ev_act_sum += act_sum
                total_placebos += 1

            arr_r = np.array(ev_r_errs)
            arr_d = np.array(ev_d_errs)
            ridge_widths.append(float(np.percentile(arr_r, 95) - np.percentile(arr_r, 5)))
            ridge_biases.append(abs(float(np.median(arr_r))))
            ridge_wapes.append(ev_r_abs / ev_act_sum * 100.0)

            did_widths.append(float(np.percentile(arr_d, 95) - np.percentile(arr_d, 5)))
            did_biases.append(abs(float(np.median(arr_d))))
            did_wapes.append(ev_d_abs / ev_act_sum * 100.0)

        results.append(
            {
                "col": col,
                "label": label,
                "n_placebos": total_placebos,
                "skipped": zero_skipped,
                "r_width": float(np.mean(ridge_widths)),
                "r_bias": float(np.mean(ridge_biases)),
                "r_wape": float(np.mean(ridge_wapes)),
                "d_width": float(np.mean(did_widths)),
                "d_bias": float(np.mean(did_biases)),
                "d_wape": float(np.mean(did_wapes)),
            }
        )
        print(f"  [{col:18s}] Ridge 90%폭={results[-1]['r_width']:.3f} | 편향={results[-1]['r_bias']:.3f} | WAPE={results[-1]['r_wape']:.1f}%  (DiD 폭={results[-1]['d_width']:.3f})", flush=True)

    # Write Markdown report
    base_off = next(r for r in results if r["col"] == "off_all_sum")
    base_food = next(r for r in results if r["col"] == "food_all_sum")

    md = [
        "# 축제 시간대별 가짜 축제(공간 위약) 오차 폭 예비 비교 리포트 (2026-12-24)",
        "",
        "- **목적**: 하루 전체(00~24시) 대신 축제 핵심 시간대만 잘라서 예측할 때 가짜 축제 90% 오차 폭이 줄어드는지 사전 검증",
        "- **대상**: 대표 축제 5건 공간 위약 (동일 비중 평균, 실제 축제 효과 미확인)",
        "- **학습 기준**: 축제 시작 365일 전 ~ 8일 전 (`is_clean_control_fest_only == 1`), Ridge(L2) vs 기준선(이중차분)",
        "- **주의**: 동재 님 공식 모델 코드 PR 전 예비 검증 결과이며, 공식 코드 병합 후 동일 기준으로 최종 재검증 예정",
        "",
        "## 시간대별 가짜 축제 오차 비교 (낮을수록 우수)",
        "| 대상 매출 · 시간대 | 위약 수 | Ridge ① 90% 폭 | 기준 대비 변화 | Ridge ② 편향 | Ridge ③ WAPE | 기준선(DiD) 90% 폭 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        ref = base_off if r["col"].startswith("off_") else base_food
        diff_pct = (r["r_width"] / ref["r_width"] - 1.0) * 100.0
        diff_str = "기준" if r["col"] in ("off_all_sum", "food_all_sum") else f"{diff_pct:+.1f}%"
        md.append(
            f"| {r['label']} | {r['n_placebos']:,} | **{r['r_width']:.3f}** | {diff_str} | {r['r_bias']:.3f} | {r['r_wape']:.1f}% | {r['d_width']:.3f} |"
        )

    OUT_REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved report -> {OUT_REPORT} (elapsed {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
