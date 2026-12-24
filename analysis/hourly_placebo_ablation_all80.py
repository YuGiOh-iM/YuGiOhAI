"""
분석 대상 80회차 전체 시간대(17~23시) 오차 폭 개선 실험 (Ablation)
- 기준선: 하루 전체(00~24시) vs 저녁·야간(17~23시) 기본 모델
- 개선 카드 2종 검증 (가짜 축제 공간·시간 위약만 사용, 실제 축제 효과 미확인):
  - 카드 A: 해당 시간대(17~23시) 패턴이 비슷한 상관 상위 10개 비교 동 평균 추가
  - 카드 B: 같은 날 오전 비축제 시간대(00~11시 = h01+h02+h03) 개최 동 로그 매출 추가 (일내 이중차분, 야간 축제용)
  - 카드 A+B: 둘 다 결합
- 대상: 오프라인 저녁·야간(off_eve_17_23) & 음식업 저녁·야간(food_eve_17_23), 80회차 전체
- 출력: YuGiOhAI/analysis/HOURLY_ABLATION_ALL80_REPORT.md
"""

from __future__ import annotations

import csv
import math
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PANEL = BASE_DIR / "train_panel_data" / "train_panel_10cities_dong_day.csv"
HOURLY_PANEL = BASE_DIR / "hourly_panel_data" / "card_hourly_10cities_dong_day.csv"
FESTIVALS = BASE_DIR / "unified_master_data" / "master_festivals.csv"
OUT_REPORT = Path(__file__).resolve().parent / "HOURLY_ABLATION_ALL80_REPORT.md"


def d_range(d0: date, d1: date) -> list[str]:
    out = []
    cur = d0
    while cur <= d1:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    return out


def fit_predict_ridge(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 50.0) -> np.ndarray:
    mu_x = X_tr.mean(axis=0)
    sd_x = X_tr.std(axis=0)
    sd_x[sd_x < 1e-8] = 1.0
    Xs = (X_tr - mu_x) / sd_x
    Xte_s = (X_te - mu_x) / sd_x
    mu_y = float(y_tr.mean())
    yc = y_tr - mu_y
    p = Xs.shape[1]
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(p), Xs.T @ yc)
    return Xte_s @ w + mu_y


def main():
    t0 = time.time()
    max_data_date = date(2025, 10, 31)
    print("Loading 80 festivals & hourly/train panels...", flush=True)

    fests = []
    with open(FESTIVALS, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] == "분석 대상":
                r["s_d"] = datetime.strptime(r["start"], "%Y-%m-%d").date()
                r["e_d"] = datetime.strptime(r["end"], "%Y-%m-%d").date()
                fests.append(r)

    all_dates_set = set()
    dong_city = {}
    meta = {}
    with open(TRAIN_PANEL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dt, dg = r["date"], r["admi_cty_no"]
            all_dates_set.add(dt)
            dong_city[dg] = r["city_nm"]
            meta[(dt, dg)] = (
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

    has_card = np.zeros((n_d, n_g), dtype=np.int8)
    clean = np.zeros((n_d, n_g), dtype=np.int8)
    dow_arr = np.zeros(n_d, dtype=np.int8)
    feat = np.zeros((n_d, n_g, 13), dtype=np.float32)

    for (dt, dg), m in meta.items():
        i, j = date_to_i[dt], dong_to_j[dg]
        has_card[i, j] = m[0]
        clean[i, j] = m[1]
        dow_arr[i] = m[2]
        if m[2] < 6:
            feat[i, j, m[2]] = 1.0
        feat[i, j, 6] = m[3]
        feat[i, j, 7] = m[4]
        feat[i, j, 8] = m[5]
        feat[i, j, 9] = m[6]
        feat[i, j, 10] = m[7]
        feat[i, j, 11] = math.log1p(max(0.0, m[8]))
        feat[i, j, 12] = m[9]
    del meta

    cols_load = ["off_all_sum", "off_eve_17_23", "food_all_sum", "food_eve_17_23", "off_h01", "off_h02", "off_h03"]
    S_map = {c: np.full((n_d, n_g), np.nan, dtype=np.float64) for c in cols_load}
    with open(HOURLY_PANEL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["has_card_data"] != "1":
                continue
            i = date_to_i[r["date"]]
            j = dong_to_j[r["admi_cty_no"]]
            for c in cols_load:
                S_map[c][i, j] = float(r[c])

    # Morning (00~11h) log offline sales as Within-Day control covariate
    S_morn = S_map["off_h01"] + S_map["off_h02"] + S_map["off_h03"]
    L_morn = np.where(S_morn > 0, np.log(S_morn), np.nan)

    fest_specs = []
    for f in fests:
        s_d, e_d = f["s_d"], f["e_d"]
        fe_is = np.array([date_to_i[d] for d in d_range(s_d, e_d)], dtype=int)
        win_end = min(e_d + timedelta(days=7), max_data_date)
        win_is = np.array([date_to_i[d] for d in d_range(s_d - timedelta(days=7), win_end) if d in date_to_i], dtype=int)
        tr_s = max(date(2022, 1, 1), s_d - timedelta(days=365))
        tr_e = s_d - timedelta(days=8)
        tr_is = np.array([date_to_i[d] for d in d_range(tr_s, tr_e) if d in date_to_i], dtype=int)
        pool_js = np.array(
            [j for j, dg in enumerate(all_dongs) if dong_city[dg] != f["city_nm"] and np.all(has_card[win_is, j] == 1) and np.all(clean[win_is, j] == 1)],
            dtype=int,
        )
        fest_specs.append((f, dong_to_j[f["poly_main_dong"]], tr_is, fe_is, pool_js))

    experiments = [
        ("off_all_sum", False, False, "오프라인 전체 (00~24시 · 기준)"),
        ("off_all_sum", True, False, "오프라인 전체 + 카드A(상관 Top-10 동)"),
        ("off_eve_17_23", False, False, "오프라인 저녁(17~23시) 기본"),
        ("off_eve_17_23", True, False, "오프라인 저녁 + 카드A(상관 Top-10 동)"),
        ("off_eve_17_23", False, True, "오프라인 저녁 + 카드B(오전 00~11시 통제)"),
        ("off_eve_17_23", True, True, "오프라인 저녁 + 카드A+B 결합"),
        ("food_all_sum", False, False, "음식업 전체 (00~24시 · 기준)"),
        ("food_all_sum", True, False, "음식업 전체 + 카드A(상관 Top-10 동)"),
        ("food_eve_17_23", False, False, "음식업 저녁(17~23시) 기본"),
        ("food_eve_17_23", True, False, "음식업 저녁 + 카드A(상관 Top-10 동)"),
        ("food_eve_17_23", False, True, "음식업 저녁 + 카드B(오전 00~11시 통제)"),
        ("food_eve_17_23", True, True, "음식업 저녁 + 카드A+B 결합"),
    ]

    rows_out = []
    for col, use_top10, use_morn, label in experiments:
        tc = time.time()
        S = S_map[col]
        L = np.where(S > 0, np.log(S), np.nan)
        sp_ws, sp_bs, sp_wapes = [], [], []
        tm_all_errs = []

        for f, main_j, tr_is, fe_is, pool_js in fest_specs:
            if len(tr_is) < 60 or len(pool_js) < 30:
                continue
            L_pool_tr = L[np.ix_(tr_is, pool_js)]
            L_pool_fe = L[np.ix_(fe_is, pool_js)]
            cl_pool_tr = clean[np.ix_(tr_is, pool_js)] == 1
            pool_cities = np.array([dong_city[all_dongs[jj]] for jj in pool_js])

            ev_sp_errs = []
            ev_sp_abs = 0.0
            ev_sp_act = 0.0

            step_idx = np.linspace(0, len(pool_js) - 1, min(50, len(pool_js)), dtype=int)
            for p_pos in step_idx:
                j_fake = pool_js[p_pos]
                y_fe_raw = S[fe_is, j_fake]
                if np.any(np.isnan(y_fe_raw)) or np.any(y_fe_raw <= 0):
                    continue
                if use_morn and np.any(np.isnan(L_morn[fe_is, j_fake])):
                    continue

                y_tr_all = L[tr_is, j_fake]
                v_tr = (~np.isnan(y_tr_all)) & (clean[tr_is, j_fake] == 1) & (has_card[tr_is, j_fake] == 1)
                if use_morn:
                    v_tr = v_tr & (~np.isnan(L_morn[tr_is, j_fake]))
                if v_tr.sum() < 50:
                    continue

                ctrl_m = pool_cities != pool_cities[p_pos]
                if ctrl_m.sum() < 20:
                    continue

                C_tr = np.where(cl_pool_tr[v_tr][:, ctrl_m], L_pool_tr[v_tr][:, ctrl_m], np.nan)
                C_fe = L_pool_fe[:, ctrl_m]
                c_med_tr = np.nanmedian(C_tr, axis=1)
                c_mean_tr = np.nanmean(C_tr, axis=1)
                c_med_fe = np.nanmedian(C_fe, axis=1)
                c_mean_fe = np.nanmean(C_fe, axis=1)
                if np.any(np.isnan(c_med_tr)) or np.any(np.isnan(c_med_fe)):
                    continue

                y_tr = y_tr_all[v_tr]
                t_tr = np.arange(len(tr_is), dtype=np.float64)[v_tr] / 365.0
                t_fe = (len(tr_is) + 7 + np.arange(len(fe_is), dtype=np.float64)) / 365.0

                tr_parts = [c_med_tr, c_mean_tr, t_tr, feat[tr_is[v_tr], j_fake, :]]
                fe_parts = [c_med_fe, c_mean_fe, t_fe, feat[fe_is, j_fake, :]]

                if use_top10:
                    yc = y_tr - y_tr.mean()
                    Cc = C_tr - np.nanmean(C_tr, axis=0, keepdims=True)
                    Cc_z = np.where(np.isnan(Cc), 0.0, Cc)
                    denom = np.sqrt((yc * yc).sum() * (Cc_z * Cc_z).sum(axis=0))
                    corrs = np.where(denom > 1e-9, (yc[:, None] * Cc_z).sum(axis=0) / denom, -1.0)
                    top10 = np.argsort(corrs)[-10:]
                    ct_tr = np.nanmean(C_tr[:, top10], axis=1)
                    ct_fe = np.nanmean(C_fe[:, top10], axis=1)
                    if np.any(np.isnan(ct_tr)) or np.any(np.isnan(ct_fe)):
                        ct_tr, ct_fe = c_mean_tr, c_mean_fe
                    tr_parts.append(ct_tr)
                    fe_parts.append(ct_fe)

                if use_morn:
                    tr_parts.append(L_morn[tr_is[v_tr], j_fake])
                    fe_parts.append(L_morn[fe_is, j_fake])

                X_tr = np.column_stack(tr_parts)
                X_fe = np.column_stack(fe_parts)
                pred_amt = np.exp(fit_predict_ridge(X_tr, y_tr, X_fe, alpha=50.0))
                act_sum = float(y_fe_raw.sum())
                pred_sum = float(pred_amt.sum())
                ev_sp_errs.append((act_sum - pred_sum) / pred_sum)
                ev_sp_abs += float(np.abs(y_fe_raw - pred_amt).sum())
                ev_sp_act += act_sum

            # Time placebos (actual host dong)
            L_days = len(fe_is)
            start_dow = dow_arr[fe_is[0]]
            cand_pos = []
            for pos in range(30, len(tr_is) - L_days - 1):
                if dow_arr[tr_is[pos]] != start_dow:
                    continue
                fw = tr_is[pos : pos + L_days]
                if np.all(clean[fw, main_j] == 1) and np.all(has_card[fw, main_j] == 1) and np.all(S[fw, main_j] > 0):
                    if (not use_morn) or np.all(~np.isnan(L_morn[fw, main_j])):
                        cand_pos.append(pos)

            if cand_pos:
                pick_pos = [cand_pos[k] for k in np.linspace(0, len(cand_pos) - 1, min(10, len(cand_pos)), dtype=int)]
                C_tr_full = np.where(cl_pool_tr, L_pool_tr, np.nan)
                c_med_full = np.nanmedian(C_tr_full, axis=1)
                c_mean_full = np.nanmean(C_tr_full, axis=1)
                y_main_full = L[tr_is, main_j]
                v_base = (~np.isnan(y_main_full)) & (clean[tr_is, main_j] == 1) & (has_card[tr_is, main_j] == 1) & (~np.isnan(c_med_full))
                if use_morn:
                    v_base = v_base & (~np.isnan(L_morn[tr_is, main_j]))
                t_full = np.arange(len(tr_is), dtype=np.float64) / 365.0

                for pos in pick_pos:
                    te_m = np.zeros(len(tr_is), dtype=bool)
                    te_m[pos : pos + L_days] = True
                    ex_m = np.zeros(len(tr_is), dtype=bool)
                    ex_m[max(0, pos - 7) : min(len(tr_is), pos + L_days + 7)] = True
                    tr_m = v_base & (~ex_m)
                    if tr_m.sum() < 50:
                        continue
                    tr_p = [c_med_full[tr_m], c_mean_full[tr_m], t_full[tr_m], feat[tr_is[tr_m], main_j, :]]
                    te_p = [c_med_full[te_m], c_mean_full[te_m], t_full[te_m], feat[tr_is[te_m], main_j, :]]
                    if use_top10:
                        yc = y_main_full[tr_m] - y_main_full[tr_m].mean()
                        Cc = C_tr_full[tr_m] - np.nanmean(C_tr_full[tr_m], axis=0, keepdims=True)
                        Cc_z = np.where(np.isnan(Cc), 0.0, Cc)
                        denom = np.sqrt((yc * yc).sum() * (Cc_z * Cc_z).sum(axis=0))
                        corrs = np.where(denom > 1e-9, (yc[:, None] * Cc_z).sum(axis=0) / denom, -1.0)
                        top10 = np.argsort(corrs)[-10:]
                        ct_tr = np.nanmean(C_tr_full[tr_m][:, top10], axis=1)
                        ct_te = np.nanmean(C_tr_full[te_m][:, top10], axis=1)
                        if np.any(np.isnan(ct_tr)) or np.any(np.isnan(ct_te)):
                            ct_tr, ct_te = c_mean_full[tr_m], c_mean_full[te_m]
                        tr_p.append(ct_tr)
                        te_p.append(ct_te)
                    if use_morn:
                        tr_p.append(L_morn[tr_is[tr_m], main_j])
                        te_p.append(L_morn[tr_is[te_m], main_j])
                    pred_amt = np.exp(fit_predict_ridge(np.column_stack(tr_p), y_main_full[tr_m], np.column_stack(te_p), alpha=50.0))
                    act_raw = S[tr_is[te_m], main_j]
                    tm_all_errs.append((float(act_raw.sum()) - float(pred_amt.sum())) / float(pred_amt.sum()))

            if len(ev_sp_errs) >= 20:
                a_sp = np.array(ev_sp_errs)
                sp_ws.append(float(np.percentile(a_sp, 95) - np.percentile(a_sp, 5)))
                sp_bs.append(abs(float(np.median(a_sp))))
                sp_wapes.append(ev_sp_abs / ev_sp_act * 100.0)

        tm_arr = np.array(tm_all_errs)
        tm_w = float(np.percentile(tm_arr, 95) - np.percentile(tm_arr, 5))
        r_obj = {
            "col": col, "label": label,
            "sp_w": float(np.mean(sp_ws)), "sp_b": float(np.mean(sp_bs)),
            "sp_wape": float(np.mean(sp_wapes)), "tm_w": tm_w,
        }
        rows_out.append(r_obj)
        print(f"  {label:38s} | 공간90%폭={r_obj['sp_w']:.3f} | 시간90%폭={r_obj['tm_w']:.3f} | WAPE={r_obj['sp_wape']:.1f}% ({time.time()-tc:.1f}s)", flush=True)

    md = [
        "# 80회차 전체 시간대(17~23시) 오차 폭 개선 실험 (Ablation, 2026-12-24)",
        "",
        "- **목적**: 저녁·야간(`17~23시`) 예측 시 오차 폭이 넓어지는 현상을 **카드 A(시간대 상관 Top-10 동)**와 **카드 B(같은 날 오전 00~11시 매출 통제 · 일내 이중차분)**로 개선할 수 있는지 80회차 전체 가짜 축제(공간 · 시간 위약)로 검증",
        "- **주의**: 카드 B(오전 00~11시 통제)는 **오전에 행사가 없는 야간 축제 한정**으로만 누수 없이 적용 가능",
        "",
        "| 실험 조건 | 공간 위약 90% 폭 | 공간 편향 | 공간 WAPE | 시간 위약 90% 폭 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows_out:
        md.append(f"| {r['label']} | **{r['sp_w']:.3f}** | {r['sp_b']:.3f} | {r['sp_wape']:.1f}% | **{r['tm_w']:.3f}** |")

    text = "\n".join(md) + "\n"
    OUT_REPORT.write_text(text, encoding="utf-8")
    print(f"\nSaved -> {OUT_REPORT} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
