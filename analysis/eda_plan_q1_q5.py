"""
분석계획서 EDA (Q1, Q2, Q4, Q5) 일괄 분석 스크립트
- 입력:
  1) train_panel_data/train_panel_10cities_dong_day.csv (78열, 379,400행)
  2) unified_master_data/master_festivals.csv (10개 시 96회차, 분석 대상 80회차)
  3) train_panel_data/festival_detail_demo_hour.csv (축제 ±7일 시간대·성별·연령 집계)
  4) extra_data_pop_air/air_quality_10cities_daily.csv (10개 시 일별 미세먼지)
- 출력:
  - YuGiOhAI/analysis/EDA_Q1_Q5_REPORT.md (요약 리포트, 원시 데이터 미포함)
  - 콘솔 요약 출력
"""

from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_PANEL_PATH = BASE_DIR / "train_panel_data" / "train_panel_10cities_dong_day.csv"
FESTIVALS_PATH = BASE_DIR / "unified_master_data" / "master_festivals.csv"
DETAIL_PATH = BASE_DIR / "train_panel_data" / "festival_detail_demo_hour.csv"
AIR_PATH = BASE_DIR / "extra_data_pop_air" / "air_quality_10cities_daily.csv"
REPORT_PATH = Path(__file__).resolve().parent / "EDA_Q1_Q5_REPORT.md"

NON_OFFLINE_CATS = {"미디어/통신", "공공/기업/단체"}

HOUR_LABELS = {
    "01": "00~07시",
    "02": "07~09시",
    "03": "09~11시",
    "04": "11~13시",
    "05": "13~15시",
    "06": "15~17시",
    "07": "17~19시",
    "08": "19~21시",
    "09": "21~23시",
    "10": "23~24시",
}

AGE_LABELS = {
    "01": "10대 이하",
    "02": "20대 초반",
    "03": "20대 후반",
    "04": "30대 초반",
    "05": "30대 후반",
    "06": "40대 초반",
    "07": "40대 후반",
    "08": "50대 초반",
    "09": "50대 후반",
    "10": "60대 초반",
    "11": "65세 이상",
}


def parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def date_range(d1: date, d2: date) -> List[date]:
    out = []
    cur = d1
    while cur <= d2:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
    if denom == 0.0:
        return float("nan")
    return float((xm * ym).sum() / denom)


def load_festivals() -> List[dict]:
    fests = []
    with open(FESTIVALS_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] == "분석 대상":
                r["start_d"] = parse_date(r["start"])
                r["end_d"] = parse_date(r["end"])
                r["dongs_500m_list"] = [
                    x.strip() for x in r["poly_dongs_500m"].split("|") if x.strip()
                ]
                fests.append(r)
    return fests


def load_air() -> Dict[Tuple[str, str], int]:
    air = {}
    with open(AIR_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            air[(r["date"], r["city_nm"])] = int(r["air_bad_any"])
    return air


def load_panel():
    """Load train_panel into compact structures indexed by (date_str, dong)."""
    dates_set = set()
    dongs_city: Dict[str, str] = {}
    dongs_name: Dict[str, str] = {}
    panel = {}
    # For fast date->dong lookup
    by_date_valid: Dict[str, List[Tuple[str, str, float, int]]] = defaultdict(list)

    with open(TRAIN_PANEL_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dt = r["date"]
            dong = r["admi_cty_no"]
            city_nm = r["city_nm"]
            has_card = int(r["has_card_data"])
            amt_off = float(r["amt_offline"]) if r["amt_offline"] else 0.0
            clean_fest = int(r["is_clean_control_fest_only"])
            dow = int(r["dow"])

            dates_set.add(dt)
            dongs_city[dong] = city_nm
            dongs_name[dong] = r["dong_nm"]

            rec = {
                "city_nm": city_nm,
                "has_card": has_card,
                "dow": dow,
                "is_weekend": int(r["is_weekend"]),
                "amt_offline": amt_off,
                "log_amt": math.log(amt_off) if (has_card == 1 and amt_off > 0) else float("nan"),
                "clean_fest": clean_fest,
                "fest_same": int(r["fest_same"]),
                "fest_nb_all": int(r["fest_nb_all"]),
                "long_fest_main": int(r["long_fest_main"]),
                "long_fest_same": int(r["long_fest_same"]),
                "long_fest_nb": int(r["long_fest_nb"]),
                "same_baseball": int(r["same_baseball"]),
                "same_soccer": int(r["same_soccer"]),
                "same_concert": int(r["same_concert"]),
                "nb_baseball": int(r["nb_baseball"]),
                "nb_soccer": int(r["nb_soccer"]),
                "nb_concert": int(r["nb_concert"]),
                "is_holiday": int(r["is_holiday"]),
                "is_seollal_chuseok": int(r["is_seollal_chuseok"]),
                "is_rainy": int(r["is_rainy"]),
                "is_heavy_rain": int(r["is_heavy_rain"]),
                "weather_warn": int(r["특보_아무거나"]),
                "is_coupon_2025": int(r["is_coupon_2025"]),
                "incentive_pct": r["incentive_pct"].strip(),
                "localpay_grade": r["localpay_grade"].strip(),
                "mourning": int(r["mourning"]) if r["mourning"].strip() else 0,
                "cats": {
                    "food": float(r["amt_food"] or 0.0),
                    "retail": float(r["amt_retail"] or 0.0),
                    "life_svc": float(r["amt_life_svc"] or 0.0),
                    "medical": float(r["amt_medical"] or 0.0),
                    "education": float(r["amt_education"] or 0.0),
                    "leisure": float(r["amt_leisure"] or 0.0),
                    "culture": float(r["amt_culture"] or 0.0),
                },
            }
            panel[(dt, dong)] = rec
            if has_card == 1 and amt_off > 0:
                by_date_valid[dt].append((dong, city_nm, rec["log_amt"], clean_fest))

    return panel, dongs_city, dongs_name, sorted(dates_set), by_date_valid


def run_q1_q2(fests, panel, dongs_city, dongs_name, all_dates):
    max_data_date = date(2025, 10, 31)
    all_dongs = sorted(dongs_city.keys())

    # Pre-index valid dates per dong for fast lookup
    q1_rows = []
    q2_fest_dong_stats = []

    # Build city-excluded control pool for each festival (same rule as Q3 / model_compare.py)
    for f in fests:
        ev_id = f["event_id"]
        main_dong = f["poly_main_dong"]
        fest_city = f["city_nm"]
        s_d = f["start_d"]
        e_d = f["end_d"]
        win_start = s_d - timedelta(days=7)
        win_end = min(e_d + timedelta(days=7), max_data_date)
        win_dates = [d.strftime("%Y-%m-%d") for d in date_range(win_start, win_end)]

        # Control pool: other city dongs clean & having card data throughout [start-7, min(end+7, 2025-10-31)]
        ctrl_dongs = []
        for dg in all_dongs:
            if dongs_city[dg] == fest_city:
                continue
            ok = True
            for dt in win_dates:
                rec = panel.get((dt, dg))
                if not rec or rec["has_card"] != 1 or rec["clean_fest"] != 1 or math.isnan(rec["log_amt"]):
                    ok = False
                    break
            if ok:
                ctrl_dongs.append(dg)

        # Pre-period: [start - 365d, start - 1d]
        pre_start = max(date(2022, 1, 1), s_d - timedelta(days=365))
        pre_end = s_d - timedelta(days=1)
        pre_dates = [d.strftime("%Y-%m-%d") for d in date_range(pre_start, pre_end)]

        x_main = []
        x_ctrl = []
        dows = []
        day_idx = []
        ym_main = defaultdict(list)
        ym_ctrl = defaultdict(list)

        for idx, dt in enumerate(pre_dates):
            m_rec = panel.get((dt, main_dong))
            if not m_rec or m_rec["has_card"] != 1 or m_rec["clean_fest"] != 1 or math.isnan(m_rec["log_amt"]):
                continue
            c_vals = []
            for dg in ctrl_dongs:
                crec = panel.get((dt, dg))
                if crec and crec["has_card"] == 1 and crec["clean_fest"] == 1 and not math.isnan(crec["log_amt"]):
                    c_vals.append(crec["log_amt"])
            if len(c_vals) < 10:
                continue
            m_val = m_rec["log_amt"]
            c_mean = float(np.mean(c_vals))
            x_main.append(m_val)
            x_ctrl.append(c_mean)
            dows.append(m_rec["dow"])
            day_idx.append(idx)
            ym_main[dt[:7]].append(m_val)
            ym_ctrl[dt[:7]].append(c_mean)

        arr_m = np.array(x_main, dtype=float)
        arr_c = np.array(x_ctrl, dtype=float)
        arr_dow = np.array(dows, dtype=int)
        arr_t = np.array(day_idx, dtype=float)

        r_daily = pearson_r(arr_m, arr_c)

        # DOW-adjusted residuals
        m_resid = np.zeros_like(arr_m)
        c_resid = np.zeros_like(arr_c)
        diff = arr_m - arr_c
        diff_dow_resid = np.zeros_like(diff)
        for d_i in range(7):
            mask = arr_dow == d_i
            if mask.sum() > 0:
                m_resid[mask] = arr_m[mask] - arr_m[mask].mean()
                c_resid[mask] = arr_c[mask] - arr_c[mask].mean()
                diff_dow_resid[mask] = diff[mask] - diff[mask].mean()

        r_dow_adj = pearson_r(m_resid, c_resid)

        # Monthly correlation
        common_yms = sorted(ym_main.keys())
        if len(common_yms) >= 6:
            r_monthly = pearson_r(
                np.array([np.mean(ym_main[k]) for k in common_yms]),
                np.array([np.mean(ym_ctrl[k]) for k in common_yms]),
            )
        else:
            r_monthly = float("nan")

        # Annualized trend difference of (log_main - log_ctrl)
        if len(arr_t) >= 30:
            t_c = arr_t - arr_t.mean()
            slope_per_day = float((t_c * (diff - diff.mean())).sum() / (t_c * t_c).sum())
            trend_diff_yr_pct = (math.exp(slope_per_day * 365.0) - 1.0) * 100.0
        else:
            trend_diff_yr_pct = float("nan")

        q1_rows.append(
            {
                "event_id": ev_id,
                "name": f["name"],
                "year": f["year"],
                "city_nm": fest_city,
                "main_dong": main_dong,
                "main_dong_nm": dongs_name[main_dong],
                "n_pre_days": len(arr_m),
                "n_ctrl": len(ctrl_dongs),
                "r_daily": r_daily,
                "r_dow_adj": r_dow_adj,
                "r_monthly": r_monthly,
                "trend_diff_yr_pct": trend_diff_yr_pct,
                "sd_raw": float(np.std(arr_m, ddof=1)) if len(arr_m) > 1 else float("nan"),
                "sd_dow": float(np.std(m_resid, ddof=1)) if len(arr_m) > 1 else float("nan"),
                "sd_did": float(np.std(diff_dow_resid, ddof=1)) if len(arr_m) > 1 else float("nan"),
            }
        )

        # Q2 empirical multi-day window noise (2d, 3d, 5d consecutive clean days)
        if len(diff_dow_resid) >= 30:
            w_stats = {}
            for L in (2, 3, 5):
                # Rolling mean over consecutive pre_dates (check actual day gap <= 1)
                win_means = []
                for i in range(len(arr_t) - L + 1):
                    if arr_t[i + L - 1] - arr_t[i] == L - 1:
                        win_means.append(float(np.mean(diff_dow_resid[i : i + L])))
                if len(win_means) >= 15:
                    wm = np.array(win_means)
                    p05, p95 = np.percentile(wm, [5, 95])
                    w_stats[L] = (p95 - p05) / 2.0
                else:
                    w_stats[L] = float("nan")
            q2_fest_dong_stats.append(
                {
                    "event_id": ev_id,
                    "sd_raw": q1_rows[-1]["sd_raw"],
                    "sd_dow": q1_rows[-1]["sd_dow"],
                    "sd_did": q1_rows[-1]["sd_did"],
                    "half90_2d": w_stats[2],
                    "half90_3d": w_stats[3],
                    "half90_5d": w_stats[5],
                }
            )

    # Also compute Q2 across all 271 dongs (clean days)
    all_dong_sd_raw = []
    all_dong_sd_dow = []
    for dg in all_dongs:
        vals = []
        dws = []
        for dt in all_dates:
            rec = panel.get((dt, dg))
            if rec and rec["has_card"] == 1 and rec["clean_fest"] == 1 and not math.isnan(rec["log_amt"]):
                vals.append(rec["log_amt"])
                dws.append(rec["dow"])
        if len(vals) >= 60:
            v = np.array(vals)
            dw = np.array(dws)
            res = np.zeros_like(v)
            for d_i in range(7):
                m = dw == d_i
                if m.sum() > 0:
                    res[m] = v[m] - v[m].mean()
            all_dong_sd_raw.append(float(np.std(v, ddof=1)))
            all_dong_sd_dow.append(float(np.std(res, ddof=1)))

    return q1_rows, q2_fest_dong_stats, all_dong_sd_raw, all_dong_sd_dow


def run_q4(fests, panel, air):
    q4_rows = []
    for f in fests:
        ev_id = f["event_id"]
        main_dong = f["poly_main_dong"]
        city_nm = f["city_nm"]
        ds = [d.strftime("%Y-%m-%d") for d in date_range(f["start_d"], f["end_d"])]

        flags = {
            "holiday": 0,
            "seollal_chuseok": 0,
            "long_main": 0,
            "long_same": 0,
            "long_nb": 0,
            "same_sports": 0,
            "nb_sports": 0,
            "same_concert": 0,
            "nb_concert": 0,
            "rainy": 0,
            "heavy_rain": 0,
            "weather_warn": 0,
            "coupon_2025": 0,
            "mourning": 0,
            "air_bad": 0,
        }
        lp_rates = set()
        lp_grades = set()
        lp_missing_days = 0

        for dt in ds:
            rec = panel.get((dt, main_dong))
            if not rec:
                continue
            if rec["is_holiday"]:
                flags["holiday"] = 1
            if rec["is_seollal_chuseok"]:
                flags["seollal_chuseok"] = 1
            if rec["long_fest_main"]:
                flags["long_main"] = 1
            if rec["long_fest_same"]:
                flags["long_same"] = 1
            if rec["long_fest_nb"]:
                flags["long_nb"] = 1
            if rec["same_baseball"] or rec["same_soccer"]:
                flags["same_sports"] = 1
            if rec["nb_baseball"] or rec["nb_soccer"]:
                flags["nb_sports"] = 1
            if rec["same_concert"]:
                flags["same_concert"] = 1
            if rec["nb_concert"]:
                flags["nb_concert"] = 1
            if rec["is_rainy"]:
                flags["rainy"] = 1
            if rec["is_heavy_rain"]:
                flags["heavy_rain"] = 1
            if rec["weather_warn"]:
                flags["weather_warn"] = 1
            if rec["is_coupon_2025"]:
                flags["coupon_2025"] = 1
            if rec["mourning"]:
                flags["mourning"] = 1
            if air.get((dt, city_nm), 0) == 1:
                flags["air_bad"] = 1

            if rec["incentive_pct"] == "":
                lp_missing_days += 1
            else:
                lp_rates.add(rec["incentive_pct"])
                lp_grades.add(rec["localpay_grade"])

        # Major confounder count (core confounders affecting interpretation)
        major_cnt = (
            flags["holiday"]
            + flags["long_same"]
            + flags["same_sports"]
            + flags["same_concert"]
            + flags["coupon_2025"]
            + flags["mourning"]
            + (1 if (flags["heavy_rain"] or flags["weather_warn"]) else 0)
        )

        q4_rows.append(
            {
                "event_id": ev_id,
                "name": f["name"],
                "year": f["year"],
                "city_nm": city_nm,
                "days": len(ds),
                "lp_missing": 1 if lp_missing_days == len(ds) else 0,
                "lp_partial": 1 if (0 < lp_missing_days < len(ds)) else 0,
                "lp_has_C": 1 if "C" in lp_grades else 0,
                "lp_rate_changed": 1 if len(lp_rates) > 1 else 0,
                "major_cnt": major_cnt,
                **flags,
            }
        )
    return q4_rows


def run_q5(fests, panel):
    max_data_date = date(2025, 10, 31)

    # 1) Category-level comparison from train_panel (exact offline 7 categories)
    # Compare festival days vs non-festival days within ±7d of each festival (matched by weekend/weekday)
    cats = ["food", "retail", "life_svc", "medical", "education", "leisure", "culture"]
    cat_fest_sum = defaultdict(float)
    cat_base_sum = defaultdict(float)
    cat_fest_days = 0
    cat_base_days = 0

    # Also weekend-matched (Sat/Sun only)
    cat_fest_wknd_sum = defaultdict(float)
    cat_base_wknd_sum = defaultdict(float)
    cat_fest_wknd_days = 0
    cat_base_wknd_days = 0

    # Map (date, main_dong) -> role ('fest' or 'base') and weekend flag for detail_demo_hour
    fest_day_keys = set()
    base_day_keys = set()
    fest_wknd_keys = set()
    base_wknd_keys = set()

    for f in fests:
        dg = f["poly_main_dong"]
        s_d = f["start_d"]
        e_d = f["end_d"]
        f_dates = [d.strftime("%Y-%m-%d") for d in date_range(s_d, e_d)]
        b_dates = [
            d.strftime("%Y-%m-%d")
            for d in date_range(s_d - timedelta(days=7), min(e_d + timedelta(days=7), max_data_date))
            if not (s_d <= d <= e_d)
        ]

        for dt in f_dates:
            rec = panel.get((dt, dg))
            if not rec or rec["has_card"] != 1:
                continue
            cat_fest_days += 1
            fest_day_keys.add((dt, dg))
            for c in cats:
                cat_fest_sum[c] += rec["cats"][c]
            if rec["is_weekend"] == 1:
                cat_fest_wknd_days += 1
                fest_wknd_keys.add((dt, dg))
                for c in cats:
                    cat_fest_wknd_sum[c] += rec["cats"][c]

        for dt in b_dates:
            rec = panel.get((dt, dg))
            if not rec or rec["has_card"] != 1 or rec["fest_same"] == 1:
                continue
            cat_base_days += 1
            base_day_keys.add((dt, dg))
            for c in cats:
                cat_base_sum[c] += rec["cats"][c]
            if rec["is_weekend"] == 1:
                cat_base_wknd_days += 1
                base_wknd_keys.add((dt, dg))
                for c in cats:
                    cat_base_wknd_sum[c] += rec["cats"][c]

    # 2) Hour / Age / Sex from festival_detail_demo_hour.csv (excluding 미디어/통신, 공공/기업/단체)
    hour_fest = defaultdict(float)
    hour_base = defaultdict(float)
    hour_fest_wk = defaultdict(float)
    hour_base_wk = defaultdict(float)

    age_fest = defaultdict(float)
    age_base = defaultdict(float)
    age_fest_wk = defaultdict(float)
    age_base_wk = defaultdict(float)

    sex_fest = defaultdict(float)
    sex_base = defaultdict(float)

    with open(DETAIL_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["card_tpbuz_nm_1"] in NON_OFFLINE_CATS:
                continue
            key = (r["date"], r["admi_cty_no"])
            is_f = key in fest_day_keys
            is_b = key in base_day_keys
            if not is_f and not is_b:
                continue
            amt = float(r["amt"])
            hr = r["hour"].zfill(2)
            ag = r["age"].zfill(2)
            sx = r["sex"]

            if is_f:
                hour_fest[hr] += amt
                age_fest[ag] += amt
                sex_fest[sx] += amt
                if key in fest_wknd_keys:
                    hour_fest_wk[hr] += amt
                    age_fest_wk[ag] += amt
            elif is_b:
                hour_base[hr] += amt
                age_base[ag] += amt
                sex_base[sx] += amt
                if key in base_wknd_keys:
                    hour_base_wk[hr] += amt
                    age_base_wk[ag] += amt

    return {
        "cat_fest_sum": cat_fest_sum,
        "cat_base_sum": cat_base_sum,
        "cat_fest_days": cat_fest_days,
        "cat_base_days": cat_base_days,
        "cat_fest_wknd_sum": cat_fest_wknd_sum,
        "cat_base_wknd_sum": cat_base_wknd_sum,
        "cat_fest_wknd_days": cat_fest_wknd_days,
        "cat_base_wknd_days": cat_base_wknd_days,
        "hour_fest": hour_fest,
        "hour_base": hour_base,
        "hour_fest_wk": hour_fest_wk,
        "hour_base_wk": hour_base_wk,
        "age_fest": age_fest,
        "age_base": age_base,
        "age_fest_wk": age_fest_wk,
        "age_base_wk": age_base_wk,
        "sex_fest": sex_fest,
        "sex_base": sex_base,
        "n_fest_keys": len(fest_day_keys),
        "n_base_keys": len(base_day_keys),
        "n_fest_wk_keys": len(fest_wknd_keys),
        "n_base_wk_keys": len(base_wknd_keys),
    }


def pct(x: float) -> str:
    return f"{x*100:.1f}%"


def main():
    print("Loading data...")
    fests = load_festivals()
    air = load_air()
    panel, dongs_city, dongs_name, all_dates, _ = load_panel()
    print(f"Loaded {len(fests)} target festivals, {len(panel):,} panel rows.")

    q1_rows, q2_rows, all_sd_raw, all_sd_dow = run_q1_q2(fests, panel, dongs_city, dongs_name, all_dates)
    q4_rows = run_q4(fests, panel, air)
    q5 = run_q5(fests, panel)

    # Summarize Q1
    r_daily = np.array([r["r_daily"] for r in q1_rows if not math.isnan(r["r_daily"])])
    r_dow = np.array([r["r_dow_adj"] for r in q1_rows if not math.isnan(r["r_dow_adj"])])
    r_mon = np.array([r["r_monthly"] for r in q1_rows if not math.isnan(r["r_monthly"])])
    tr_diff = np.array([r["trend_diff_yr_pct"] for r in q1_rows if not math.isnan(r["trend_diff_yr_pct"])])

    high_trend = sorted(
        [r for r in q1_rows if not math.isnan(r["trend_diff_yr_pct"]) and abs(r["trend_diff_yr_pct"]) >= 15.0],
        key=lambda x: abs(x["trend_diff_yr_pct"]),
        reverse=True,
    )
    low_corr = sorted(
        [r for r in q1_rows if not math.isnan(r["r_daily"]) and r["r_daily"] < 0.3],
        key=lambda x: x["r_daily"],
    )

    # Summarize Q2
    sd_raw = np.array([r["sd_raw"] for r in q2_rows if not math.isnan(r["sd_raw"])])
    sd_dow = np.array([r["sd_dow"] for r in q2_rows if not math.isnan(r["sd_dow"])])
    sd_did = np.array([r["sd_did"] for r in q2_rows if not math.isnan(r["sd_did"])])
    h90_2 = np.array([r["half90_2d"] for r in q2_rows if not math.isnan(r["half90_2d"])])
    h90_3 = np.array([r["half90_3d"] for r in q2_rows if not math.isnan(r["half90_3d"])])
    h90_5 = np.array([r["half90_5d"] for r in q2_rows if not math.isnan(r["half90_5d"])])

    # Summarize Q4
    n_f = len(q4_rows)
    q4_counts = {
        "공휴일 겹침 (`is_holiday`)": sum(r["holiday"] for r in q4_rows),
        "설·추석 연휴 겹침": sum(r["seollal_chuseok"] for r in q4_rows),
        "장기 축제 겹침 (같은 동 `long_fest_same`)": sum(r["long_same"] for r in q4_rows),
        "장기 축제 겹침 (인접 동 `long_fest_nb`)": sum(r["long_nb"] for r in q4_rows),
        "스포츠 경기 겹침 (같은 동)": sum(r["same_sports"] for r in q4_rows),
        "스포츠 경기 겹침 (인접 동)": sum(r["nb_sports"] for r in q4_rows),
        "콘서트 겹침 (같은 동)": sum(r["same_concert"] for r in q4_rows),
        "콘서트 겹침 (인접 동)": sum(r["nb_concert"] for r in q4_rows),
        "강수 겹침 (`is_rainy`, ≥1mm)": sum(r["rainy"] for r in q4_rows),
        "강한 비 겹침 (`is_heavy_rain`, ≥10mm)": sum(r["heavy_rain"] for r in q4_rows),
        "기상특보 겹침 (`특보_아무거나`)": sum(r["weather_warn"] for r in q4_rows),
        "2025 소비쿠폰 기간 겹침": sum(r["coupon_2025"] for r in q4_rows),
        "국가애도기간 겹침 (`mourning`)": sum(r["mourning"] for r in q4_rows),
        "미세먼지 나쁨 겹침 (`air_bad_any`)": sum(r["air_bad"] for r in q4_rows),
        "지역화폐 혜택률 미확인 (빈칸)": sum(r["lp_missing"] for r in q4_rows),
        "지역화폐 혜택률 추정치(C등급) 포함": sum(r["lp_has_C"] for r in q4_rows),
        "축제 기간 중 지역화폐 혜택률 변동": sum(r["lp_rate_changed"] for r in q4_rows),
    }
    clean_0 = sum(1 for r in q4_rows if r["major_cnt"] == 0)
    clean_1 = sum(1 for r in q4_rows if r["major_cnt"] == 1)
    clean_2p = sum(1 for r in q4_rows if r["major_cnt"] >= 2)

    # Build Markdown report
    md = []
    md.append("# 분석계획서 EDA 결과 요약 (Q1 · Q2 · Q4 · Q5)")
    md.append("")
    md.append("- **기준 데이터**: `train_panel_10cities_dong_day.csv` (78열, 10개 시 271개 동), `master_festivals.csv` (분석 대상 80회차), `festival_detail_demo_hour.csv`, `air_quality_10cities_daily.csv`")
    md.append("- **타겟 매출 기준**: 오프라인 대면 매출(`amt_offline`, 미디어/통신·공공/기업/단체·제조/도매·방문판매·무점포서비스 제외)")
    md.append("")

    md.append("## Q1. 축제 전 기간 개최 동 vs 비교 동 매출 동조성 · 추세 차이")
    md.append(f"- **일별 로그 매출 상관계수(`r_daily`)**: 중앙값 **{np.median(r_daily):.3f}** (IQR {np.percentile(r_daily,25):.3f} ~ {np.percentile(r_daily,75):.3f}, 최소 {np.min(r_daily):.3f}, 최대 {np.max(r_daily):.3f})")
    md.append(f"  - `r_daily ≥ 0.50`: **{int((r_daily >= 0.5).sum())}/{len(r_daily)}회차 ({(r_daily >= 0.5).mean()*100:.1f}%)**, `r_daily < 0.30`: **{len(low_corr)}회차**")
    md.append(f"- **요일 효과 제거 후 잔차 상관계수(`r_dow_adj`)**: 중앙값 **{np.median(r_dow):.3f}** (IQR {np.percentile(r_dow,25):.3f} ~ {np.percentile(r_dow,75):.3f}) — 요일 패턴을 빼도 연휴·계절·경기 공통 충격이 유의하게 동조함")
    md.append(f"- **월별 평균 로그 매출 상관계수(`r_monthly`)**: 중앙값 **{np.median(r_mon):.3f}** (IQR {np.percentile(r_mon,25):.3f} ~ {np.percentile(r_mon,75):.3f})")
    md.append(f"- **연환산 상대 추세 차이(`log(개최동) - log(비교동)` 기울기)**: 중앙값 **{np.median(tr_diff):+.1f}%/년** (절댓값 중앙값 **{np.median(np.abs(tr_diff)):.1f}%/년**, IQR {np.percentile(tr_diff,25):+.1f}% ~ {np.percentile(tr_diff,75):+.1f}%)")
    md.append(f"  - 연 ±15% 이상 추세 이탈 회차: **{len(high_trend)}회차** (예: " + ", ".join(f"{r['name']} {r['year']}({r['trend_diff_yr_pct']:+.1f}%/년)" for r in high_trend[:5]) + ")")
    if low_corr:
        md.append("  - 일별 상관 `r_daily < 0.30` 저동조 회차: " + ", ".join(f"{r['name']} {r['year']}(r={r['r_daily']:.2f})" for r in low_corr[:6]))
    md.append("- **시사점**: 대다수 개최 동이 비교 동과 일별·월별 패턴을 공유해 비교 동 기반 반사실 예측이 성립함. 단, 일부 연 ±15% 이상 추세 이탈 동(신규 상권 급변 등)은 선형 추세 항 또는 급변 동 주의 표시가 필요함.")
    md.append("")

    md.append("## Q2. 비축제 기간 일별 매출 잡음 크기 및 구분 가능한 최소 효과")
    md.append(f"- **전체 271개 동 기준 (비축제일)**: 원시 일별 로그 표준편차 중앙값 **{np.median(all_sd_raw)*100:.1f}%**, 요일 제거 후 **{np.median(all_sd_dow)*100:.1f}%**")
    md.append(f"- **분석 대상 80회차 개최 동 기준 (축제 전 365일 비축제일)**:")
    md.append(f"  - 원시 일별 로그 표준편차: 중앙값 **{np.median(sd_raw)*100:.1f}%** (IQR {np.percentile(sd_raw,25)*100:.1f}% ~ {np.percentile(sd_raw,75)*100:.1f}%)")
    md.append(f"  - 요일 효과 제거 후: 중앙값 **{np.median(sd_dow)*100:.1f}%** (IQR {np.percentile(sd_dow,25)*100:.1f}% ~ {np.percentile(sd_dow,75)*100:.1f}%)")
    md.append(f"  - 비교 동 평균까지 제거(단순 이중차분 수준) 후 1일 잡음: 중앙값 **{np.median(sd_did)*100:.1f}%** (IQR {np.percentile(sd_did,25)*100:.1f}% ~ {np.percentile(sd_did,75)*100:.1f}%)")
    md.append("- **단순 이중차분 기준 기간별 경험적 90% 구간 반폭 (`(p95-p05)/2`, 구분 가능한 최소 효과)**:")
    md.append(f"  - 2일 연속(주말 단발): 중앙값 **±{np.median(h90_2)*100:.1f}%** (IQR ±{np.percentile(h90_2,25)*100:.1f}% ~ ±{np.percentile(h90_2,75)*100:.1f}%)")
    md.append(f"  - 3일 연속(주말 확장): 중앙값 **±{np.median(h90_3)*100:.1f}%** (IQR ±{np.percentile(h90_3,25)*100:.1f}% ~ ±{np.percentile(h90_3,75)*100:.1f}%)")
    md.append(f"  - 5일 연속(연휴·주간형): 중앙값 **±{np.median(h90_5)*100:.1f}%** (IQR ±{np.percentile(h90_5,25)*100:.1f}% ~ ±{np.percentile(h90_5,75)*100:.1f}%)")
    md.append("- **시사점**: 단순 이중차분만으로는 2~3일 단발 축제에서 약 ±14~16% 이하의 소규모 효과를 잡음과 구분하기 어려움 → 어제 대표 5건 모델 비교에서 Ridge/LightGBM이 기준선 대비 90% 오차 폭을 약 1/3 줄인 것(0.340 → 0.224)이 ML 반사실 모델 도입의 직접적 근거임.")
    md.append("")

    md.append("## Q4. 분석 대상 80회차 외부 요인 겹침 현황")
    md.append("| 겹침 요인 | 해당 회차 수 (80회차 중) | 비율 |")
    md.append("|---|---:|---:|")
    for k, v in q4_counts.items():
        md.append(f"| {k} | {v}회차 | {v/n_f*100:.1f}% |")
    md.append("")
    md.append(f"- **주요 혼란 요인(공휴일·장기축제·같은동 경기/콘서트·강한비(≥10mm)/특보·2025 소비쿠폰·애도기간) 복합 겹침 분포**:")
    md.append(f"  - 0개(청정 회차): **{clean_0}회차 ({clean_0/n_f*100:.1f}%)**")
    md.append(f"  - 1개 겹침: **{clean_1}회차 ({clean_1/n_f*100:.1f}%)**")
    md.append(f"  - 2개 이상 복합 겹침: **{clean_2p}회차 ({clean_2p/n_f*100:.1f}%)**")
    md.append("- **참고**: `매출급변_동_기간.csv`(황규현 12/22 재산정, 20개 동·26건) 겹침은 5단계 민감도 비교 및 7단계 겹침 표시 단계에서 합산 반영 예정.")
    md.append("")

    md.append("## Q5. 축제 기간 vs 전후 7일 비축제 기간 업종 · 시간대 · 연령 구성 변화")
    md.append(f"- **비교 기준**: 분석 대상 80회차 개최 동 기준, 축제일({q5['cat_fest_days']}동·일, 중 주말 {q5['cat_fest_wknd_days']}동·일) vs 전후 7일 비축제일({q5['cat_base_days']}동·일, 중 주말 {q5['cat_base_wknd_days']}동·일)")
    md.append("- 축제일은 주말 비중이 높으므로 **주말끼리 비교(금·토·일 아닌 토·일 기준 `is_weekend=1`)**를 함께 제시함.")
    md.append("")
    md.append("### 1) 오프라인 7대 업종별 변화 (`train_panel` 기준)")
    md.append("| 업종 | 전체: 축제 일평균 증감 | 주말끼리: 축제 일평균 증감 | 비축제 주말 비중 | 축제 주말 비중 | 비중 변화(%p) |")
    md.append("|---|---:|---:|---:|---:|---:|")
    cat_ko = {
        "food": "음식",
        "retail": "소매/유통",
        "life_svc": "생활서비스",
        "medical": "의료/건강",
        "education": "학문/교육",
        "leisure": "여가/오락",
        "culture": "문화/취미",
    }
    tot_f_all = sum(q5["cat_fest_sum"].values())
    tot_b_all = sum(q5["cat_base_sum"].values())
    tot_f_wk = sum(q5["cat_fest_wknd_sum"].values())
    tot_b_wk = sum(q5["cat_base_wknd_sum"].values())
    for c in ["food", "retail", "life_svc", "medical", "education", "leisure", "culture"]:
        f_avg = q5["cat_fest_sum"][c] / q5["cat_fest_days"]
        b_avg = q5["cat_base_sum"][c] / q5["cat_base_days"]
        chg_all = (f_avg / b_avg - 1.0) * 100.0
        f_wk_avg = q5["cat_fest_wknd_sum"][c] / q5["cat_fest_wknd_days"]
        b_wk_avg = q5["cat_base_wknd_sum"][c] / q5["cat_base_wknd_days"]
        chg_wk = (f_wk_avg / b_wk_avg - 1.0) * 100.0
        sh_b_wk = q5["cat_base_wknd_sum"][c] / tot_b_wk * 100.0
        sh_f_wk = q5["cat_fest_wknd_sum"][c] / tot_f_wk * 100.0
        md.append(f"| {cat_ko[c]} | {chg_all:+.1f}% | {chg_wk:+.1f}% | {sh_b_wk:.1f}% | {sh_f_wk:.1f}% | {sh_f_wk - sh_b_wk:+.2f}%p |")
    tot_chg_all = ((tot_f_all / q5["cat_fest_days"]) / (tot_b_all / q5["cat_base_days"]) - 1.0) * 100.0
    tot_chg_wk = ((tot_f_wk / q5["cat_fest_wknd_days"]) / (tot_b_wk / q5["cat_base_wknd_days"]) - 1.0) * 100.0
    md.append(f"| **오프라인 합계** | **{tot_chg_all:+.1f}%** | **{tot_chg_wk:+.1f}%** | **100.0%** | **100.0%** | **0.00%p** |")
    md.append("")

    md.append("### 2) 시간대별 변화 (`festival_detail_demo_hour.csv`, 주말끼리 비교)")
    md.append("| 시간대 | 비축제 주말 비중 | 축제 주말 비중 | 비중 변화(%p) | 주말 일평균 증감 |")
    md.append("|---|---:|---:|---:|---:|")
    htot_f_wk = sum(q5["hour_fest_wk"].values())
    htot_b_wk = sum(q5["hour_base_wk"].values())
    for hr in sorted(set(q5["hour_base_wk"].keys()) | set(q5["hour_fest_wk"].keys())):
        b_v = q5["hour_base_wk"][hr]
        f_v = q5["hour_fest_wk"][hr]
        sh_b = b_v / htot_b_wk * 100.0 if htot_b_wk > 0 else 0.0
        sh_f = f_v / htot_f_wk * 100.0 if htot_f_wk > 0 else 0.0
        chg_str = f"{((f_v / q5['n_fest_wk_keys']) / (b_v / q5['n_base_wk_keys']) - 1.0) * 100.0:+.1f}%" if b_v > 0 else "N/A"
        md.append(f"| {hr} ({HOUR_LABELS.get(hr, hr)}) | {sh_b:.1f}% | {sh_f:.1f}% | {sh_f - sh_b:+.2f}%p | {chg_str} |")
    md.append("")

    md.append("### 3) 연령대별 변화 (`festival_detail_demo_hour.csv`, 주말끼리 비교)")
    md.append("| 연령 코드 | 비축제 주말 비중 | 축제 주말 비중 | 비중 변화(%p) | 주말 일평균 증감 |")
    md.append("|---|---:|---:|---:|---:|")
    atot_f_wk = sum(q5["age_fest_wk"].values())
    atot_b_wk = sum(q5["age_base_wk"].values())
    for ag in sorted(set(q5["age_base_wk"].keys()) | set(q5["age_fest_wk"].keys())):
        b_v = q5["age_base_wk"][ag]
        f_v = q5["age_fest_wk"][ag]
        sh_b = b_v / atot_b_wk * 100.0 if atot_b_wk > 0 else 0.0
        sh_f = f_v / atot_f_wk * 100.0 if atot_f_wk > 0 else 0.0
        chg_str = f"{((f_v / q5['n_fest_wk_keys']) / (b_v / q5['n_base_wk_keys']) - 1.0) * 100.0:+.1f}%" if b_v > 0 else "N/A"
        md.append(f"| {ag} | {sh_b:.1f}% | {sh_f:.1f}% | {sh_f - sh_b:+.2f}%p | {chg_str} |")
    md.append("")

    md.append("### 4) 성별 변화 (`festival_detail_demo_hour.csv`, 전체 기준)")
    stot_f = sum(q5["sex_fest"].values())
    stot_b = sum(q5["sex_base"].values())
    for sx in sorted(set(q5["sex_base"].keys()) | set(q5["sex_fest"].keys())):
        sh_b = q5["sex_base"][sx] / stot_b * 100.0 if stot_b > 0 else 0.0
        sh_f = q5["sex_fest"][sx] / stot_f * 100.0 if stot_f > 0 else 0.0
        md.append(f"- 성별 `{sx}`: 비축제 {sh_b:.1f}% → 축제 {sh_f:.1f}% ({sh_f - sh_b:+.2f}%p)")
    md.append("")

    report_text = "\n".join(md)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"Saved report to {REPORT_PATH}")
    print("\n" + "=" * 60)
    print(report_text)


if __name__ == "__main__":
    main()
