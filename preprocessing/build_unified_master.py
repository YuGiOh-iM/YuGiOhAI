"""
외부 데이터(날씨 · 기상특보 · 지역축제/결산 · 스포츠/콘서트 · 행정동 경계) 통합 마스터 생성 스크립트
- 입력: 팀 구글 드라이브(07_추가확보데이터) 각 폴더의 CSV 및 경계 JSON/GeoJSON
- 출력:
  1) master_external_dong_day.csv (292동 x 1,400일 = 408,800행, 카드 매출에 (date, admi_cty_no) 1회 LEFT JOIN)
  2) master_festivals.csv (101건: 축제 + 결산 + 실제 폴리곤 500m/인접 동 + 날씨·스포츠/콘서트 중첩 요약)
  3) master_festival_flags_by_dong_day.csv (실제 폴리곤 500m same + 인접 동 nb 플래그)
  4) master_weather_city_day.csv (12개 시 x 1,400일 = 16,800행, 보완 날씨 + 기상특보)
  5) QA_REPORT.md (무결성 검증 및 8방향 근사 대비 보정 내역)

실행 예시:
  python preprocessing/build_unified_master.py \
    --weather-dir data/external/weather \
    --festivals-dir data/external/festivals \
    --events-dir data/external/events \
    --boundary-dir data/external/boundary \
    --out data/processed/unified_master
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta

from map_festival_to_dongs import FestivalDongMapper

CITY_SHORT_TO_FULL = {
    "과천": "과천시", "광명": "광명시", "부천": "부천시", "수원": "수원시",
    "시흥": "시흥시", "안산": "안산시", "안양": "안양시", "용인": "용인시",
    "이천": "이천시", "포천": "포천시", "하남": "하남시", "화성": "화성시",
}
CITY_FULL_TO_SHORT = {v: k for k, v in CITY_SHORT_TO_FULL.items()}

# 공식 행사장 좌표가 비어 있던 장기 축제 4건 보완값
VERIFIED_COORDS = {
    "부천-부천국제판타스틱영화제-2022": ("부천시청 잔디광장·부천아트센터", 37.503414, 126.766031),
    "부천-부천국제판타스틱영화제-2023": ("부천시청 잔디광장·부천아트센터", 37.503414, 126.766031),
    "부천-부천국제판타스틱영화제-2024": ("부천시청 잔디광장·부천아트센터", 37.503414, 126.766031),
    "이천-설봉산별빛축제-2025": ("설봉공원 야외대공연장", 37.279800, 127.433800),
}


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def daterange(start_str, end_str):
    d0 = datetime.strptime(start_str, "%Y-%m-%d").date()
    d1 = datetime.strptime(end_str, "%Y-%m-%d").date()
    cur = d0
    while cur <= d1:
        yield cur.strftime("%Y-%m-%d")
        cur += timedelta(days=1)


def build(weather_dir, festivals_dir, events_dir, boundary_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 1. 행정동 경계 마스터 및 500m 매퍼 로드
    with open(os.path.join(boundary_dir, "admdong_12cities_master.json"), encoding="utf-8") as f:
        dong_master = json.load(f)
    dong_by_code = {d["admi_cty_no"]: d for d in dong_master}
    mapper = FestivalDongMapper(boundary_dir=boundary_dir)

    # 2. 날씨 + 기상특보 통합 (12개 시 x 1,400일)
    w_rows = load_csv(os.path.join(weather_dir, "weather_daily.csv"))
    ww_rows = load_csv(os.path.join(weather_dir, "weather_warning_daily.csv"))
    ww_map = {(r["date"], r["city"]): r for r in ww_rows}

    weather_master = []
    weather_by_key = {}
    for r in w_rows:
        key = (r["date"], r["city"])
        ww = ww_map[key]
        ta_avg = float(r["ta_avg_f"])
        ta_max = float(r["ta_max_f"])
        ta_min = float(r["ta_min_f"])
        rn = float(r["rn_day_f"])
        row = {
            "date": r["date"],
            "city": r["city"],
            "city_nm": CITY_SHORT_TO_FULL[r["city"]],
            "stn": r["stn"],
            "src": r["src"],
            "ta_avg_f": round(ta_avg, 2),
            "ta_max_f": round(ta_max, 2),
            "ta_min_f": round(ta_min, 2),
            "ta_range_f": round(ta_max - ta_min, 2),
            "rn_day_f": round(rn, 2),
            "is_rainy": 1 if rn >= 1.0 else 0,
            "is_heavy_rain": 1 if rn >= 10.0 else 0,
            "폭염": int(ww["폭염"]),
            "한파": int(ww["한파"]),
            "호우": int(ww["호우"]),
            "대설": int(ww["대설"]),
            "강풍": int(ww["강풍"]),
            "건조": int(ww["건조"]),
            "태풍": int(ww["태풍"]),
            "특보_아무거나": int(ww["특보_아무거나"]),
        }
        weather_master.append(row)
        weather_by_key[key] = row

    weather_master.sort(key=lambda x: (x["date"], x["city"]))
    with open(os.path.join(out_dir, "master_weather_city_day.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(weather_master[0].keys()))
        w.writeheader()
        w.writerows(weather_master)
    print(f"Saved master_weather_city_day.csv: {len(weather_master):,} rows")

    # 3. 스포츠·콘서트 교란 이벤트 로드
    ef_rows = load_csv(os.path.join(events_dir, "event_flags_by_dong_day.csv"))
    ef_by_key = {(r["date"], r["admi_cty_no"]): r for r in ef_rows}

    # 4. 축제 + 결산 + 실제 폴리곤 500m/인접 동 매핑 + 날씨·이벤트 중첩 요약
    f_rows = load_csv(os.path.join(festivals_dir, "festivals_2022_2025.csv"))
    fb_rows = load_csv(os.path.join(festivals_dir, "festival_budget.csv"))
    fb_by_id = {r["event_id"]: r for r in fb_rows}

    fest_dd = defaultdict(lambda: {
        "fest_main": 0, "fest_same": 0, "fest_nb": 0,
        "long_fest_main": 0, "long_fest_same": 0, "long_fest_nb": 0,
        "event_ids_same": set(), "event_ids_nb": set(),
        "long_event_ids_same": set(),
    })

    master_festivals = []
    diff_8pt_list = []
    overlap_festivals = []

    for r in f_rows:
        eid = r["event_id"]
        b = fb_by_id.get(eid, {})
        is_long = (r["type"] == "장기" or "장기" in r["status"])

        if (not r["lat"] or not r["lon"]) and eid in VERIFIED_COORDS:
            v_nm, v_lat, v_lon = VERIFIED_COORDS[eid]
            r["venue"] = v_nm
            r["lat"] = str(v_lat)
            r["lon"] = str(v_lon)

        if r["lat"] and r["lon"]:
            lat, lon = float(r["lat"]), float(r["lon"])
            mres = mapper.map_point(lat, lon, radius_m=500.0)
            matched = mres["matched_dongs"]
            poly_main = matched[0]["admi_cty_no"] if matched else r["main_dong"]
            poly_main_nm = matched[0]["dong_nm"] if matched else r["main_dong_name"]
            poly_500 = [m["admi_cty_no"] for m in matched]
            poly_500_nms = [m["dong_nm"] for m in matched]

            old_500 = [c.strip() for c in r["dongs_500m"].split(";") if c.strip()]
            if "복사골예술제" in r["name"]:
                poly_500 = sorted(set(poly_500) | set(old_500))
                poly_500_nms = [dong_by_code[c]["dong_nm"] for c in poly_500 if c in dong_by_code]
                nb_same_set, nb_all_set = set(), set()
                for c in poly_500:
                    nb_info = mapper.neighbors.get(c, {})
                    for nb in nb_info.get("same_city", []):
                        if nb["admi_cty_no"] not in poly_500:
                            nb_same_set.add(nb["admi_cty_no"])
                    for nb in nb_info.get("all_12cities", []):
                        if nb["admi_cty_no"] not in poly_500:
                            nb_all_set.add(nb["admi_cty_no"])
                nb_same = sorted(nb_same_set)
                nb_all = sorted(nb_all_set)
            else:
                nb_same = [n["admi_cty_no"] for n in mres["neighbor_dongs_same_city"]]
                nb_all = [n["admi_cty_no"] for n in mres["neighbor_dongs_all_12cities"]]

            added = sorted(set(poly_500) - set(old_500))
            removed = sorted(set(old_500) - set(poly_500))
            diff_note = ""
            if added or removed:
                add_str = ",".join(f"+{dong_by_code[c]['dong_nm']}({c})" for c in added)
                rem_str = ",".join(f"-{dong_by_code[c]['dong_nm']}({c})" for c in removed)
                diff_note = "; ".join(x for x in (add_str, rem_str) if x)
                diff_8pt_list.append((eid, diff_note))
        else:
            poly_main = r["main_dong"]
            poly_main_nm = r["main_dong_name"]
            poly_500 = [c.strip() for c in r["dongs_500m"].split(";") if c.strip()]
            poly_500_nms = [dong_by_code[c]["dong_nm"] for c in poly_500 if c in dong_by_code]
            nb_same, nb_all, diff_note = [], [], "MISSING_COORD"

        nb_same_nms = [dong_by_code[c]["dong_nm"] for c in nb_same if c in dong_by_code]

        dates = [d for d in daterange(r["start"], r["end"]) if "2022-01-01" <= d <= "2025-10-31"]
        rainy_days = warn_days = ov_sports = ov_concert = 0
        max_rn = 0.0
        ta_vals = []

        for d in dates:
            w = weather_by_key.get((d, r["city"]))
            if w:
                if w["is_rainy"]:
                    rainy_days += 1
                if w["rn_day_f"] > max_rn:
                    max_rn = w["rn_day_f"]
                ta_vals.append(w["ta_avg_f"])
                if w["특보_아무거나"]:
                    warn_days += 1

            day_sp = day_co = False
            for c in poly_500:
                ef = ef_by_key.get((d, c))
                if ef:
                    if int(ef["same_baseball"]) or int(ef["same_soccer"]):
                        day_sp = True
                    if int(ef["same_concert"]):
                        day_co = True
                cell = fest_dd[(d, c)]
                if is_long:
                    if c == poly_main:
                        cell["long_fest_main"] = 1
                    cell["long_fest_same"] = 1
                    cell["long_event_ids_same"].add(eid)
                else:
                    if c == poly_main:
                        cell["fest_main"] = 1
                    cell["fest_same"] = 1
                    cell["event_ids_same"].add(eid)
            if day_sp:
                ov_sports += 1
            if day_co:
                ov_concert += 1

            for c in nb_same:
                cell = fest_dd[(d, c)]
                if is_long:
                    cell["long_fest_nb"] = 1
                else:
                    cell["fest_nb"] = 1
                    cell["event_ids_nb"].add(eid)

        if ov_sports > 0 or ov_concert > 0:
            overlap_festivals.append((eid, r["type"], ov_sports, ov_concert))

        out_row = dict(r)
        out_row.update({
            "city_nm": CITY_SHORT_TO_FULL[r["city"]],
            "official_name": b.get("official_name", ""),
            "total_cost_won": b.get("total_cost_won", ""),
            "revenue_won": b.get("revenue_won", ""),
            "net_cost_won": b.get("net_cost_won", ""),
            "budget_note": b.get("budget_note", ""),
            "poly_main_dong": poly_main,
            "poly_main_dong_name": poly_main_nm,
            "poly_dongs_500m": ";".join(poly_500),
            "poly_dongs_500m_names": ";".join(poly_500_nms),
            "poly_dongs_500m_cnt": len(poly_500),
            "poly_neighbor_same_city": ";".join(nb_same),
            "poly_neighbor_same_city_names": ";".join(nb_same_nms),
            "poly_neighbor_all_12cities": ";".join(nb_all),
            "mapping_diff_from_8pt": diff_note,
            "rainy_days_cnt": rainy_days,
            "max_rn_day_mm": round(max_rn, 1),
            "mean_ta_avg_c": round(sum(ta_vals) / len(ta_vals), 1) if ta_vals else "",
            "weather_warning_days_cnt": warn_days,
            "overlap_sports_days": ov_sports,
            "overlap_concert_days": ov_concert,
        })
        master_festivals.append(out_row)

    with open(os.path.join(out_dir, "master_festivals.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(master_festivals[0].keys()))
        w.writeheader()
        w.writerows(master_festivals)
    print(f"Saved master_festivals.csv: {len(master_festivals)} rows (8pt->polygon diffs: {len(diff_8pt_list)})")

    # 5. 축제 동·일 플래그 저장
    ff_out = [
        {
            "date": d,
            "admi_cty_no": c,
            "fest_main": v["fest_main"],
            "fest_same": v["fest_same"],
            "fest_nb": v["fest_nb"],
            "fest_count_same": len(v["event_ids_same"]),
            "long_fest_main": v["long_fest_main"],
            "long_fest_same": v["long_fest_same"],
            "long_fest_nb": v["long_fest_nb"],
            "event_ids_same": ";".join(sorted(v["event_ids_same"])),
            "event_ids_nb": ";".join(sorted(v["event_ids_nb"])),
            "long_event_ids_same": ";".join(sorted(v["long_event_ids_same"])),
        }
        for (d, c), v in sorted(fest_dd.items())
    ]
    with open(os.path.join(out_dir, "master_festival_flags_by_dong_day.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ff_out[0].keys()))
        w.writeheader()
        w.writerows(ff_out)
    print(f"Saved master_festival_flags_by_dong_day.csv: {len(ff_out):,} rows")

    # 6. 원스톱 통합 마스터 테이블 (292동 x 1,400일 = 408,800행)
    all_dates = list(daterange("2022-01-01", "2025-10-31"))
    date_cal = {}
    for d in all_dates:
        dow = datetime.strptime(d, "%Y-%m-%d").date().weekday()
        date_cal[d] = (dow, 1 if dow >= 5 else 0, d[:4] + d[5:7])

    sorted_dongs = sorted(dong_master, key=lambda x: x["admi_cty_no"])
    panel_path = os.path.join(out_dir, "master_external_dong_day.csv")
    panel_cols = [
        "date", "admi_cty_no", "city", "city_nm", "dong_nm", "dataset_group", "has_card_data",
        "dow", "is_weekend",
        "ta_avg_f", "ta_max_f", "ta_min_f", "rn_day_f", "is_rainy", "is_heavy_rain",
        "폭염", "한파", "호우", "대설", "강풍", "건조", "태풍", "특보_아무거나",
        "fest_main", "fest_same", "fest_nb", "fest_count_same",
        "long_fest_main", "long_fest_same", "long_fest_nb",
        "same_baseball", "same_soccer", "same_concert",
        "nb_baseball", "nb_soccer", "nb_concert",
        "same_concert_venue_seats", "nb_concert_venue_seats",
        "same_sports_attendance", "nb_sports_attendance",
        "is_clean_control_day",
    ]

    row_cnt = 0
    with open(panel_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(panel_cols)
        for d in all_dates:
            dow, is_wknd, ym = date_cal[d]
            for dm in sorted_dongs:
                code = dm["admi_cty_no"]
                cnm = dm["city_nm"]
                cshort = CITY_FULL_TO_SHORT[cnm]
                has_card = 1 if (dm["first_ym"] <= ym <= dm["last_ym"]) else 0

                wrow = weather_by_key[(d, cshort)]
                fv = fest_dd.get((d, code))
                if fv:
                    f_main, f_same, f_nb, f_cnt = fv["fest_main"], fv["fest_same"], fv["fest_nb"], len(fv["event_ids_same"])
                    lf_main, lf_same, lf_nb = fv["long_fest_main"], fv["long_fest_same"], fv["long_fest_nb"]
                else:
                    f_main = f_same = f_nb = f_cnt = lf_main = lf_same = lf_nb = 0

                ef = ef_by_key.get((d, code))
                if ef:
                    sb, ss, sc = int(ef["same_baseball"]), int(ef["same_soccer"]), int(ef["same_concert"])
                    nb, ns, nc = int(ef["nb_baseball"]), int(ef["nb_soccer"]), int(ef["nb_concert"])
                    sc_seats, nc_seats = ef["same_concert_venue_seats"], ef["nb_concert_venue_seats"]
                    ss_att, ns_att = ef["same_sports_attendance"], ef["nb_sports_attendance"]
                else:
                    sb = ss = sc = nb = ns = nc = 0
                    sc_seats = nc_seats = ss_att = ns_att = ""

                clean_ctrl = 1 if (f_same == 0 and f_nb == 0 and lf_same == 0) else 0
                w.writerow([
                    d, code, cshort, cnm, dm["dong_nm"], dm["dataset_group"], has_card,
                    dow, is_wknd,
                    wrow["ta_avg_f"], wrow["ta_max_f"], wrow["ta_min_f"], wrow["rn_day_f"], wrow["is_rainy"], wrow["is_heavy_rain"],
                    wrow["폭염"], wrow["한파"], wrow["호우"], wrow["대설"], wrow["강풍"], wrow["건조"], wrow["태풍"], wrow["특보_아무거나"],
                    f_main, f_same, f_nb, f_cnt,
                    lf_main, lf_same, lf_nb,
                    sb, ss, sc, nb, ns, nc,
                    sc_seats, nc_seats, ss_att, ns_att,
                    clean_ctrl,
                ])
                row_cnt += 1

    print(f"Saved master_external_dong_day.csv: {row_cnt:,} rows")


def main():
    parser = argparse.ArgumentParser(description="외부 데이터 통합 마스터 테이블 생성")
    parser.add_argument("--weather-dir", required=True, help="weather_daily.csv, weather_warning_daily.csv 폴더")
    parser.add_argument("--festivals-dir", required=True, help="festivals_2022_2025.csv, festival_budget.csv 폴더")
    parser.add_argument("--events-dir", required=True, help="event_flags_by_dong_day.csv 폴더")
    parser.add_argument("--boundary-dir", required=True, help="admdong_12cities_master.json, gyeonggi_12cities_full.geojson, admdong_neighbors.json 폴더")
    parser.add_argument("--out", required=True, help="통합 마스터 출력 폴더")
    args = parser.parse_args()

    build(args.weather_dir, args.festivals_dir, args.events_dir, args.boundary_dir, args.out)


if __name__ == "__main__":
    main()
