"""
에어코리아 최종확정 측정자료(2022~2025년 연도별 ZIP) -> 10개 시 일별 미세먼지(PM10 · PM2.5) 집계 스크립트
- 출처: 에어코리아(airkorea.or.kr) 최종확정 측정자료 2022~2025.zip (2025년은 월보 확정 통계)
- 외부 라이브러리(openpyxl/pandas) 없이 표준 Python(zipfile + ElementTree.iterparse + multiprocessing)으로 병렬 처리
- 처리 규칙:
  1) 10개 시(수원·광명·시흥·안산·안양·용인·포천·하남·화성·부천)의 '도시대기' 측정망 우선 집계 (도시대기 결측일만 도로변대기 등 보조)
  2) 음수/결측(-999 등) 제외 후 일평균(pm10_avg, pm25_avg) · 일최대(pm10_max, pm25_max) 산출
  3) 결측 시·일은 같은 날 가장 가까운 인접 시 값으로 보완(_f 열, 결측 0%) + 보완 출처(_from 열) 기록
  4) 환경부 미세먼지 예보 등급 플래그 추가:
     - pm10_bad (>=81), pm10_very_bad (>=151)
     - pm25_bad (>=36), pm25_very_bad (>=76)
     - air_bad_any (pm10_bad=1 또는 pm25_bad=1)

실행 예시:
  python preprocessing/build_air_quality_daily.py \
    --zip-2022 path/to/2022.zip \
    --zip-2023 path/to/2023.zip \
    --zip-2024 path/to/2024.zip \
    --zip-2025 path/to/2025.zip \
    --out data/processed/air_quality \
    --workers 6
"""

import argparse
import csv
import io
import math
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

TARGET_10 = ["광명", "부천", "수원", "시흥", "안산", "안양", "용인", "포천", "하남", "화성"]
CITY_SHORT_TO_FULL = {
    "광명": "광명시", "부천": "부천시", "수원": "수원시", "시흥": "시흥시", "안산": "안산시",
    "안양": "안양시", "용인": "용인시", "포천": "포천시", "하남": "하남시", "화성": "화성시",
}

# 시별 중심 좌표 (결측일 최단거리 인접 시 보완용)
CITY_COORDS = {
    "광명": (37.4786, 126.8644), "부천": (37.5034, 126.7660), "수원": (37.2636, 127.0286),
    "시흥": (37.3800, 126.8029), "안산": (37.3219, 126.8309), "안양": (37.3943, 126.9568),
    "용인": (37.2411, 127.1775), "포천": (37.8949, 127.2003), "하남": (37.5393, 127.2148),
    "화성": (37.1995, 126.8312),
}

# 지역명('경기 수원시', '경기 수원' 등) -> 10개 시 매핑
def match_target_city(region_str):
    if not region_str or not region_str.startswith("경기"):
        return None
    for c in TARGET_10:
        if c in region_str:
            return c
    return None


def col_letters_to_idx(ref):
    """엑셀 셀 참조('J2' -> 9, 'K2' -> 10)에서 0-based 열 인덱스 추출."""
    idx = 0
    for ch in ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return idx - 1


def process_one_xlsx(args):
    zip_path, inner_name = args
    t0 = time.time()
    # (date_str, city, is_urban) -> [pm10_sum, pm10_cnt, pm10_max, pm25_sum, pm25_cnt, pm25_max]
    agg = {}

    with zipfile.ZipFile(zip_path, "r") as oz:
        xbytes = oz.read(inner_name)

    with zipfile.ZipFile(io.BytesIO(xbytes), "r") as xz:
        # 1. sharedStrings 로드 + 대상 10개 시 지역명 인덱스 집합 사전 계산 (초고속 필터링!)
        ss = []
        if "xl/sharedStrings.xml" in xz.namelist():
            for _, el in ET.iterparse(xz.open("xl/sharedStrings.xml"), events=("end",)):
                if el.tag.endswith("}si"):
                    ss.append("".join(el.itertext()))
                    el.clear()

        target_region_ss_idx = {}
        urban_ss_idx = set()
        for i, s in enumerate(ss):
            c = match_target_city(s)
            if c is not None:
                target_region_ss_idx[str(i)] = c
            if s == "도시대기":
                urban_ss_idx.add(str(i))

        # 2. sheet1.xml 스트리밍 파싱
        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in xz.namelist():
            sheet_name = sorted(n for n in xz.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))[0]

        header_map = {}
        row_idx = 0
        # Col indices (default AirKorea order: 0=지역, 1=망, 4=측정일시, 9=PM10, 10=PM25)
        c_reg, c_net, c_dt, c_pm10, c_pm25 = 0, 1, 4, 9, 10
        cur_cells = {}

        ns_v = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v"
        for _, el in ET.iterparse(xz.open(sheet_name), events=("end",)):
            tag = el.tag
            if tag.endswith("}c"):
                r_ref = el.attrib.get("r", "")
                ci = col_letters_to_idx(r_ref)
                if row_idx == 0 or ci in (c_reg, c_net, c_dt, c_pm10, c_pm25):
                    v_el = el.find(ns_v)
                    if v_el is not None and v_el.text is not None:
                        cur_cells[ci] = (el.attrib.get("t"), v_el.text)
            elif tag.endswith("}row"):
                if row_idx == 0:
                    for ci, (t, val) in cur_cells.items():
                        sval = ss[int(val)] if t == "s" else val
                        header_map[sval.strip()] = ci
                    c_reg = header_map.get("지역", 0)
                    c_net = header_map.get("망", 1)
                    c_dt = header_map.get("측정일시", 4)
                    c_pm10 = header_map.get("PM10", 9)
                    c_pm25 = header_map.get("PM25", 10)
                else:
                    reg_cell = cur_cells.get(c_reg)
                    if reg_cell is not None:
                        rt, rv = reg_cell
                        city = target_region_ss_idx.get(rv) if rt == "s" else match_target_city(rv)
                        if city is not None:
                            dt_cell = cur_cells.get(c_dt)
                            if dt_cell is not None:
                                dt_s = ss[int(dt_cell[1])] if dt_cell[0] == "s" else dt_cell[1]
                                if len(dt_s) >= 8:
                                    ymd = dt_s[:8]
                                    if "20220101" <= ymd <= "20251031":
                                        net_cell = cur_cells.get(c_net)
                                        is_urban = 1 if (net_cell is not None and (
                                            (net_cell[0] == "s" and net_cell[1] in urban_ss_idx) or
                                            (net_cell[0] != "s" and net_cell[1] == "도시대기")
                                        )) else 0

                                        pm10_val = pm25_val = None
                                        p10_c = cur_cells.get(c_pm10)
                                        if p10_c is not None:
                                            try:
                                                v = float(ss[int(p10_c[1])] if p10_c[0] == "s" else p10_c[1])
                                                if 0 <= v <= 2000:
                                                    pm10_val = v
                                            except Exception:
                                                pass
                                        p25_c = cur_cells.get(c_pm25)
                                        if p25_c is not None:
                                            try:
                                                v = float(ss[int(p25_c[1])] if p25_c[0] == "s" else p25_c[1])
                                                if 0 <= v <= 1000:
                                                    pm25_val = v
                                            except Exception:
                                                pass

                                        if pm10_val is not None or pm25_val is not None:
                                            dstr = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
                                            k = (dstr, city, is_urban)
                                            acc = agg.get(k)
                                            if acc is None:
                                                acc = [0.0, 0, -1.0, 0.0, 0, -1.0]
                                                agg[k] = acc
                                            if pm10_val is not None:
                                                acc[0] += pm10_val
                                                acc[1] += 1
                                                if pm10_val > acc[2]:
                                                    acc[2] = pm10_val
                                            if pm25_val is not None:
                                                acc[3] += pm25_val
                                                acc[4] += 1
                                                if pm25_val > acc[5]:
                                                    acc[5] = pm25_val
                cur_cells.clear()
                row_idx += 1
                el.clear()

    return inner_name, agg, round(time.time() - t0, 1)


def main():
    parser = argparse.ArgumentParser(description="에어코리아 2022~2025 10개 시 일별 미세먼지 집계")
    parser.add_argument("--zip-2022", required=True)
    parser.add_argument("--zip-2023", required=True)
    parser.add_argument("--zip-2024", required=True)
    parser.add_argument("--zip-2025", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)

    # 2022-01 ~ 2025-10 대상 월별 xlsx 목록 수집
    tasks = []
    for yr, zp in [(2022, args.zip_2022), (2023, args.zip_2023), (2024, args.zip_2024), (2025, args.zip_2025)]:
        with zipfile.ZipFile(zp, "r") as zf:
            for nm in sorted(zf.namelist()):
                if not nm.lower().endswith(".xlsx"):
                    continue
                if yr == 2025 and ("11월" in nm or "12월" in nm):
                    continue
                tasks.append((zp, nm))

    print(f"Dispatching {len(tasks)} monthly AirKorea XLSX files across {args.workers} workers...")
    merged = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_xlsx, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            nm, agg, sec = fut.result()
            done += 1
            for k, v in agg.items():
                cur = merged.get(k)
                if cur is None:
                    merged[k] = v
                else:
                    cur[0] += v[0]; cur[1] += v[1]; cur[2] = max(cur[2], v[2])
                    cur[3] += v[3]; cur[4] += v[4]; cur[5] = max(cur[5], v[5])
            if done % 10 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} files ({time.time() - t0:.1f}s)")

    # 10개 시 x 1,400일 패널 생성 (도시대기 우선, 결측일만 타 측정망 -> 그래도 결측이면 최단거리 시 보완)
    all_dates = []
    cur = datetime(2022, 1, 1).date()
    while cur <= datetime(2025, 10, 31).date():
        all_dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)
    assert len(all_dates) == 1400

    # 도시별 최단거리 이웃 정렬
    nearest = {}
    for c1 in TARGET_10:
        lat1, lon1 = CITY_COORDS[c1]
        nearest[c1] = sorted(
            [c2 for c2 in TARGET_10 if c2 != c1],
            key=lambda c2: math.hypot(lat1 - CITY_COORDS[c2][0], lon1 - CITY_COORDS[c2][1]),
        )

    raw_grid = {}
    for d in all_dates:
        for c in TARGET_10:
            u = merged.get((d, c, 1))
            o = merged.get((d, c, 0))
            p10 = p10_mx = p25 = p25_mx = None
            src = ""
            if u and u[1] > 0:
                p10, p10_mx = round(u[0] / u[1], 1), round(u[2], 1)
                src = "도시대기"
            elif o and o[1] > 0:
                p10, p10_mx = round(o[0] / o[1], 1), round(o[2], 1)
                src = "기타측정망"
            if u and u[4] > 0:
                p25, p25_mx = round(u[3] / u[4], 1), round(u[5], 1)
                if not src: src = "도시대기"
            elif o and o[4] > 0:
                p25, p25_mx = round(o[3] / o[4], 1), round(o[5], 1)
                if not src: src = "기타측정망"
            raw_grid[(d, c)] = (p10, p10_mx, p25, p25_mx, src)

    out_rows = []
    miss_p10 = miss_p25 = imp_p10 = imp_p25 = 0
    for d in all_dates:
        for c in TARGET_10:
            p10, p10_mx, p25, p25_mx, src = raw_grid[(d, c)]
            p10_f, p10_mx_f, p10_from = p10, p10_mx, ""
            p25_f, p25_mx_f, p25_from = p25, p25_mx, ""

            if p10 is None:
                miss_p10 += 1
                for nb in nearest[c]:
                    if raw_grid[(d, nb)][0] is not None:
                        p10_f, p10_mx_f, p10_from = raw_grid[(d, nb)][0], raw_grid[(d, nb)][1], nb
                        imp_p10 += 1
                        break
            if p25 is None:
                miss_p25 += 1
                for nb in nearest[c]:
                    if raw_grid[(d, nb)][2] is not None:
                        p25_f, p25_mx_f, p25_from = raw_grid[(d, nb)][2], raw_grid[(d, nb)][3], nb
                        imp_p25 += 1
                        break

            p10_bad = 1 if (p10_f is not None and p10_f >= 81.0) else 0
            p10_vbad = 1 if (p10_f is not None and p10_f >= 151.0) else 0
            p25_bad = 1 if (p25_f is not None and p25_f >= 36.0) else 0
            p25_vbad = 1 if (p25_f is not None and p25_f >= 76.0) else 0

            out_rows.append({
                "date": d,
                "city": c,
                "city_nm": CITY_SHORT_TO_FULL[c],
                "air_src": src,
                "pm10_avg": "" if p10 is None else p10,
                "pm10_max": "" if p10_mx is None else p10_mx,
                "pm25_avg": "" if p25 is None else p25,
                "pm25_max": "" if p25_mx is None else p25_mx,
                "pm10_avg_f": "" if p10_f is None else p10_f,
                "pm10_max_f": "" if p10_mx_f is None else p10_mx_f,
                "pm10_from": p10_from,
                "pm25_avg_f": "" if p25_f is None else p25_f,
                "pm25_max_f": "" if p25_mx_f is None else p25_mx_f,
                "pm25_from": p25_from,
                "pm10_bad": p10_bad,
                "pm10_very_bad": p10_vbad,
                "pm25_bad": p25_bad,
                "pm25_very_bad": p25_vbad,
                "air_bad_any": 1 if (p10_bad or p25_bad) else 0,
            })

    out_p = os.path.join(args.out, "air_quality_10cities_daily.csv")
    with open(out_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    rem_p10 = sum(1 for r in out_rows if r["pm10_avg_f"] == "")
    rem_p25 = sum(1 for r in out_rows if r["pm25_avg_f"] == "")
    bad_days = sum(r["air_bad_any"] for r in out_rows)
    print(f"Saved air_quality_10cities_daily.csv: {len(out_rows):,} rows ({time.time() - t0:.1f}s)")
    print(f"  raw_miss: pm10={miss_p10}, pm25={miss_p25} | imputed: pm10={imp_p10}, pm25={imp_p25} | remaining_miss: pm10={rem_p10}, pm25={rem_p25}")
    print(f"  air_bad_any city-days: {bad_days:,} ({bad_days/len(out_rows)*100:.1f}%)")


if __name__ == "__main__":
    main()
