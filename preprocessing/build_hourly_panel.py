"""
경기도 10개 시(271개 동 × 1,400일) 시간대별 오프라인·음식업 일×동 카드 매출 집계 스크립트
- 목적: 축제 시간대(주간 11~17시 / 저녁·야간 17~23시 / 활동시간 11~23시 등)만 잘라 예측할 때
        가짜 축제(위약) 90% 오차 폭이 하루 전체보다 줄어드는지 검증하기 위한 패널 생성
- build_train_panel.py와 완전히 동일한 10개 시 필터, 용인 2024.10 복구, 2024.12 CP949 인코딩,
  오프라인 대면 업종 제외 규칙을 적용하며, 기존 train_panel의 amt_offline 합계와 1원 단위 일치 검증 수행
- 산출물 (--out 폴더, Git 커밋 금지):
  1) card_hourly_10cities_dong_day.csv : 379,400행 × 22열 (date, admi_cty_no, has_card_data + 10개 시간대 + 블록 합계)
  2) HOURLY_PANEL_QA.md                : 산술 정합성(train_panel 대조) 및 처리 요약 리포트
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

NON_OFFLINE_CAT1 = {"미디어/통신", "공공/기업/단체"}
NON_OFFLINE_CAT2 = {"제조/도매", "방문판매", "무점포서비스"}


def decode_zip_name(info):
    if info.flag_bits & 0x800:
        return info.filename
    try:
        raw = info.filename.encode("cp437")
    except Exception:
        return info.filename
    for enc in ("cp949", "euc-kr", "utf-8"):
        try:
            return raw.decode(enc)
        except Exception:
            pass
    return info.filename


def process_one_month(args):
    ym, source_kind, outer_zip_path, inner_name_or_path, valid_dongs = args
    t0 = time.time()

    # (yyyymmdd, admi_cty_no) -> 20 ints:
    #   [0..9]   : amt_offline for hour 01..10
    #   [10..19] : amt_food (offline) for hour 01..10
    dd_agg = {}
    stats = {"ym": ym, "files": 0, "rows": 0, "bad_hour": 0, "errors": []}

    if source_kind == "override":
        zbytes = open(inner_name_or_path, "rb").read()
    else:
        with zipfile.ZipFile(outer_zip_path, "r") as oz:
            zbytes = oz.read(inner_name_or_path)

    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as iz:
        for ni in iz.infolist():
            if ni.is_dir():
                continue
            cname = decode_zip_name(ni)
            if not cname.lower().endswith(".csv"):
                continue
            if "과천" in cname or "이천" in cname:
                continue

            stats["files"] += 1
            with iz.open(ni) as tf:
                sample = b"".join(tf.readline() for _ in range(30))
            try:
                sample.decode("utf-8-sig")
                enc = "utf-8-sig"
            except UnicodeDecodeError:
                enc = "cp949"

            try:
                with iz.open(ni) as raw_f:
                    text_f = io.TextIOWrapper(raw_f, encoding=enc, errors="replace", newline="")
                    _ = text_f.readline()
                    for line in text_f:
                        parts = line.rstrip("\r\n").split(",")
                        if len(parts) < 12:
                            continue
                        admi = parts[2]
                        if admi not in valid_dongs:
                            continue

                        cat1 = parts[4]
                        cat2 = parts[5]
                        if (cat1 in NON_OFFLINE_CAT1) or (cat2 in NON_OFFLINE_CAT2):
                            continue

                        hr_s = parts[6].strip()
                        try:
                            hidx = int(hr_s) - 1
                        except ValueError:
                            stats["bad_hour"] += 1
                            continue
                        if not (0 <= hidx <= 9):
                            stats["bad_hour"] += 1
                            continue

                        ymd = parts[0]
                        amt = int(parts[10])
                        stats["rows"] += 1

                        key = (ymd, admi)
                        acc = dd_agg.get(key)
                        if acc is None:
                            acc = [0] * 20
                            dd_agg[key] = acc
                        acc[hidx] += amt
                        if cat1 == "음식":
                            acc[10 + hidx] += amt
            except Exception as e:
                stats["errors"].append(f"{cname}: {e}")

    stats["elapsed_s"] = round(time.time() - t0, 1)
    return dd_agg, stats


def main():
    parser = argparse.ArgumentParser(description="10개 시 시간대별 오프라인·음식업 일×동 카드 매출 집계")
    parser.add_argument("--card-zip", required=True, help="경기도_카드소비데이터.zip 경로")
    parser.add_argument("--override-zip", action="append", default=[], help="특정 월 교체 ZIP (예: 202410=path/to/202410_fixed.zip)")
    parser.add_argument("--train-panel", required=True, help="기존 train_panel_10cities_dong_day.csv 경로 (키 정렬 및 산술 QA 대조용)")
    parser.add_argument("--out", required=True, help="출력 폴더")
    parser.add_argument("--workers", type=int, default=6, help="병렬 워커 수 (기본 6)")
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)

    # 1. 기존 train_panel에서 (date, admi_cty_no, has_card_data, amt_offline, amt_food) 로드
    panel_keys = []
    valid_dongs = set()
    with open(args.train_panel, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            admi = r["admi_cty_no"]
            valid_dongs.add(admi)
            hc = int(r["has_card_data"])
            ref_off = int(r["amt_offline"]) if (hc == 1 and r["amt_offline"] != "") else None
            ref_food = int(r["amt_food"]) if (hc == 1 and r["amt_food"] != "") else None
            panel_keys.append((r["date"], admi, hc, ref_off, ref_food))
    print(f"Loaded train_panel keys: {len(panel_keys):,} rows, {len(valid_dongs)} valid dongs", flush=True)

    # 2. 월별 ZIP 작업 목록
    overrides = {}
    for item in args.override_zip:
        ym, p = item.split("=", 1)
        overrides[ym.strip()] = p.strip()

    tasks = []
    with zipfile.ZipFile(args.card_zip, "r") as oz:
        for info in sorted(oz.infolist(), key=lambda x: decode_zip_name(x)):
            name = decode_zip_name(info)
            if not name.lower().endswith(".zip"):
                continue
            m = re.search(r"(20\d{4})", name)
            ym = m.group(1) if m else name
            if ym in overrides:
                tasks.append((ym, "override", args.card_zip, overrides[ym], valid_dongs))
            else:
                tasks.append((ym, "outer", args.card_zip, info.filename, valid_dongs))

    print(f"Dispatching {len(tasks)} monthly ZIPs across {args.workers} workers...", flush=True)

    merged = {}
    all_stats = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_month, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            dd_agg, st = fut.result()
            done += 1
            all_stats.append(st)
            for k, v in dd_agg.items():
                cur = merged.get(k)
                if cur is None:
                    merged[k] = v
                else:
                    for i in range(20):
                        cur[i] += v[i]
            if done % 10 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} months ({time.time() - t_start:.1f}s)", flush=True)

    total_rows = sum(s["rows"] for s in all_stats)
    bad_hours = sum(s["bad_hour"] for s in all_stats)
    all_errors = [f"{s['ym']}: {e}" for s in all_stats for e in s["errors"]]

    # 3. CSV 저장 및 train_panel amt_offline 1원 단위 일치 QA
    out_csv = os.path.join(args.out, "card_hourly_10cities_dong_day.csv")
    header = [
        "date", "admi_cty_no", "has_card_data",
        "off_h01", "off_h02", "off_h03", "off_h04", "off_h05",
        "off_h06", "off_h07", "off_h08", "off_h09", "off_h10",
        "off_day_11_17", "off_eve_17_23", "off_active_11_23", "off_night_19_24", "off_all_sum",
        "food_day_11_17", "food_eve_17_23", "food_active_11_23", "food_all_sum",
    ]
    mismatch_off = 0
    mismatch_food = 0
    tot_off_sum = 0
    tot_eve_sum = 0
    tot_day_sum = 0
    tot_act_sum = 0

    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for d, admi, hc, ref_off, ref_food in panel_keys:
            if hc != 1:
                w.writerow([d, admi, hc] + [""] * 19)
                continue
            ymd = d.replace("-", "")
            acc = merged.get((ymd, admi))
            if acc is None:
                acc = [0] * 20
            off_h = acc[:10]
            food_h = acc[10:20]

            off_day = off_h[3] + off_h[4] + off_h[5]          # 04~06 (11~17시)
            off_eve = off_h[6] + off_h[7] + off_h[8]          # 07~09 (17~23시)
            off_act = off_day + off_eve                       # 04~09 (11~23시)
            off_ngt = off_h[7] + off_h[8] + off_h[9]          # 08~10 (19~24시)
            off_all = sum(off_h)

            food_day = food_h[3] + food_h[4] + food_h[5]
            food_eve = food_h[6] + food_h[7] + food_h[8]
            food_act = food_day + food_eve
            food_all = sum(food_h)

            if ref_off is not None and off_all != ref_off:
                mismatch_off += 1
            if ref_food is not None and food_all != ref_food:
                mismatch_food += 1

            tot_off_sum += off_all
            tot_day_sum += off_day
            tot_eve_sum += off_eve
            tot_act_sum += off_act

            w.writerow([d, admi, hc] + off_h + [off_day, off_eve, off_act, off_ngt, off_all, food_day, food_eve, food_act, food_all])

    elapsed = time.time() - t_start
    qa_lines = [
        "# 10개 시 시간대별 오프라인·음식업 일×동 패널 QA 리포트 (2026-12-24)",
        "",
        f"- **산출 파일**: `card_hourly_10cities_dong_day.csv` ({len(panel_keys):,}행 × {len(header)}열, {os.path.getsize(out_csv)/(1024*1024):.1f} MB)",
        f"- **처리 오프라인 원시 행 수**: {total_rows:,}행 (오류 {len(all_errors)}건, 비정상 시간코드 {bad_hours}건, 소요 {elapsed:.1f}초)",
        f"- **산술 정합성 검증 (`train_panel` 대조)**:",
        f"  - `off_all_sum == amt_offline` 불일치 행: **{mismatch_off}건**",
        f"  - `food_all_sum == amt_food` 불일치 행: **{mismatch_food}건**",
        f"- **시간대 블록별 오프라인 매출 비중**:",
        f"  - 주간 `11~17시 (04~06)`: **{tot_day_sum/tot_off_sum*100:.2f}%**",
        f"  - 저녁·야간 `17~23시 (07~09)`: **{tot_eve_sum/tot_off_sum*100:.2f}%**",
        f"  - 활동시간 `11~23시 (04~09)`: **{tot_act_sum/tot_off_sum*100:.2f}%**",
    ]
    qa_path = os.path.join(args.out, "HOURLY_PANEL_QA.md")
    with open(qa_path, "w", encoding="utf-8") as f:
        f.write("\n".join(qa_lines) + "\n")
    print("\n".join(qa_lines), flush=True)


if __name__ == "__main__":
    main()
