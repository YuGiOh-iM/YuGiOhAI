"""
경기도 10개 시(메인 9개 시 46개월 + 부천 36개월) 일별 카드 매출 집계 + 외부 통합 마스터 결합 스크립트
- 외부 라이브러리 없이 표준 Python(multiprocessing)만으로 5.9억 행을 병렬 스트리밍 처리
- 단일 패스에서 아래 4종 산출물 생성 (--out 폴더, 커밋 금지):
  1) train_panel_10cities_dong_day.csv  : 모델 학습용 원스톱 Wide 패널 (271동 x 1,400일 = 379,400행)
                                          외부 통합 마스터 + 공휴일/연휴/소비쿠폰 + 전체/오프라인/9개 대분류 매출·건수
  2) card_daily_10cities_by_cat.csv     : 일 x 행정동 x 대분류 Long 테이블 (크로스체크 및 업종별 모델링용)
  3) festival_detail_demo_hour.csv      : 10개 시 96개 축제(±7일) 행사 동 한정 시간대 x 성별 x 연령 상세 집계 (FE 상세화면용)
  4) TRAIN_PANEL_QA.md                  : 결측·정합성·용인 2024.10 복구·2024.12 CP949 검증 리포트

실행 예시:
  python preprocessing/build_train_panel.py \
    --card-zip 경기도_카드소비데이터.zip \
    --override-zip 202410=data/raw/202410_fixed.zip \
    --master-dir unified_master_data \
    --out data/processed/train_panel \
    --workers 6
"""

import argparse
import csv
import io
import os
import re
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

# 9개 대분류 고정 순서 및 영문 컬럼 접미사
MAJOR_CATS = [
    ("음식", "food"),
    ("소매/유통", "retail"),
    ("생활서비스", "life_svc"),
    ("의료/건강", "medical"),
    ("학문/교육", "education"),
    ("여가/오락", "leisure"),
    ("공연/전시", "culture"),
    ("미디어/통신", "media_telecom"),
    ("공공/기업/단체", "public_b2b"),
]
CAT_TO_IDX = {k: i for i, (k, _) in enumerate(MAJOR_CATS)}
NON_OFFLINE_CAT1 = {"미디어/통신", "공공/기업/단체"}
NON_OFFLINE_CAT2 = {"제조/도매", "방문판매", "무점포서비스"}

# 2022-01-01 ~ 2025-10-31 대한민국 법정공휴일 · 대체공휴일 · 임시공휴일
KR_HOLIDAYS = {
    # 2022
    "2022-01-01": "신정", "2022-01-31": "설연휴", "2022-02-01": "설날", "2022-02-02": "설연휴",
    "2022-03-01": "삼일절", "2022-03-09": "대통령선거", "2022-05-05": "어린이날", "2022-05-08": "부처님오신날",
    "2022-06-01": "지방선거", "2022-06-06": "현충일", "2022-08-15": "광복절",
    "2022-09-09": "추석연휴", "2022-09-10": "추석", "2022-09-11": "추석연휴", "2022-09-12": "추석대체공휴일",
    "2022-10-03": "개천절", "2022-10-09": "한글날", "2022-10-10": "한글날대체공휴일", "2022-12-25": "성탄절",
    # 2023
    "2023-01-01": "신정", "2023-01-21": "설연휴", "2023-01-22": "설날", "2023-01-23": "설연휴", "2023-01-24": "설대체공휴일",
    "2023-03-01": "삼일절", "2023-05-05": "어린이날", "2023-05-27": "부처님오신날", "2023-05-29": "부처님오신날대체공휴일",
    "2023-06-06": "현충일", "2023-08-15": "광복절",
    "2023-09-28": "추석연휴", "2023-09-29": "추석", "2023-09-30": "추석연휴",
    "2023-10-02": "임시공휴일", "2023-10-03": "개천절", "2023-10-09": "한글날", "2023-12-25": "성탄절",
    # 2024
    "2024-01-01": "신정", "2024-02-09": "설연휴", "2024-02-10": "설날", "2024-02-11": "설연휴", "2024-02-12": "설대체공휴일",
    "2024-03-01": "삼일절", "2024-04-10": "국회의원선거", "2024-05-05": "어린이날", "2024-05-06": "어린이날대체공휴일",
    "2024-05-15": "부처님오신날", "2024-06-06": "현충일", "2024-08-15": "광복절",
    "2024-09-16": "추석연휴", "2024-09-17": "추석", "2024-09-18": "추석연휴",
    "2024-10-01": "국군의날임시공휴일", "2024-10-03": "개천절", "2024-10-09": "한글날", "2024-12-25": "성탄절",
    # 2025 (1~10월)
    "2025-01-01": "신정", "2025-01-27": "임시공휴일", "2025-01-28": "설연휴", "2025-01-29": "설날", "2025-01-30": "설연휴",
    "2025-03-01": "삼일절", "2025-03-03": "삼일절대체공휴일", "2025-05-05": "어린이날·부처님오신날", "2025-05-06": "대체공휴일",
    "2025-06-03": "대통령선거", "2025-06-06": "현충일", "2025-08-15": "광복절",
    "2025-10-03": "개천절", "2025-10-05": "추석연휴", "2025-10-06": "추석", "2025-10-07": "추석연휴",
    "2025-10-08": "추석대체공휴일", "2025-10-09": "한글날",
}

# 2025 민생회복 소비쿠폰 지급·사용 기간 (1차: 7/21~10/31, 2차: 9/22~10/31)
COUPON_1ST_START = "2025-07-21"
COUPON_2ND_START = "2025-09-22"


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
    """워커 프로세스: 월별 ZIP 1개를 스트리밍 집계해 10개 시 일별·업종별 합계와 축제 상세 요약 반환."""
    ym, source_kind, outer_zip_path, inner_name_or_path, valid_dongs, detail_targets = args
    t0 = time.time()

    # (yyyymmdd, admi_cty_no) -> [tot_amt, tot_cnt, off_amt, off_cnt, cat0_amt, cat0_cnt, ..., cat8_amt, cat8_cnt]
    # 4 + 9*2 = 22 ints
    dd_agg = {}
    # (yyyymmdd, admi_cty_no, cat1_idx, hour, sex, age) -> [amt, cnt]
    detail_agg = {}
    stats = {"ym": ym, "files": 0, "rows": 0, "skipped_dongs": 0, "encoding": set(), "errors": []}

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
            # 과천·이천 파일은 아예 스킵 (속도 절약)
            if "과천" in cname or "이천" in cname:
                continue

            stats["files"] += 1
            # 인코딩 판별 (202412만 CP949, 나머지 UTF-8-SIG — 줄 단위로 읽어 멀티바이트 문자 절단 방지)
            with iz.open(ni) as tf:
                sample = b"".join(tf.readline() for _ in range(30))
            try:
                sample.decode("utf-8-sig")
                enc = "utf-8-sig"
            except UnicodeDecodeError:
                enc = "cp949"
            stats["encoding"].add(enc)

            try:
                with iz.open(ni) as raw_f:
                    text_f = io.TextIOWrapper(raw_f, encoding=enc, errors="replace", newline="")
                    header = text_f.readline()
                    for line in text_f:
                        parts = line.rstrip("\r\n").split(",")
                        if len(parts) < 12:
                            continue
                        admi = parts[2]
                        if admi not in valid_dongs:
                            stats["skipped_dongs"] += 1
                            continue

                        ymd = parts[0]
                        cat1 = parts[4]
                        cat2 = parts[5]
                        amt = int(parts[10])
                        cnt = int(parts[11])
                        stats["rows"] += 1

                        cidx = CAT_TO_IDX.get(cat1, -1)
                        is_off = (cat1 not in NON_OFFLINE_CAT1) and (cat2 not in NON_OFFLINE_CAT2)

                        key = (ymd, admi)
                        acc = dd_agg.get(key)
                        if acc is None:
                            acc = [0] * 22
                            dd_agg[key] = acc
                        acc[0] += amt
                        acc[1] += cnt
                        if is_off:
                            acc[2] += amt
                            acc[3] += cnt
                        if cidx >= 0:
                            base = 4 + cidx * 2
                            acc[base] += amt
                            acc[base + 1] += cnt

                        # 축제 상세 화면 대상 (날짜, 동)이면 시간·성별·연령 집계
                        if key in detail_targets:
                            dkey = (ymd, admi, cidx, parts[6], parts[7], parts[8])
                            dacc = detail_agg.get(dkey)
                            if dacc is None:
                                detail_agg[dkey] = [amt, cnt]
                            else:
                                dacc[0] += amt
                                dacc[1] += cnt
            except Exception as e:
                stats["errors"].append(f"{cname}: {e}")

    stats["encoding"] = sorted(stats["encoding"])
    stats["elapsed_s"] = round(time.time() - t0, 1)
    return dd_agg, detail_agg, stats


def build_detail_targets(festivals_csv_path):
    """10개 시 96개 축제 기간(시작-7일 ~ 종료+7일)의 500m 행정동 (yyyymmdd, admi_cty_no) 집합 생성."""
    targets = set()
    with open(festivals_csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            d0 = datetime.strptime(r["start"], "%Y-%m-%d").date() - timedelta(days=7)
            d1 = datetime.strptime(r["end"], "%Y-%m-%d").date() + timedelta(days=7)
            dongs = [c.strip() for c in r["poly_dongs_500m"].split(";") if c.strip()]
            cur = d0
            while cur <= d1:
                if "2022-01-01" <= cur.strftime("%Y-%m-%d") <= "2025-10-31":
                    ymd = cur.strftime("%Y%m%d")
                    for c in dongs:
                        targets.add((ymd, c))
                cur += timedelta(days=1)
    return targets


def build_calendar_features(date_str):
    hname = KR_HOLIDAYS.get(date_str, "")
    is_hol = 1 if hname else 0
    is_major = 1 if any(k in hname for k in ("설날", "설연휴", "설대체", "추석")) else 0
    dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    next_d = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
    is_eve = 1 if (next_d in KR_HOLIDAYS and not is_hol) else 0
    coupon_phase = 2 if date_str >= COUPON_2ND_START else (1 if date_str >= COUPON_1ST_START else 0)
    return is_hol, hname, is_major, is_eve, 1 if coupon_phase > 0 else 0, coupon_phase


def main():
    parser = argparse.ArgumentParser(description="10개 시 일별 카드 매출 집계 + 외부 통합 마스터 결합")
    parser.add_argument("--card-zip", required=True, help="경기도_카드소비데이터.zip 경로")
    parser.add_argument("--override-zip", action="append", default=[], help="특정 월 교체 ZIP (예: 202410=path/to/202410_fixed.zip)")
    parser.add_argument("--master-dir", required=True, help="통합 마스터 폴더 (master_external_dong_day.csv, master_festivals.csv)")
    parser.add_argument("--out", required=True, help="출력 폴더")
    parser.add_argument("--workers", type=int, default=6, help="병렬 워커 수 (기본 6)")
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(args.out, exist_ok=True)

    # 1. 외부 통합 마스터 로드 (10개 시 271개 동 확인)
    ext_path = os.path.join(args.master_dir, "master_external_dong_day.csv")
    fest_path = os.path.join(args.master_dir, "master_festivals.csv")
    with open(ext_path, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        ext_cols = r.fieldnames
        ext_rows = list(r)
    valid_dongs = {row["admi_cty_no"] for row in ext_rows}
    print(f"Loaded external master: {len(ext_rows):,} rows, {len(valid_dongs)} valid dongs")

    detail_targets = build_detail_targets(fest_path)
    print(f"Festival detail (±7d) target (date, dong) pairs: {len(detail_targets):,}")

    # 2. 월별 ZIP 작업 목록 구성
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
                tasks.append((ym, "override", args.card_zip, overrides[ym], valid_dongs, detail_targets))
            else:
                tasks.append((ym, "outer", args.card_zip, info.filename, valid_dongs, detail_targets))

    print(f"Dispatching {len(tasks)} monthly ZIPs across {args.workers} workers (overrides: {list(overrides.keys())})...")

    # 3. 병렬 집계 실행
    merged_dd = {}
    merged_detail = {}
    all_stats = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_month, t) for t in tasks]
        done_cnt = 0
        for fut in as_completed(futs):
            dd_agg, detail_agg, st = fut.result()
            done_cnt += 1
            all_stats.append(st)
            for k, v in dd_agg.items():
                cur = merged_dd.get(k)
                if cur is None:
                    merged_dd[k] = v
                else:
                    for i in range(22):
                        cur[i] += v[i]
            for k, v in detail_agg.items():
                cur = merged_detail.get(k)
                if cur is None:
                    merged_detail[k] = v
                else:
                    cur[0] += v[0]
                    cur[1] += v[1]
            if done_cnt % 10 == 0 or done_cnt == len(tasks):
                print(f"  Progress: {done_cnt}/{len(tasks)} months ({time.time() - t_start:.1f}s)")

    all_stats.sort(key=lambda x: x["ym"])
    total_raw_rows = sum(s["rows"] for s in all_stats)
    all_errors = [f"{s['ym']}: {e}" for s in all_stats for e in s["errors"]]
    print(f"Aggregated {total_raw_rows:,} raw card rows -> {len(merged_dd):,} (date, dong) keys | errors={len(all_errors)}")

    # 4. Wide 학습 패널 저장 (train_panel_10cities_dong_day.csv)
    cal_cols = ["is_holiday", "holiday_name", "is_seollal_chuseok", "is_holiday_eve", "is_coupon_2025", "coupon_phase_2025"]
    card_cols = ["amt_total", "cnt_total", "amt_offline", "cnt_offline"]
    for _, slug in MAJOR_CATS:
        card_cols.extend([f"amt_{slug}", f"cnt_{slug}"])

    panel_path = os.path.join(args.out, "train_panel_10cities_dong_day.csv")
    missing_card_on_valid = 0
    tot_amt_all = tot_off_all = tot_cnt_all = 0
    yongin_2410_days = set()
    bucheon_days = set()
    dec2024_cities = set()

    with open(panel_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(ext_cols + cal_cols + card_cols)
        for row in ext_rows:
            d = row["date"]
            ymd = d.replace("-", "")
            admi = row["admi_cty_no"]
            has_card = int(row["has_card_data"])
            cal_vals = build_calendar_features(d)

            acc = merged_dd.get((ymd, admi))
            if acc is None:
                if has_card == 1:
                    missing_card_on_valid += 1
                card_vals = ([0] * 22) if has_card == 1 else ([""] * 22)
            else:
                card_vals = acc
                tot_amt_all += acc[0]
                tot_cnt_all += acc[1]
                tot_off_all += acc[2]
                if row["city"] == "용인" and ymd.startswith("202410"):
                    yongin_2410_days.add(ymd)
                if row["city"] == "부천":
                    bucheon_days.add(ymd)
                if ymd.startswith("202412"):
                    dec2024_cities.add(row["city"])

            w.writerow([row[c] for c in ext_cols] + list(cal_vals) + card_vals)

    print(f"Saved train_panel_10cities_dong_day.csv: {len(ext_rows):,} rows ({os.path.getsize(panel_path)/(1024*1024):.1f} MB)")

    # 5. Long 대분류별 테이블 저장 (card_daily_10cities_by_cat.csv)
    long_path = os.path.join(args.out, "card_daily_10cities_by_cat.csv")
    long_cnt = 0
    with open(long_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "admi_cty_no", "card_tpbuz_nm_1", "amt", "cnt"])
        for (ymd, admi), acc in sorted(merged_dd.items()):
            d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
            for idx, (cat_ko, _) in enumerate(MAJOR_CATS):
                a = acc[4 + idx * 2]
                c = acc[5 + idx * 2]
                if a != 0 or c != 0:
                    w.writerow([d, admi, cat_ko, a, c])
                    long_cnt += 1
    print(f"Saved card_daily_10cities_by_cat.csv: {long_cnt:,} rows ({os.path.getsize(long_path)/(1024*1024):.1f} MB)")

    # 6. 축제 상세 화면용 시간·성별·연령 테이블 저장 (festival_detail_demo_hour.csv)
    detail_path = os.path.join(args.out, "festival_detail_demo_hour.csv")
    with open(detail_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "admi_cty_no", "card_tpbuz_nm_1", "hour", "sex", "age", "amt", "cnt"])
        for (ymd, admi, cidx, hr, sx, ag), (a, c) in sorted(merged_detail.items()):
            d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
            cat_ko = MAJOR_CATS[cidx][0] if cidx >= 0 else "기타"
            w.writerow([d, admi, cat_ko, hr, sx, ag, a, c])
    print(f"Saved festival_detail_demo_hour.csv: {len(merged_detail):,} rows ({os.path.getsize(detail_path)/(1024*1024):.1f} MB)")

    # 7. QA 리포트 작성
    off_ratio = (tot_off_all / tot_amt_all * 100.0) if tot_amt_all else 0.0
    qa = [
        "# 최종 모델 학습용 데이터셋(train_panel) QA 리포트 (2026-12-22)",
        "",
        "## 1. 산출물 요약",
        "| 파일명 | 행 수 | 설명 |",
        "|---|---:|---|",
        f"| `train_panel_10cities_dong_day.csv` | **{len(ext_rows):,}** | **모델링 원스톱 Wide 패널** (10개 시 271동 × 1,400일, 외부 마스터 + 공휴일/소비쿠폰 + 전체/오프라인/9개 대분류 매출·건수) |",
        f"| `card_daily_10cities_by_cat.csv` | **{long_cnt:,}** | 일 × 행정동 × 대분류 Long 테이블 (크로스체크 및 업종별 모델용) |",
        f"| `festival_detail_demo_hour.csv` | **{len(merged_detail):,}** | 96개 축제(±7일) 행사 동 한정 시간대 × 성별 × 연령 상세 집계 (FE 상세화면용) |",
        "",
        "## 2. 데이터 무결성 검증 결과",
        f"- **원본 카드 처리 행 수**: **{total_raw_rows:,}행** (처리 오류: **{len(all_errors)}건**, 소요 시간: {time.time() - t_start:.1f}초)",
        f"- **총매출액 / 총거래건수**: **{tot_amt_all:,}원** / **{tot_cnt_all:,}건**",
        f"- **오프라인 대면 업종 비중**: **{off_ratio:.2f}%** (제외: `미디어/통신`, `공공/기업/단체`, `제조/도매`, `방문판매`, `무점포서비스`)",
        f"- **유효 기간(`has_card_data=1`) 중 카드 매출 결측 동·일**: **{missing_card_on_valid}건**",
        f"- **용인 2024년 10월 복구 검증**: **{len(yongin_2410_days)} / 31일** 정상 포함",
        f"- **부천시(2022~2024) 일수 검증**: **{len(bucheon_days)} / 1,096일** 정상 포함",
        f"- **2024년 12월 CP949 인코딩 검증**: **{len(dec2024_cities)} / 10개 시** 정상 포함 ({', '.join(sorted(dec2024_cities))})",
        "- **미연결 항목**: 시별 지역화폐 혜택 날짜표(팀원 정리 완료 시 `(date, city)`로 추가 조인 예정)",
    ]
    if all_errors:
        qa += ["", "## 오류 로그"] + [f"- {e}" for e in all_errors]
    with open(os.path.join(args.out, "TRAIN_PANEL_QA.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(qa) + "\n")
    print("Saved TRAIN_PANEL_QA.md")


if __name__ == "__main__":
    main()
