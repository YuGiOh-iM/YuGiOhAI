"""
지역화폐 혜택 날짜표 합본(지역화폐_혜택_날짜표_합본.csv)을 최종 학습 데이터(train_panel_10cities_dong_day.csv)에
(date, city_nm) 기준으로 LEFT JOIN하는 스크립트.
- 추가 컬럼 5개: incentive_pct, charge_limit_manwon, cashback_pct, localpay_grade, mourning
- 빈칸(미확인 기간)은 0으로 채우지 않고 빈칸('') 그대로 유지 (데이터 명세서 규칙 준수)
- 반복 실행해도 컬럼이 중복 추가되지 않도록 멱등(idempotent) 처리

실행 예시:
  python preprocessing/join_localpay_panel.py \
    --panel data/processed/train_panel/train_panel_10cities_dong_day.csv \
    --localpay data/external/지역화폐_혜택_날짜표_합본.csv \
    --out data/processed/train_panel/train_panel_10cities_dong_day.csv
"""

import argparse
import csv
import os
import shutil

LOCALPAY_COLS = [
    "incentive_pct",
    "charge_limit_manwon",
    "cashback_pct",
    "localpay_grade",
    "mourning",
]


def main():
    parser = argparse.ArgumentParser(description="train_panel에 지역화폐 혜택 합본 (date, city_nm) LEFT JOIN")
    parser.add_argument("--panel", required=True, help="입력 train_panel_10cities_dong_day.csv 경로")
    parser.add_argument("--localpay", required=True, help="지역화폐_혜택_날짜표_합본.csv 경로")
    parser.add_argument("--out", required=True, help="출력 CSV 경로 (입력과 같으면 안전하게 교체)")
    args = parser.parse_args()

    # 1. 지역화폐 합본 로드 및 키 중복 검증
    lp_map = {}
    with open(args.localpay, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["date"].strip(), r["city_nm"].strip())
            if key in lp_map:
                raise ValueError(f"Duplicate (date, city_nm) key in localpay CSV: {key}")
            lp_map[key] = (
                r["incentive_pct"].strip(),
                r["charge_limit_manwon"].strip(),
                r["cashback_pct"].strip(),
                r["grade"].strip(),
                r["mourning"].strip(),
            )
    print(f"Loaded localpay table: {len(lp_map):,} unique (date, city_nm) keys")

    # 2. train_panel 스트리밍 LEFT JOIN
    tmp_out = args.out + ".tmp"
    total_rows = matched_valid = matched_incentive = mourning_rows = 0
    unmatched_valid = 0

    with open(args.panel, encoding="utf-8-sig", newline="") as fin, \
         open(tmp_out, "w", encoding="utf-8-sig", newline="") as fout:
        reader = csv.DictReader(fin)
        base_cols = [c for c in reader.fieldnames if c not in LOCALPAY_COLS]
        out_cols = base_cols + LOCALPAY_COLS

        writer = csv.writer(fout)
        writer.writerow(out_cols)

        for row in reader:
            total_rows += 1
            key = (row["date"], row["city_nm"])
            vals = lp_map.get(key)
            if vals is not None:
                if row.get("has_card_data") == "1":
                    matched_valid += 1
                if vals[0] != "":
                    matched_incentive += 1
                if vals[4] == "1":
                    mourning_rows += 1
                lp_vals = list(vals)
            else:
                if row.get("has_card_data") == "1":
                    unmatched_valid += 1
                # 미매칭(부천 2025 등): 빈칸 유지 (0으로 채우지 않음)
                lp_vals = ["", "", "", "", ""]

            writer.writerow([row[c] for c in base_cols] + lp_vals)

    shutil.move(tmp_out, args.out)
    print(f"Saved {args.out}: {total_rows:,} rows x {len(out_cols)} cols")
    print(f"  valid(has_card_data=1) matched={matched_valid:,}, unmatched={unmatched_valid}")
    print(f"  non-empty incentive_pct rows={matched_incentive:,}, mourning=1 rows={mourning_rows:,}")


if __name__ == "__main__":
    main()
