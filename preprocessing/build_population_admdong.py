"""
행정안전부 주민등록인구(행정동별 · 성별 · 1세별) -> 10개 시 271개 동 연령 구조 정제 스크립트
- 출처: 공공데이터포털 「행정안전부_지역별(행정동) 성별 연령별 주민등록 인구수」 (20241231.csv, 20251031.csv)
- 출력:
  1) pop_admdong_age_10cities_202412.csv : 2024년 12월 기준 271/271개 동 100% 1:1 일치 (카드 2022~2024 부천 포함 기준)
  2) pop_admdong_age_10cities_202510.csv : 2025년 10월 기준 271/271개 동 (2025년 개편 3개 동[박달1·2동, 유림동] 구 코드 합산 매핑)
  3) POP_QA.md                           : 매칭률 및 시별 요약 리포트

실행 예시:
  python preprocessing/build_population_admdong.py \
    --pop-202412 path/to/20241231.csv \
    --pop-202510 path/to/20251031.csv \
    --boundary-dir boundary_deliverables \
    --out data/processed/population
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict

# 2025년 행정동 개편 3개 동(20251031 기준) -> 카드 데이터 기준 2024.04 코드 매핑
# (안양 박달1동->박달동, 박달2동->호현동, 용인 유림동->유림1동+유림2동 합산)
REMAP_2025_TO_2024_BY_NAME = {
    ("안양시 만안구", "박달동"): "41171621",
    ("안양시 만안구", "호현동"): "41171630",
    ("용인시 처인구", "유림1동"): "41461530",
    ("용인시 처인구", "유림2동"): "41461530",
}

AGE_BUCKETS = [
    ("age_00s", 0, 9),
    ("age_10s", 10, 19),
    ("age_20s", 20, 29),
    ("age_30s", 30, 39),
    ("age_40s", 40, 49),
    ("age_50s", 50, 59),
    ("age_60s", 60, 69),
    ("age_70plus", 70, 200),
]


def parse_age_col(col_name):
    """'0세남자', '만0세남자', '110세이상 여자' 등에서 (나이 int, 성별 'M'|'F') 추출."""
    m = re.search(r"(\d+)세.*?(남자|여자)", col_name)
    if not m:
        return None
    age = int(m.group(1))
    sex = "M" if m.group(2) == "남자" else "F"
    return age, sex


def process_pop_csv(csv_path, valid_271, ref_ym):
    # 인코딩 판별 (줄 단위)
    with open(csv_path, "rb") as fb:
        sample = b"".join(fb.readline() for _ in range(10))
    try:
        sample.decode("utf-8-sig")
        enc = "utf-8-sig"
    except UnicodeDecodeError:
        enc = "cp949"

    # admi_cty_no -> accumulator dict
    agg = defaultdict(lambda: {
        "pop_total": 0, "pop_male": 0, "pop_female": 0,
        "age_00s": 0, "age_10s": 0, "age_20s": 0, "age_30s": 0,
        "age_40s": 0, "age_50s": 0, "age_60s": 0, "age_70plus": 0,
        "age_weighted_sum": 0.0,
        "source_dongs": [],
    })

    with open(csv_path, encoding=enc, newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        age_col_map = []
        for idx, cname in enumerate(hdr):
            parsed = parse_age_col(cname)
            if parsed is not None:
                age, _ = parsed
                bname = next(b for b, lo, hi in AGE_BUCKETS if lo <= age <= hi)
                age_col_map.append((idx, age, bname))

        for row in r:
            if len(row) < 8 or row[2] != "경기도":
                continue
            code8 = row[0][:8]
            sgg_nm = row[3].strip()
            dong_nm = row[4].strip()

            target_code = None
            if code8 in valid_271:
                target_code = code8
            elif (sgg_nm, dong_nm) in REMAP_2025_TO_2024_BY_NAME:
                target_code = REMAP_2025_TO_2024_BY_NAME[(sgg_nm, dong_nm)]
            if target_code is None:
                continue

            acc = agg[target_code]
            acc["pop_total"] += int(row[5])
            acc["pop_male"] += int(row[6])
            acc["pop_female"] += int(row[7])
            acc["source_dongs"].append(f"{dong_nm}({code8})")
            for idx, age, bname in age_col_map:
                v = int(row[idx])
                acc[bname] += v
                acc["age_weighted_sum"] += v * age

    out_rows = []
    for code in sorted(valid_271.keys()):
        dm = valid_271[code]
        acc = agg[code]
        tot = acc["pop_total"]
        assert tot > 0, f"Missing population for {code} ({dm['full_nm']}) in {ref_ym}"
        pop_2030 = acc["age_20s"] + acc["age_30s"]
        pop_60p = acc["age_60s"] + acc["age_70plus"]
        out_rows.append({
            "ref_ym": ref_ym,
            "admi_cty_no": code,
            "city_nm": dm["city_nm"],
            "sgg_nm": dm["sgg_nm"],
            "dong_nm": dm["dong_nm"],
            "dataset_group": dm["dataset_group"],
            "pop_total": tot,
            "pop_male": acc["pop_male"],
            "pop_female": acc["pop_female"],
            "male_ratio": round(acc["pop_male"] / tot, 4),
            "age_00s": acc["age_00s"],
            "age_10s": acc["age_10s"],
            "age_20s": acc["age_20s"],
            "age_30s": acc["age_30s"],
            "age_40s": acc["age_40s"],
            "age_50s": acc["age_50s"],
            "age_60s": acc["age_60s"],
            "age_70plus": acc["age_70plus"],
            "ratio_00_10s": round((acc["age_00s"] + acc["age_10s"]) / tot, 4),
            "ratio_2030": round(pop_2030 / tot, 4),
            "ratio_4050": round((acc["age_40s"] + acc["age_50s"]) / tot, 4),
            "ratio_60plus": round(pop_60p / tot, 4),
            "mean_age": round(acc["age_weighted_sum"] / tot, 2),
            "source_dongs": ";".join(acc["source_dongs"]),
        })
    return out_rows


def main():
    parser = argparse.ArgumentParser(description="10개 시 271개 행정동 주민등록인구·연령 구조 정제")
    parser.add_argument("--pop-202412", required=True, help="20241231.csv 경로")
    parser.add_argument("--pop-202510", required=True, help="20251031.csv 경로")
    parser.add_argument("--boundary-dir", required=True, help="admdong_12cities_master.json 폴더")
    parser.add_argument("--out", required=True, help="출력 폴더")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.boundary_dir, "admdong_12cities_master.json"), encoding="utf-8") as f:
        dm_all = json.load(f)
    valid_271 = {d["admi_cty_no"]: d for d in dm_all if d["dataset_group"] != "partial_25"}
    assert len(valid_271) == 271

    for ref_ym, p in [("2024-12", args.pop_202412), ("2025-10", args.pop_202510)]:
        rows = process_pop_csv(p, valid_271, ref_ym)
        out_p = os.path.join(args.out, f"pop_admdong_age_10cities_{ref_ym.replace('-', '')}.csv")
        with open(out_p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        tot_pop = sum(r["pop_total"] for r in rows)
        print(f"Saved {os.path.basename(out_p)}: {len(rows)}/271 dongs, total_pop={tot_pop:,}")


if __name__ == "__main__":
    main()
