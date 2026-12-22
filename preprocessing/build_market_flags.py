"""
전국전통시장표준데이터 -> 10개 시 전통시장의 행정동 매핑 + 축제 회차별 시장 표시
- 출처: 공공데이터포털 전국전통시장표준데이터 (소상공인시장진흥공단, https://www.data.go.kr/data/15012894/standard.do)
- 외부 라이브러리 없이 표준 Python만으로 동작 (행정동 판정은 map_festival_to_dongs.py 재사용)
- 처리 규칙:
  1) 주소가 '경기도 OO시'인 10개 시(수원·광명·시흥·안산·안양·용인·포천·하남·화성·부천) 시장만 선택
  2) 시장 좌표가 들어가는 행정동의 admi_cty_no 부여. 경계 밖에 찍힌 점은 1km 안 가장 가까운 동으로 붙이고
     boundary_gap_m에 거리 기록 (1km 안에 동이 없으면 빈칸)
  3) 271개 동별 시장 수 · 점포 합 · 인접 동 시장 수 집계
  4) 축제 회차별 개최 동 / 500m 동 / 인접 동 시장 수, 1km 안 시장 수, 가장 가까운 시장과 거리 계산
     (동 목록은 master_festivals.csv의 poly_* 열 사용)

실행 예시:
  python preprocessing/build_market_flags.py \
    --market path/to/전국전통시장표준데이터.csv \
    --boundary-dir data/external/boundary \
    --festivals path/to/master_festivals.csv \
    --out data/processed/market
"""

import argparse
import csv
import math
import os
import re

from map_festival_to_dongs import FestivalDongMapper

TARGET_10 = ["수원시", "광명시", "시흥시", "안산시", "안양시", "용인시", "포천시", "하남시", "화성시", "부천시"]
MAX_GAP_M = 1000.0
NEAR_M = 1000.0

MARKET_COLS = [
    "boundary_gap_m", "market_name", "market_type", "open_cycle", "addr_road", "addr_jibun", "addr_city",
    "lat", "lon", "store_cnt", "items", "open_year", "toilet", "parking",
    "admi_cty_no", "city_nm", "sgg_nm", "dong_nm", "data_date", "city_match",
]
DONG_COLS = [
    "admi_cty_no", "city_nm", "sgg_nm", "dong_nm",
    "market_cnt", "market_store_sum", "market_names", "has_market", "market_cnt_neighbors",
]
FESTIVAL_COLS = [
    "event_id", "city", "name", "year",
    "market_cnt_main_dong", "market_cnt_500m_dongs", "market_cnt_neighbor_dongs", "has_market_500m_dongs",
    "market_cnt_within_1km", "nearest_market", "nearest_market_dist_m",
]


def read_csv(path):
    """공공데이터포털 파일은 CP949, 팀 파일은 UTF-8이라 둘 다 읽는다."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"인코딩을 알 수 없습니다: {path}")


def write_csv(path, cols, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {path} ({len(rows):,}행)")


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def split_codes(v):
    """'41111560;41111570' -> ['41111560', '41111570'] ('41111560.0' 형태도 처리)"""
    return [str(int(float(x))) for x in (v or "").split(";") if x.strip() and x != "nan"]


def haversine_m(lat1, lon1, lat2, lon2):
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000.0 * math.asin(math.sqrt(a))


def build_markets(raw_rows, mapper):
    markets = []
    for r in raw_rows:
        m = re.search(r"경기도\s+(\S+시)", r["소재지도로명주소"] or r["소재지지번주소"] or "")
        if not m or m.group(1) not in TARGET_10:
            continue
        lat, lon = to_float(r["위도"]), to_float(r["경도"])
        near = []
        if lat is not None and lon is not None:
            near = mapper.map_point(lat, lon, radius_m=MAX_GAP_M)["matched_dongs"]  # 가까운 순
        dong = near[0] if near else {}
        markets.append({
            "boundary_gap_m": dong.get("distance_m"),
            "market_name": r["시장명"], "market_type": r["시장유형"], "open_cycle": r["시장개설주기"],
            "addr_road": r["소재지도로명주소"], "addr_jibun": r["소재지지번주소"], "addr_city": m.group(1),
            "lat": lat, "lon": lon, "store_cnt": r["점포수"], "items": r["취급품목"],
            "open_year": r["개설연도"], "toilet": r["공중화장실보유여부"], "parking": r["주차장보유여부"],
            "admi_cty_no": dong.get("admi_cty_no"), "city_nm": dong.get("city_nm"),
            "sgg_nm": dong.get("sgg_nm"), "dong_nm": dong.get("dong_nm"),
            "data_date": r["데이터기준일자"],
            "city_match": int(dong.get("city_nm") == m.group(1)),
        })
    return markets


def build_dongs(markets, mapper):
    by_dong = {}
    for m in markets:
        if m["admi_cty_no"]:
            by_dong.setdefault(m["admi_cty_no"], []).append(m)
    cnt = {code: len(ms) for code, ms in by_dong.items()}

    dongs = []
    for ft in mapper.features:
        p = ft["properties"]
        code = p["admi_cty_no"]
        ms = by_dong.get(code, [])
        neighbors = mapper.neighbors.get(code, {}).get("all_12cities", [])
        dongs.append({
            "admi_cty_no": code, "city_nm": p["city_nm"], "sgg_nm": p["sgg_nm"], "dong_nm": p["dong_nm"],
            "market_cnt": len(ms),
            "market_store_sum": int(sum(to_float(m["store_cnt"]) or 0 for m in ms)),
            "market_names": ";".join(m["market_name"] for m in ms),
            "has_market": int(bool(ms)),
            "market_cnt_neighbors": sum(cnt.get(n["admi_cty_no"], 0) for n in neighbors),
        })
    return dongs, cnt


def build_festivals(fest_rows, markets, cnt):
    located = [m for m in markets if m["admi_cty_no"]]
    out = []
    for r in fest_rows:
        in_500m = sum(cnt.get(c, 0) for c in split_codes(r["poly_dongs_500m"]))
        lat, lon = to_float(r["lat"]), to_float(r["lon"])
        dist = []
        if lat is not None and lon is not None:
            dist = sorted((haversine_m(lat, lon, m["lat"], m["lon"]), m["market_name"]) for m in located)
        out.append({
            "event_id": r["event_id"], "city": r["city"], "name": r["name"], "year": r["year"],
            "market_cnt_main_dong": sum(cnt.get(c, 0) for c in split_codes(r["poly_main_dong"])),
            "market_cnt_500m_dongs": in_500m,
            "market_cnt_neighbor_dongs": sum(cnt.get(c, 0) for c in split_codes(r["poly_neighbor_all_12cities"])),
            "has_market_500m_dongs": int(in_500m > 0),
            "market_cnt_within_1km": sum(d <= NEAR_M for d, _ in dist),
            "nearest_market": dist[0][1] if dist else None,
            "nearest_market_dist_m": round(dist[0][0]) if dist else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser(description="전통시장 행정동 매핑 및 축제 회차별 시장 표시")
    ap.add_argument("--market", required=True, help="전국전통시장표준데이터 CSV")
    ap.add_argument("--boundary-dir", required=True, help="build_admdong_boundaries.py 출력 폴더")
    ap.add_argument("--festivals", required=True, help="통합 마스터의 master_festivals.csv")
    ap.add_argument("--out", required=True, help="출력 폴더")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mapper = FestivalDongMapper(
        boundary_dir=args.boundary_dir,
        geojson_path=os.path.join(args.boundary_dir, "gyeonggi_10cities_full.geojson"),
    )
    markets = build_markets(read_csv(args.market), mapper)
    dongs, cnt = build_dongs(markets, mapper)
    festivals = build_festivals(read_csv(args.festivals), markets, cnt)

    write_csv(os.path.join(args.out, "traditional_markets_10cities.csv"), MARKET_COLS, markets)
    write_csv(os.path.join(args.out, "market_by_dong.csv"), DONG_COLS, dongs)
    write_csv(os.path.join(args.out, "festival_market_flags.csv"), FESTIVAL_COLS, festivals)

    print(f"시장 {len(markets)}곳 | 행정동 매핑 {sum(bool(m['admi_cty_no']) for m in markets)}곳 | "
          f"주소 시 = 경계 시 {sum(m['city_match'] for m in markets)}곳")
    print(f"시장 있는 동 {sum(d['has_market'] for d in dongs)}/{len(dongs)}")
    print(f"축제 {len(festivals)}회차 | 500m 동에 시장 {sum(f['has_market_500m_dongs'] for f in festivals)}회차 | "
          f"1km 안 시장 {sum(f['market_cnt_within_1km'] > 0 for f in festivals)}회차")


if __name__ == "__main__":
    main()
