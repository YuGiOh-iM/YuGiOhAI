"""
경기도 12개 시(메인 9개 시 + 부천 · 과천 · 이천) 292개 행정동 경계 · 인접 동 · FE 경량 GeoJSON 생성 스크립트
- 기준 경계: vuski/admdongkor HangJeongDong_ver20240401.geojson
  (카드 원천 46개월 전 기간과 292/292개 동 100% 일치 — ver20251001 미매칭 3개 동[안양 박달1·2동, 용인 유림동] 및 부천 3개 구 37개 동 포함)
- 외부 GIS 라이브러리 없이 표준 Python만으로 동작

출력 파일 (--out 폴더, 커밋 금지):
  1) admdong_12cities_master.csv / .json : 292개 동 코드 · 명칭 · 중심좌표 · bbox · 인접 동 마스터
  2) admdong_neighbors.json              : 폴리곤 경계 접합 기반 인접 동 사전 (same_city / all_12cities)
  3) gyeonggi_10cities_full.geojson / 12cities_full.geojson : 500m 공간연산용 원본 정밀 GeoJSON
  4) gyeonggi_10cities_fe.geojson / 12cities_fe.geojson     : FE 지도용 경량 GeoJSON (Douglas-Peucker 단순화)

실행 예시:
  # 1) admdongkor에서 자동 다운로드 후 생성
  python preprocessing/build_admdong_boundaries.py --out data/external/boundary

  # 2) 이미 내려받은 ver20240401 GeoJSON 사용
  python preprocessing/build_admdong_boundaries.py --geojson path/to/HangJeongDong_ver20240401.geojson --out data/external/boundary
"""

import argparse
import csv
import json
import math
import os
import urllib.request
from collections import defaultdict

ADMDONGKOR_URL = (
    "https://raw.githubusercontent.com/vuski/admdongkor/master/"
    "ver20240401/HangJeongDong_ver20240401.geojson"
)

# 카드 데이터 12개 시의 5자리 시군구 코드(cty_rgn_no) -> (시 이름, 데이터 그룹, 시작월, 종료월, 월수)
TARGET_SGG_META = {
    # 메인 9개 시 (2022.01 ~ 2025.10, 46개월)
    "41111": ("수원시", "main_9cities", "202201", "202510", 46),
    "41113": ("수원시", "main_9cities", "202201", "202510", 46),
    "41115": ("수원시", "main_9cities", "202201", "202510", 46),
    "41117": ("수원시", "main_9cities", "202201", "202510", 46),
    "41171": ("안양시", "main_9cities", "202201", "202510", 46),
    "41173": ("안양시", "main_9cities", "202201", "202510", 46),
    "41210": ("광명시", "main_9cities", "202201", "202510", 46),
    "41271": ("안산시", "main_9cities", "202201", "202510", 46),
    "41273": ("안산시", "main_9cities", "202201", "202510", 46),
    "41390": ("시흥시", "main_9cities", "202201", "202510", 46),
    "41450": ("하남시", "main_9cities", "202201", "202510", 46),
    "41461": ("용인시", "main_9cities", "202201", "202510", 46),
    "41463": ("용인시", "main_9cities", "202201", "202510", 46),
    "41465": ("용인시", "main_9cities", "202201", "202510", 46),
    "41590": ("화성시", "main_9cities", "202201", "202510", 46),
    "41650": ("포천시", "main_9cities", "202201", "202510", 46),
    # 부천시 (2022.01 ~ 2024.12, 36개월 — 2024년 3개 구 코드로 전 기간 통일)
    "41192": ("부천시", "bucheon_22_24", "202201", "202412", 36),
    "41194": ("부천시", "bucheon_22_24", "202201", "202412", 36),
    "41196": ("부천시", "bucheon_22_24", "202201", "202412", 36),
    # 과천 · 이천 (2025.01 ~ 2025.10, 10개월)
    "41290": ("과천시", "partial_25", "202501", "202510", 10),
    "41500": ("이천시", "partial_25", "202501", "202510", 10),
}

LAT_TO_M = 111000.0
LON_TO_M = 111000.0 * math.cos(math.radians(37.4))


def get_outer_rings(geom):
    if geom["type"] == "Polygon":
        return [geom["coordinates"][0]]
    if geom["type"] == "MultiPolygon":
        return [poly[0] for poly in geom["coordinates"]]
    return []


def ring_centroid_area(ring):
    area = cx = cy = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = ring[i][0], ring[i][1]
        x1, y1 = ring[i + 1][0], ring[i + 1][1]
        cross = x0 * y1 - x1 * y0
        area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(area) < 1e-12:
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        return sum(xs) / len(xs), sum(ys) / len(ys), 0.0
    area *= 0.5
    return cx / (6.0 * area), cy / (6.0 * area), abs(area)


def geom_centroid_and_bbox(geom):
    rings = get_outer_rings(geom)
    min_x = min_y = 1e9
    max_x = max_y = -1e9
    total_a = wx = wy = 0.0
    for r in rings:
        for p in r:
            if p[0] < min_x: min_x = p[0]
            if p[0] > max_x: max_x = p[0]
            if p[1] < min_y: min_y = p[1]
            if p[1] > max_y: max_y = p[1]
        cx, cy, a = ring_centroid_area(r)
        wx += cx * a
        wy += cy * a
        total_a += a
    if total_a > 0:
        lon, lat = wx / total_a, wy / total_a
    else:
        lon, lat = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0
    return lat, lon, (min_x, min_y, max_x, max_y)


def bbox_overlap(b1, b2, pad=0.0005):
    return not (b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or b1[3] + pad < b2[1] or b2[3] + pad < b1[1])


def pt_seg_dist_m(px, py, ax, ay, bx, by):
    dx = (bx - ax) * LON_TO_M
    dy = (by - ay) * LAT_TO_M
    pxm = (px - ax) * LON_TO_M
    pym = (py - ay) * LAT_TO_M
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(pxm, pym)
    t = max(0.0, min(1.0, (pxm * dx + pym * dy) / l2))
    return math.hypot(pxm - t * dx, pym - t * dy)


def perp_dist(pt, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx == 0 and dy == 0:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def dp_simplify(pts, eps):
    if len(pts) <= 4:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        s, e = stack.pop()
        max_d, idx = -1.0, -1
        for i in range(s + 1, e):
            d = perp_dist(pts[i], pts[s], pts[e])
            if d > max_d:
                max_d, idx = d, i
        if max_d > eps and idx != -1:
            keep[idx] = True
            stack.append((s, idx))
            stack.append((idx, e))
    res = [pts[i] for i in range(len(pts)) if keep[i]]
    return res if len(res) >= 4 else pts[:4]


def simplify_geom(geom, eps=0.00015, ndigits=5):
    def simp_ring(ring):
        r = [[round(p[0], ndigits), round(p[1], ndigits)] for p in dp_simplify(ring, eps)]
        if r[0] != r[-1]:
            r.append(r[0])
        return r

    if geom["type"] == "Polygon":
        return {"type": "Polygon", "coordinates": [simp_ring(r) for r in geom["coordinates"]]}
    if geom["type"] == "MultiPolygon":
        return {"type": "MultiPolygon", "coordinates": [[simp_ring(r) for r in poly] for poly in geom["coordinates"]]}
    return geom


def load_source_geojson(geojson_path):
    if geojson_path:
        with open(geojson_path, encoding="utf-8") as f:
            return json.load(f)
    print(f"Downloading {ADMDONGKOR_URL} ...")
    req = urllib.request.Request(ADMDONGKOR_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build(out_dir, geojson_path=None):
    os.makedirs(out_dir, exist_ok=True)
    raw_geo = load_source_geojson(geojson_path)

    features_12 = []
    meta_by_code = {}
    rings_by_code = {}
    bbox_by_code = {}

    for ft in raw_geo["features"]:
        props = ft["properties"]
        adm_cd2 = str(props.get("adm_cd2", ""))
        if len(adm_cd2) < 8:
            continue
        sgg = adm_cd2[:5]
        if sgg not in TARGET_SGG_META:
            continue

        code8 = adm_cd2[:8]
        city_nm, grp, first_ym, last_ym, months_cnt = TARGET_SGG_META[sgg]
        adm_nm = props.get("adm_nm", "")
        dong_nm = adm_nm.split()[-1] if adm_nm else ""
        sgg_nm = props.get("sggnm", "")
        lat, lon, bbox = geom_centroid_and_bbox(ft["geometry"])

        info = {
            "admi_cty_no": code8,
            "adm_cd2": adm_cd2,
            "cty_rgn_no": sgg,
            "city_nm": city_nm,
            "sgg_nm": sgg_nm,
            "dong_nm": dong_nm,
            "full_nm": adm_nm,
            "dataset_group": grp,
            "months_cnt": months_cnt,
            "first_ym": first_ym,
            "last_ym": last_ym,
            "centroid_lat": round(lat, 6),
            "centroid_lon": round(lon, 6),
            "bbox_min_lon": round(bbox[0], 6),
            "bbox_min_lat": round(bbox[1], 6),
            "bbox_max_lon": round(bbox[2], 6),
            "bbox_max_lat": round(bbox[3], 6),
        }
        meta_by_code[code8] = info
        rings_by_code[code8] = get_outer_rings(ft["geometry"])
        bbox_by_code[code8] = bbox
        features_12.append({"type": "Feature", "properties": dict(info), "geometry": ft["geometry"]})

    assert len(features_12) == 292, f"Expected 292 dongs across 12 cities, got {len(features_12)}"
    print(f"Extracted {len(features_12)}/292 dongs from ver20240401")

    # 폴리곤 경계 접합 기반 인접 동 계산
    codes = sorted(meta_by_code.keys())
    vsets = {
        c: {(round(p[0], 5), round(p[1], 5)) for r in rings_by_code[c] for p in r}
        for c in codes
    }
    adj_all = defaultdict(set)
    adj_same = defaultdict(set)

    for i in range(len(codes)):
        c1, b1, v1 = codes[i], bbox_by_code[codes[i]], vsets[codes[i]]
        for j in range(i + 1, len(codes)):
            c2 = codes[j]
            b2 = bbox_by_code[c2]
            if not bbox_overlap(b1, b2):
                continue
            if v1 & vsets[c2]:
                is_adj = True
            else:
                is_adj = False
                pts1 = [
                    p for r in rings_by_code[c1] for p in r
                    if b2[0] - 0.0005 <= p[0] <= b2[2] + 0.0005 and b2[1] - 0.0005 <= p[1] <= b2[3] + 0.0005
                ]
                segs2 = []
                for r in rings_by_code[c2]:
                    for k in range(len(r) - 1):
                        p0, p1 = r[k], r[k + 1]
                        if (max(p0[0], p1[0]) >= b1[0] - 0.0005 and min(p0[0], p1[0]) <= b1[2] + 0.0005 and
                            max(p0[1], p1[1]) >= b1[1] - 0.0005 and min(p0[1], p1[1]) <= b1[3] + 0.0005):
                            segs2.append((p0[0], p0[1], p1[0], p1[1]))
                for px, py in pts1:
                    if any(pt_seg_dist_m(px, py, ax, ay, bx, by) <= 30.0 for ax, ay, bx, by in segs2):
                        is_adj = True
                        break
            if is_adj:
                adj_all[c1].add(c2)
                adj_all[c2].add(c1)
                if meta_by_code[c1]["city_nm"] == meta_by_code[c2]["city_nm"]:
                    adj_same[c1].add(c2)
                    adj_same[c2].add(c1)

    # 1. 마스터 CSV / JSON
    master_rows = []
    for c in codes:
        row = dict(meta_by_code[c])
        row["neighbor_same_city_cnt"] = len(adj_same[c])
        row["neighbor_all_cnt"] = len(adj_all[c])
        row["neighbors_same_city"] = "|".join(sorted(adj_same[c]))
        row["neighbors_all"] = "|".join(sorted(adj_all[c]))
        master_rows.append(row)

    with open(os.path.join(out_dir, "admdong_12cities_master.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(master_rows[0].keys()))
        w.writeheader()
        w.writerows(master_rows)
    with open(os.path.join(out_dir, "admdong_12cities_master.json"), "w", encoding="utf-8") as f:
        json.dump(master_rows, f, ensure_ascii=False, indent=2)

    # 2. 인접 동 사전 JSON
    neighbors_obj = {
        c: {
            "city_nm": meta_by_code[c]["city_nm"],
            "dong_nm": meta_by_code[c]["dong_nm"],
            "full_nm": meta_by_code[c]["full_nm"],
            "same_city": [{"admi_cty_no": nb, "dong_nm": meta_by_code[nb]["dong_nm"]} for nb in sorted(adj_same[c])],
            "all_12cities": [
                {"admi_cty_no": nb, "city_nm": meta_by_code[nb]["city_nm"], "dong_nm": meta_by_code[nb]["dong_nm"]}
                for nb in sorted(adj_all[c])
            ],
        }
        for c in codes
    }
    with open(os.path.join(out_dir, "admdong_neighbors.json"), "w", encoding="utf-8") as f:
        json.dump(neighbors_obj, f, ensure_ascii=False, indent=2)

    # 3. 정밀 / FE 경량 GeoJSON (10개 시 271동 & 12개 시 292동)
    features_10 = [ft for ft in features_12 if ft["properties"]["dataset_group"] in ("main_9cities", "bucheon_22_24")]
    for fname, feats in [("gyeonggi_12cities_full.geojson", features_12), ("gyeonggi_10cities_full.geojson", features_10)]:
        p = os.path.join(out_dir, fname)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f, ensure_ascii=False)
        print(f"Saved {fname}: {len(feats)} features ({os.path.getsize(p) / 1024:.1f} KB)")

    for fname, feats in [("gyeonggi_12cities_fe.geojson", features_12), ("gyeonggi_10cities_fe.geojson", features_10)]:
        slim = [
            {
                "type": "Feature",
                "properties": {
                    k: ft["properties"][k]
                    for k in ("admi_cty_no", "city_nm", "sgg_nm", "dong_nm", "full_nm", "dataset_group", "centroid_lat", "centroid_lon")
                },
                "geometry": simplify_geom(ft["geometry"], eps=0.00015, ndigits=5),
            }
            for ft in feats
        ]
        p = os.path.join(out_dir, fname)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": slim}, f, ensure_ascii=False, separators=(",", ":"))
        print(f"Saved {fname}: {len(slim)} features ({os.path.getsize(p) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="경기도 12개 시 행정동 경계 · 인접 동 · FE 경량 GeoJSON 생성")
    parser.add_argument("--out", required=True, help="출력 폴더 경로")
    parser.add_argument("--geojson", default=None, help="로컬 HangJeongDong_ver20240401.geojson 경로 (미지정 시 자동 다운로드)")
    args = parser.parse_args()
    build(args.out, args.geojson)


if __name__ == "__main__":
    main()
