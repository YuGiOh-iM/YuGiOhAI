"""
축제 좌표(위도, 경도) -> 500m 반경 내 행정동 및 인접 동 자동 매핑 유틸리티
- 기준 경계: admdongkor ver20240401 (12개 시 292개 동 100% 매칭)
- 외부 GIS 라이브러리 없이 표준 Python만으로 동작 (포인트-인-폴리곤 + 정확한 폴리곤 경계 거리 계산)

사용 예시:
  1) 단일 좌표 테스트:
     python preprocessing/map_festival_to_dongs.py --boundary-dir data/boundary --lat 37.2820 --lon 127.0148 --radius 500

  2) 축제 CSV 일괄 매핑 (컬럼: lat, lon 필수):
     python preprocessing/map_festival_to_dongs.py --boundary-dir data/boundary --input festivals.csv --output festivals_mapped.csv --radius 500
"""

import argparse
import csv
import json
import math
import os

LAT_TO_M = 111000.0
LON_TO_M = 111000.0 * math.cos(math.radians(37.4))


def point_in_ring(px, py, ring):
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def point_in_geom(px, py, geom):
    if geom["type"] == "Polygon":
        if not point_in_ring(px, py, geom["coordinates"][0]):
            return False
        for hole in geom["coordinates"][1:]:
            if point_in_ring(px, py, hole):
                return False
        return True
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            if point_in_ring(px, py, poly[0]):
                if not any(point_in_ring(px, py, h) for h in poly[1:]):
                    return True
        return False
    return False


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


def min_dist_to_geom_m(px, py, geom):
    if point_in_geom(px, py, geom):
        return 0.0
    best = 1e12
    rings = [geom["coordinates"][0]] if geom["type"] == "Polygon" else [p[0] for p in geom["coordinates"]]
    for ring in rings:
        for i in range(len(ring) - 1):
            d = pt_seg_dist_m(px, py, ring[i][0], ring[i][1], ring[i + 1][0], ring[i + 1][1])
            if d < best:
                best = d
    return best


class FestivalDongMapper:
    def __init__(self, boundary_dir=None, geojson_path=None, neighbors_path=None):
        base_dir = boundary_dir or os.path.dirname(os.path.abspath(__file__))
        if geojson_path is None:
            geojson_path = os.path.join(base_dir, "gyeonggi_12cities_full.geojson")
        if neighbors_path is None:
            neighbors_path = os.path.join(base_dir, "admdong_neighbors.json")

        with open(geojson_path, encoding="utf-8") as f:
            self.features = json.load(f)["features"]
        with open(neighbors_path, encoding="utf-8") as f:
            self.neighbors = json.load(f)

        self.items = []
        for ft in self.features:
            pr = ft["properties"]
            bbox = (pr["bbox_min_lon"], pr["bbox_min_lat"], pr["bbox_max_lon"], pr["bbox_max_lat"])
            self.items.append((pr, bbox, ft["geometry"]))

    def map_point(self, lat, lon, radius_m=500.0):
        pad_lat = (radius_m / LAT_TO_M) + 0.002
        pad_lon = (radius_m / LON_TO_M) + 0.002

        matched = []
        for pr, bbox, geom in self.items:
            if not (bbox[0] - pad_lon <= lon <= bbox[2] + pad_lon and bbox[1] - pad_lat <= lat <= bbox[3] + pad_lat):
                continue
            d = min_dist_to_geom_m(lon, lat, geom)
            if d <= radius_m:
                matched.append({
                    "admi_cty_no": pr["admi_cty_no"],
                    "city_nm": pr["city_nm"],
                    "sgg_nm": pr["sgg_nm"],
                    "dong_nm": pr["dong_nm"],
                    "full_nm": pr["full_nm"],
                    "dataset_group": pr["dataset_group"],
                    "distance_m": round(d, 1),
                    "is_containing": d == 0.0,
                })

        matched.sort(key=lambda x: (x["distance_m"], x["admi_cty_no"]))
        matched_codes = {m["admi_cty_no"] for m in matched}

        same_city_nb = {}
        all_nb = {}
        for code in matched_codes:
            nb_info = self.neighbors.get(code, {})
            for nb in nb_info.get("same_city", []):
                if nb["admi_cty_no"] not in matched_codes:
                    same_city_nb[nb["admi_cty_no"]] = nb["dong_nm"]
            for nb in nb_info.get("all_12cities", []):
                if nb["admi_cty_no"] not in matched_codes:
                    all_nb[nb["admi_cty_no"]] = f"{nb['city_nm']} {nb['dong_nm']}"

        return {
            "lat": lat,
            "lon": lon,
            "radius_m": radius_m,
            "matched_dongs": matched,
            "neighbor_dongs_same_city": [
                {"admi_cty_no": k, "dong_nm": v} for k, v in sorted(same_city_nb.items())
            ],
            "neighbor_dongs_all_12cities": [
                {"admi_cty_no": k, "label": v} for k, v in sorted(all_nb.items())
            ],
        }


def main():
    parser = argparse.ArgumentParser(description="축제 좌표 -> 500m 반경 행정동 자동 매핑")
    parser.add_argument("--boundary-dir", type=str, required=True, help="경계 파일(gyeonggi_12cities_full.geojson, admdong_neighbors.json) 폴더")
    parser.add_argument("--lat", type=float, help="단일 테스트 위도")
    parser.add_argument("--lon", type=float, help="단일 테스트 경도")
    parser.add_argument("--radius", type=float, default=500.0, help="반경(미터, 기본 500m)")
    parser.add_argument("--input", type=str, help="입력 축제 CSV 경로 (lat, lon 컬럼 포함)")
    parser.add_argument("--output", type=str, help="출력 매핑 CSV 경로")
    args = parser.parse_args()

    mapper = FestivalDongMapper(boundary_dir=args.boundary_dir)

    if args.lat is not None and args.lon is not None:
        res = mapper.map_point(args.lat, args.lon, args.radius)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.input and args.output:
        with open(args.input, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        out_rows = []
        for r in rows:
            lat = float(r["lat"])
            lon = float(r["lon"])
            res = mapper.map_point(lat, lon, args.radius)
            r["matched_dong_codes"] = "|".join(m["admi_cty_no"] for m in res["matched_dongs"])
            r["matched_dong_names"] = "|".join(f"{m['dong_nm']}({m['distance_m']}m)" for m in res["matched_dongs"])
            r["primary_dong_code"] = res["matched_dongs"][0]["admi_cty_no"] if res["matched_dongs"] else ""
            r["primary_dong_name"] = res["matched_dongs"][0]["full_nm"] if res["matched_dongs"] else ""
            r["neighbor_same_city_codes"] = "|".join(n["admi_cty_no"] for n in res["neighbor_dongs_same_city"])
            out_rows.append(r)
        with open(args.output, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"Mapped {len(out_rows)} festivals -> {args.output}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
