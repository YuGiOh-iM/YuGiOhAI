"""
기상청 API허브에서 경기도 12개 시의 일별 날씨(2022-01-01 ~ 2025-10-31)를 받아 CSV로 저장한다.
- 수원 · 이천: ASOS 일자료 기간조회 (kma_sfcdd3.php), 연 단위 호출
- 나머지 10곳: AWS 일별방재기상관측자료 (getDailyAwsData), 지점 x 월 단위 호출
- 출력: weather_daily.csv, weather_missing.csv, weather_stations.csv

실행 예시:
  python preprocessing/fetch_weather.py --out data/external/weather
"""

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from kma_api import fetch

START, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-10-31")
VALUES = ["ta_avg", "ta_max", "ta_min", "rn_day"]

# 시: (지점번호, 종류, 위치, 경도, 위도) — 지점정보 API(stn_inf.php)로 확인
STATIONS = {
    "수원": (119, "ASOS", "경기도 수원시 권선구 고색동", 126.98300, 37.25746),
    "광명": (437, "AWS", "경기도 광명시 철산동", 126.86531, 37.47867),
    "시흥": (565, "AWS", "경기도 시흥시 장곡동", 126.77795, 37.39154),
    "안산": (545, "AWS", "경기도 안산시 상록구 사동", 126.83848, 37.28103),
    "안양": (434, "AWS", "경기도 안양시 동안구", 126.95685, 37.39436),
    "용인": (549, "AWS", "경기도 용인시 처인구 포곡읍 둔전리", 127.22178, 37.27011),
    "포천": (504, "AWS", "경기도 포천시 자작동", 127.18073, 37.87035),
    "하남": (444, "AWS", "경기도 하남시 신장동", 127.21367, 37.53794),
    "화성": (571, "AWS", "경기도 화성시 남양읍 신남리", 126.82094, 37.19525),
    "부천": (433, "AWS", "경기도 부천시 원미구 중동", 126.76359, 37.50060),
    "과천": (590, "AWS", "경기도 과천시 과천동", 127.00249, 37.44028),
    "이천": (203, "ASOS", "경기도 이천시 부발읍 신하리", 127.48421, 37.26399),
}


def num(v):
    try:
        return float(str(v).strip())
    except ValueError:
        return None


def asos_temp(v):
    # 정확히 -9.0이면 값 없음. 영하 9도 미만 실측값은 그대로 둔다
    return None if v in (-9.0, -99.0) else v


def fetch_asos(city, stn, cache_dir):
    rows = []
    for y in range(START.year, END.year + 1):
        t1 = max(START, pd.Timestamp(f"{y}-01-01")).strftime("%Y%m%d")
        t2 = min(END, pd.Timestamp(f"{y}-12-31")).strftime("%Y%m%d")
        text = fetch("typ01/url/kma_sfcdd3.php", dict(tm1=t1, tm2=t2, stn=stn, help=0),
                     cache_dir / f"asos_{stn}_{y}.txt")
        for line in text.splitlines():
            p = line.split()
            if len(p) < 39 or not p[0].isdigit():
                continue
            # 1부터 센 필드 번호: 11 평균기온, 12 최고, 14 최저, 39 일강수량
            ta, tx, tn, rn = (num(p[i - 1]) for i in (11, 12, 14, 39))
            rows.append(dict(date=pd.Timestamp(p[0]), city=city,
                             ta_avg=asos_temp(ta), ta_max=asos_temp(tx), ta_min=asos_temp(tn),
                             rn_day=0.0 if rn in (-9.0, -99.0) else rn))  # 강수의 -9.0은 비 안 옴
    return rows


def aws_value(info, key):
    # AWS: 'x' = 결측. 'null'은 강수에서만 비 안 옴(0)이고 기온에서는 결측
    v = str(info.get(key, "x")).strip()
    if v == "null" and key == "rn_day":
        return 0.0
    return num(v)


def fetch_aws(city, stn, cache_dir, failed):
    rows = []
    for m in pd.period_range(START, END, freq="M"):
        cache_file = cache_dir / f"aws_{stn}_{m.year}{m.month:02d}.json"
        text = fetch("typ02/openApi/AwsMtlyInfoService/getDailyAwsData",
                     dict(pageNo=1, numOfRows=40, dataType="JSON", year=m.year, month=f"{m.month:02d}", station=stn),
                     cache_file)
        try:
            items = json.loads(text)["response"]["body"]["items"]["item"]
        except (ValueError, KeyError, TypeError):
            failed.append(f"{city} {m}")
            cache_file.unlink()  # 오류 응답이 남으면 다시 실행해도 받지 않으므로 지운다
            continue
        for item in items:
            for info in item.get("awsmdays", item).get("info", []):
                day = str(info.get("tm")).strip()
                if not day.isdigit():  # 상순 · 중순 · 하순 · 월 요약 행
                    continue
                rows.append(dict(date=pd.Timestamp(m.year, m.month, int(day)), city=city,
                                 ta_avg=aws_value(info, "ta_day"), ta_max=aws_value(info, "ta_max"),
                                 ta_min=aws_value(info, "ta_min"), rn_day=aws_value(info, "rn_day")))
    return rows


def distance_km(a, b):
    (*_, x1, y1), (*_, x2, y2) = STATIONS[a], STATIONS[b]
    return math.hypot((x1 - x2) * 88.4, (y1 - y2) * 111.0)


def fill_from_nearest(df):
    """결측을 같은 날 가장 가까운 관측소 값으로 채운 열(*_f)과 출처 시 이름(*_from)을 더한다."""
    for v in VALUES:
        wide = df.pivot(index="date", columns="city", values=v)
        filled = wide.copy()
        source = pd.DataFrame("", index=wide.index, columns=wide.columns)
        for c in wide.columns:
            for other in sorted((o for o in wide.columns if o != c), key=lambda o: distance_km(c, o)):
                use = filled[c].isna() & wide[other].notna()
                filled.loc[use, c] = wide.loc[use, other]
                source.loc[use, c] = other
        for table, name in ((filled, f"{v}_f"), (source, f"{v}_from")):
            long = table.reset_index().melt(id_vars="date", var_name="city", value_name=name)
            df = df.merge(long, on=["date", "city"], how="left")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/external/weather"))
    ap.add_argument("--cache-dir", type=Path, help="API 응답 원문 저장 폴더 (기본: <out>/raw)")
    args = ap.parse_args()
    cache_dir = args.cache_dir or args.out / "raw"
    args.out.mkdir(parents=True, exist_ok=True)

    rows, failed = [], []
    for city, (stn, kind, *_) in STATIONS.items():
        got = fetch_asos(city, stn, cache_dir) if kind == "ASOS" else fetch_aws(city, stn, cache_dir, failed)
        print(f"{kind} {city}({stn}): {len(got)}일")
        rows += got

    df = pd.DataFrame(rows).drop_duplicates(["city", "date"])
    full = pd.MultiIndex.from_product([sorted(STATIONS), pd.date_range(START, END)], names=["city", "date"])
    df = df.set_index(["city", "date"]).reindex(full).reset_index()  # 빠진 날짜는 결측 행으로 남긴다
    df.insert(2, "stn", df.city.map({c: s[0] for c, s in STATIONS.items()}))
    df.insert(3, "src", df.city.map({c: s[1] for c, s in STATIONS.items()}))

    by_city = df.groupby("city")
    missing = by_city[VALUES].agg(lambda s: round(s.isna().mean() * 100, 2))
    missing["일수"] = by_city.size()
    missing["비온날(>=1mm)"] = by_city.rn_day.agg(lambda s: int((s >= 1).sum()))
    missing.to_csv(args.out / "weather_missing.csv", encoding="utf-8-sig")
    print("\n시별 결측률(%)과 비 온 날 수\n" + missing.to_string())

    df = fill_from_nearest(df)
    df.to_csv(args.out / "weather_daily.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {args.out / 'weather_daily.csv'} ({len(df):,}행)")

    stations = pd.DataFrame([(c, *s) for c, s in STATIONS.items()],
                            columns=["city", "stn", "type", "location", "lon", "lat"])
    stations.to_csv(args.out / "weather_stations.csv", index=False, encoding="utf-8-sig", float_format="%.5f")

    if failed:
        print(f"받지 못한 달 {len(failed)}개 (결측으로 처리됨): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
