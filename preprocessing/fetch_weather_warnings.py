"""
기상청 API허브에서 기상특보 이력(2022-01 ~ 2025-10)을 받아 12개 시의 일별 특보 표시로 만든다.
- 특보구역 wrn_reg.php, 특보자료 wrn_met_data.php (월 단위 호출)
- 출력: weather_warning_events.csv (발표 · 해제 기록), weather_warning_daily.csv (날짜 x 시)

실행 예시:
  python preprocessing/fetch_weather_warnings.py --out data/external/weather
"""

import argparse
from pathlib import Path

import pandas as pd

from fetch_weather import END, START, STATIONS
from kma_api import fetch

CITIES = list(STATIONS)
WARNINGS = {"W": "강풍", "R": "호우", "C": "한파", "D": "건조", "O": "폭풍해일", "N": "지진해일", "V": "풍랑",
            "T": "태풍", "S": "대설", "Y": "황사", "H": "폭염", "F": "안개", "K": "열대야"}
DAILY_WARNINGS = ["폭염", "한파", "호우", "대설", "강풍", "건조", "태풍"]


def load_regions(cache_dir):
    """특보구역 코드 -> 시. 기간 중 유효했던 구역은 폐지된 것도 포함한다."""
    text = fetch("typ01/url/wrn_reg.php", dict(tmfc1="202201010000"), cache_dir / "reg_since_202201.txt")
    regions = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 6 and p[0].startswith("L101") and p[2] >= "202201010000":
            for c in CITIES:
                if p[5].startswith(c):
                    regions.setdefault(p[0], c)
    lost = [c for c in CITIES if c not in regions.values()]
    if lost:
        raise SystemExit(f"특보구역 코드를 찾지 못한 시: {', '.join(lost)}")
    return regions


def load_events(regions, cache_dir):
    rows = []
    for m in pd.period_range(START, END, freq="M"):
        text = fetch("typ01/url/wrn_met_data.php",
                     dict(wrn="A", tmfc1=m.strftime("%Y%m010000"), tmfc2=(m + 1).strftime("%Y%m010000"),
                          disp=0, help=0),
                     cache_dir / f"wrn_{m.year}{m.month:02d}.txt")
        for line in text.splitlines():
            p = [x.strip() for x in line.split(",")]
            if line.startswith("#") or len(p) < 8 or p[4] not in regions:
                continue
            rows.append(dict(tm_fc=p[0], tm_ef=p[1], reg_id=p[4], city=regions[p[4]], wrn=p[5], lvl=p[6], cmd=p[7]))
    events = pd.DataFrame(rows).drop_duplicates()
    events["wrn_ko"] = events.wrn.map(WARNINGS)
    return events


def daily_levels(group, days):
    """한 시 · 한 특보의 발표/해제 기록을 날짜별 최고 단계(0, 2 주의보, 3 경보)로 바꾼다."""
    active, since, level = set(), None, 0
    intervals = []
    for r in group.itertuples():
        lv = int(r.lvl)
        if level:
            intervals.append((since, r.t, level))
        # CMD: 1 발표, 3 해제, 5 연장, 6 변경, 7 변경해제 (기상청 통보문 관례)
        if r.cmd in ("1", "5"):
            active.add(lv)
        elif r.cmd in ("3", "7"):
            active.discard(lv)
        elif r.cmd == "6":
            active = {lv}
        since, level = r.t, max(active, default=0)
    if level:
        intervals.append((since, since + pd.Timedelta(days=1), level))

    out = pd.Series(0, index=days)
    for start, end, lv in intervals:
        on = (days >= start.normalize()) & (days <= (end - pd.Timedelta(minutes=1)).normalize())
        out[on] = out[on].clip(lower=lv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/external/weather"))
    ap.add_argument("--cache-dir", type=Path, help="API 응답 원문 저장 폴더 (기본: <out>/raw_warning)")
    args = ap.parse_args()
    cache_dir = args.cache_dir or args.out / "raw_warning"
    args.out.mkdir(parents=True, exist_ok=True)

    events = load_events(load_regions(cache_dir), cache_dir)
    events.to_csv(args.out / "weather_warning_events.csv", index=False, encoding="utf-8-sig")
    print(f"특보 기록: {len(events):,}건")

    days = pd.date_range(START, END)
    daily = pd.DataFrame(0, columns=DAILY_WARNINGS,
                         index=pd.MultiIndex.from_product([days, CITIES], names=["date", "city"]))
    active = events[events.lvl.isin(["2", "3"])].copy()  # LVL 1 예비특보는 효력이 없어 뺀다
    active["t"] = pd.to_datetime(active.tm_ef, format="%Y%m%d%H%M")
    active = active.sort_values(["city", "wrn", "t", "cmd"])
    for (city, name), group in active.groupby(["city", "wrn_ko"]):
        if name in DAILY_WARNINGS:
            daily.loc[(slice(None), city), name] = daily_levels(group, days).to_numpy()
    daily["특보_아무거나"] = (daily[DAILY_WARNINGS] > 0).any(axis=1).astype(int)
    daily.reset_index().to_csv(args.out / "weather_warning_daily.csv", index=False, encoding="utf-8-sig")
    print("시별 특보 일수\n" + (daily[DAILY_WARNINGS] > 0).groupby("city").sum().to_string())


if __name__ == "__main__":
    main()
