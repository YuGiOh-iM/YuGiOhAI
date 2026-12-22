"""
네이버 데이터랩 검색어트렌드 엑셀 -> 축제 회차별 검색량 표
- 출처: 네이버 데이터랩 검색어트렌드 화면에서 내려받은 xlsx (일간, 2022-01-01 ~ 2025-10-31, 기기·성별·연령 전체)
- 필요 라이브러리: pandas, openpyxl
- 처리 규칙:
  1) 데이터랩 값은 파일마다 가장 큰 날을 100으로 둔 상대값. 모든 파일에 넣은 기준 검색어(수원화성문화제)의
     합 비율을 곱해 파일 사이 눈금을 맞춤 (ratio_scaled)
  2) 다른 검색어인데 값이 완전히 같은 열이 있으면 잘못 받은 파일로 보고 파일째 제외.
     먼저 받은 파일(수정 시각 순)을 남기므로 naver_file_check.csv를 꼭 확인
  3) 검색어의 공백과 괄호 별칭을 지운 뒤 master_festivals.csv의 축제 이름과 연결
  4) 축제 앞뒤 60일 검색량이 전부 0인 회차는 '검색 0'이 아니라 '데이터 없음'으로 보고 빈칸 처리 (has_naver=0)
- 누수 주의: 축제 시작 전 값(search_base_mean, search_pre28_mean, search_pre7_*)만 모델 입력으로 쓸 수 있음.
  search_fest_*, search_peak_date는 축제 기간 정보라 결과 해석에만 사용

실행 예시:
  python preprocessing/build_naver_search.py \
    --xlsx-dir path/to/네이버_검색어_트렌드_원본 \
    --festivals path/to/master_festivals.csv \
    --out data/processed/naver_search
"""

import argparse
import glob
import os
import re

import numpy as np
import openpyxl
import pandas as pd

ANCHOR = "수원화성문화제"
HEADER_ROW = 6  # 0부터 셈. 앞 6행은 url·주제·범위·기간·성별·연령대
WINDOW_DAYS = 60


def norm(name):
    """공백과 괄호 별칭 제거: '부천국제만화축제 (BICOF)' -> '부천국제만화축제'"""
    return re.sub(r"\(.*?\)", "", "".join(str(name).split()))


def days(n):
    return pd.Timedelta(days=n)


def read_datalab(path):
    """데이터랩 xlsx 하나 -> (기간, {검색어: 일별 값}). 열은 날짜, 검색어1, 날짜, 검색어2, ... 순서."""
    rows = list(openpyxl.load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))
    period = next((r[1] for r in rows[:HEADER_ROW] if r[0] == "기간"), None)
    header, body = rows[HEADER_ROW], rows[HEADER_ROW + 1:]
    series = {}
    for j in range(0, len(header) - 1, 2):
        if header[j] == "날짜" and header[j + 1] is not None:
            series[norm(header[j + 1])] = pd.Series(
                [float(r[j + 1]) for r in body], index=pd.to_datetime([r[j] for r in body]))
    return period, series


def load_files(xlsx_dir):
    """파일을 읽고 점검한다. 정상 파일의 검색량과 파일별 점검표를 돌려준다."""
    paths = sorted(glob.glob(os.path.join(xlsx_dir, "*.xlsx")), key=os.path.getmtime)
    if not paths:
        raise SystemExit(f"xlsx 파일이 없습니다: {xlsx_dir}")

    good, checks, seen = {}, [], {}
    for path in paths:
        fname = os.path.basename(path)
        period, series = read_datalab(path)
        kept, duplicated, zero = {}, [], []
        for kw, s in series.items():
            if s.sum() == 0:  # 0뿐인 열은 서로 같아도 중복이 아니므로 따로 표시
                zero.append(kw)
                continue
            first = seen.setdefault(s.values.tobytes(), kw)
            if first != kw:
                duplicated.append(f"{kw}={first}")
                continue
            kept[kw] = s
        if not duplicated:
            if ANCHOR not in kept:
                raise SystemExit(f"기준 검색어({ANCHOR})가 없습니다: {fname}")
            good[fname] = kept
        checks.append({
            "file": fname, "period": period, "keywords": ";".join(series),
            "status": "중복 의심(다시 받기)" if duplicated else "정상",
            "duplicated": ";".join(duplicated), "zero_keywords": ";".join(zero),
        })
    if not good:
        raise SystemExit("정상 파일이 없습니다. 다른 검색어인데 값이 같은 파일을 다시 받으세요.")
    return good, pd.DataFrame(checks)


def build_daily(good):
    """기준 검색어로 눈금을 맞춰 검색어 x 날짜 표로 합친다."""
    base_sum = next(iter(good.values()))[ANCHOR].sum()
    parts, done = [], set()
    for fname, series in good.items():
        factor = base_sum / series[ANCHOR].sum()
        for kw, s in series.items():
            if kw in done:  # 같은 검색어를 두 번 받았으면 먼저 받은 것
                continue
            done.add(kw)
            df = s.rename("ratio_raw").rename_axis("date").reset_index()
            df["ratio_scaled"] = df["ratio_raw"] * factor
            df["keyword"], df["file"] = kw, fname
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def summarize(s, start, end):
    pre7 = s[(s.index >= start - days(7)) & (s.index < start)].mean()
    pre28 = s[(s.index >= start - days(28)) & (s.index < start)].mean()
    base = s[(s.index >= start - days(90)) & (s.index < start - days(28))].mean()
    fest = s[(s.index >= start) & (s.index <= end)]
    near = s[(s.index >= start - days(14)) & (s.index <= end + days(7))]
    return {
        "search_pre7_mean": pre7, "search_pre28_mean": pre28, "search_base_mean": base,
        "search_fest_mean": fest.mean(), "search_fest_max": fest.max(),
        # 평소(축제 90~29일 전)가 0인 축제가 많아 비율 대신 log(1+x) 차이를 쓴다
        "search_pre7_loglift": np.log1p(pre7) - np.log1p(base),
        "search_fest_loglift": np.log1p(fest.mean()) - np.log1p(base),
        "search_peak_date": near.idxmax().date(),
    }


def build_events(daily, festivals):
    """축제 회차별 앞뒤 60일 일별 표와 한 줄 요약표."""
    wide = daily.pivot(index="date", columns="keyword", values="ratio_scaled")
    event_daily, summary = [], []
    for r in festivals.itertuples():
        kw = norm(r.name)
        row = {"event_id": r.event_id, "keyword": kw, "has_naver": 0}
        summary.append(row)
        if kw not in wide:
            continue
        s = wide[kw]
        win = s[(s.index >= r.start - days(WINDOW_DAYS)) & (s.index <= r.end + days(WINDOW_DAYS))]
        has_data = win.sum() > 0
        for d, v in win.items():
            event_daily.append({
                "event_id": r.event_id, "date": d.date(), "rel_day": (d - r.start).days,
                "in_festival": int(r.start <= d <= r.end), "search_scaled": v if has_data else np.nan,
            })
        if has_data:
            row["has_naver"] = 1
            row.update(summarize(s, r.start, r.end))
    return pd.DataFrame(event_daily), pd.DataFrame(summary)


def main():
    ap = argparse.ArgumentParser(description="네이버 데이터랩 검색어트렌드 -> 축제 회차별 검색량")
    ap.add_argument("--xlsx-dir", required=True, help="데이터랩에서 받은 xlsx 폴더")
    ap.add_argument("--festivals", required=True, help="통합 마스터의 master_festivals.csv")
    ap.add_argument("--out", required=True, help="출력 폴더")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    good, checks = load_files(args.xlsx_dir)
    daily = build_daily(good)
    festivals = pd.read_csv(args.festivals, parse_dates=["start", "end"])
    event_daily, summary = build_events(daily, festivals)

    for name, df in [
        ("naver_file_check.csv", checks),
        ("naver_search_daily.csv", daily),
        ("naver_search_event_daily.csv", event_daily),
        ("naver_search_event_summary.csv", summary),
    ]:
        path = os.path.join(args.out, name)
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"저장: {path} ({len(df):,}행)")

    bad = checks.loc[checks["status"] != "정상", "file"].tolist()
    print(f"파일 {len(checks)}개 (제외 {len(bad)}개 {bad}) | 검색어 {daily['keyword'].nunique()}개 | "
          f"검색량 연결 {summary['has_naver'].sum()}/{len(summary)}회차")
    missing = sorted(set(summary["keyword"]) - set(daily["keyword"]))
    if missing:
        print("검색량이 없는 축제 이름:", missing)


if __name__ == "__main__":
    main()
