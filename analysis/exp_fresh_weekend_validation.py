# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas>=3.0,<4", "numpy>=2,<3"]
# ///
"""저장된 새 주말 공간 위약 예측으로 YGO-EXP-41·43의 채점을 재현한다."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


KEY = ["event_id", "pid"]
OFFICIAL, IMPROVED, GAP29, ADAPTIVE = "공식", "개선", "개선(29일 뒤부터)", "재준"
N_WEEKENDS, N_BOOT = 78, 2_000
MAX_BIAS, MAX_MISSING = 0.005, 0.01


def read_errors(folder, model=None):
    paths = sorted(folder.glob("새창-*.csv"))
    if not paths:
        raise ValueError(f"{folder}: 새창-*.csv 파일이 없습니다.")
    frames = []
    expected = {"event_id", "pid", "e"}
    for path in paths:
        data = pd.read_csv(path, dtype={"event_id": str, "pid": str}, encoding="utf-8-sig")
        missing = expected - set(data.columns)
        if missing:
            raise ValueError(f"{path}: 필수 열이 없습니다. {sorted(missing)}")
        if "window" in data:
            data = data.loc[data["window"].eq("fest")]
        if model is not None:
            if "model" not in data:
                raise ValueError(f"{path}: model 열이 없습니다.")
            data = data.loc[data["model"].eq(model)]
        if data.empty:
            continue
        if data[KEY].isna().any().any() or not data["event_id"].eq(path.stem).all():
            raise ValueError(f"{path}: 동 코드가 누락됐거나 창 ID가 파일명과 다릅니다.")
        frames.append(data[KEY + ["e"]])
    if not frames:
        raise ValueError(f"{folder}: 채점할 축제 기간 예측이 없습니다.")
    data = pd.concat(frames, ignore_index=True).set_index(KEY)
    if not data.index.is_unique:
        raise ValueError(f"{folder}: 같은 주말·동의 예측이 중복됩니다.")
    return pd.to_numeric(data["e"], errors="raise")


def load_pairs(args):
    official = read_errors(args.official)
    if official.index.get_level_values("event_id").nunique() != N_WEEKENDS:
        raise ValueError(f"공식 Ridge에 새 주말 {N_WEEKENDS}개가 필요합니다.")
    series = {OFFICIAL: official, IMPROVED: read_errors(args.improved, IMPROVED)}
    if args.adaptive is None:
        series[GAP29] = read_errors(args.improved, GAP29)
    else:
        series[ADAPTIVE] = read_errors(args.adaptive)
    pairs = pd.concat(series, axis=1).sort_index()
    finite = np.isfinite(pairs).all(axis=1)
    missing = int((~finite).sum())
    if args.adaptive is not None and missing / len(pairs) > MAX_MISSING:
        raise ValueError(f"공통 예측이 빠진 짝 {missing}/{len(pairs)}개가 1%를 넘습니다.")
    matched = pairs.loc[finite]
    if matched.index.get_level_values("event_id").nunique() != N_WEEKENDS:
        raise ValueError(f"공통 예측으로 채점할 수 있는 주말이 {N_WEEKENDS}개보다 적습니다.")
    return matched, missing


def summarize(pairs):
    group = pairs.groupby(level="event_id", sort=True)
    widths = group.quantile(0.95) - group.quantile(0.05)
    sizes = group.size()
    abs_errors = pairs.abs().groupby(level="event_id", sort=True).sum()
    years = widths.index.str.extract(r"^새창-(\d{4})\d{4}-\d{8}$", expand=False)
    if years.isna().any() or set(years) != {"2023", "2024", "2025"}:
        raise ValueError("새 주말 ID는 새창-YYYYMMDD-YYYYMMDD 형식이며 2023~2025년을 포함해야 합니다.")
    summary = pd.DataFrame({
        "90% 폭": widths.mean(),
        "평균 오차 크기": abs_errors.sum() / sizes.sum(),
        "주말별 치우침 크기": group.mean().abs().mean(),
        "치우침": pairs.mean(),
        **{f"폭 {year}": widths[years == year].mean() for year in sorted(set(years))},
    })

    # 전체 모델에 같은 주말을 복원 추출해 짝지은 차이의 구간을 구한다.
    rng = np.random.default_rng(0)
    choices = rng.integers(0, len(widths), size=(N_BOOT, len(widths)))
    boot_widths = widths.to_numpy()[choices].mean(axis=1)
    boot_errors = abs_errors.to_numpy()[choices].sum(axis=1) / sizes.to_numpy()[choices].sum(axis=1)[:, None]
    return summary, widths, boot_widths, boot_errors


def compare(candidate, baseline, summary, widths, boot_widths, boot_errors):
    a, b = widths.columns.get_indexer([candidate, baseline])
    width_ci = np.quantile(boot_widths[:, a] - boot_widths[:, b], [0.05, 0.95])
    error_ci = np.quantile(boot_errors[:, a] - boot_errors[:, b], [0.05, 0.95])
    narrower = int((widths[candidate] < widths[baseline]).sum())
    print(f"{candidate} - {baseline}: 폭 {width_ci.round(4)}, 평균 오차 크기 {error_ci.round(4)}, "
          f"폭이 좁은 주말 {narrower}/{len(widths)}")
    annual = summary.columns[summary.columns.str.startswith("폭 ")]
    return {
        "폭": bool(width_ci[1] < 0),
        "평균 오차 크기": bool(error_ci[1] < 0),
        "치우침": bool(summary.loc[candidate, "주말별 치우침 크기"] -
                     summary.loc[baseline, "주말별 치우침 크기"] <= MAX_BIAS),
        "연도별 폭": bool((summary.loc[candidate, annual] <= summary.loc[baseline, annual]).all()),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, required=True, help="공식 Ridge 예측 폴더")
    parser.add_argument("--improved", type=Path, required=True, help="개선 Ridge 예측 폴더")
    parser.add_argument("--adaptive", type=Path, help="Adaptive Ridge 예측 폴더. 지정하면 EXP-43 채점")
    args = parser.parse_args()
    try:
        pairs, missing = load_pairs(args)
        statistics = summarize(pairs)
    except ValueError as error:
        parser.error(str(error))
    summary = statistics[0]
    print(f"짝지은 가짜 축제 {len(pairs):,}개, 빠진 짝 {missing:,}개, 주말 {N_WEEKENDS}개")
    print(summary.round(4).T.to_string())
    if args.adaptive is None:
        criteria = compare(IMPROVED, OFFICIAL, *statistics)
        compare(GAP29, OFFICIAL, *statistics)
        print(criteria, "→", "통과" if all(criteria.values()) else "통과하지 못함")
    else:
        against_official = compare(ADAPTIVE, OFFICIAL, *statistics)
        against_improved = compare(ADAPTIVE, IMPROVED, *statistics)
        criteria = {
            "공식 상대 4개": all(against_official.values()),
            "폭이 개선보다 확실히 좁음": against_improved["폭"],
            "평균 오차가 개선보다 크지 않음": bool(
                summary.loc[ADAPTIVE, "평균 오차 크기"] <= summary.loc[IMPROVED, "평균 오차 크기"]
            ),
        }
        print(against_official)
        print(criteria, "→", ADAPTIVE if all(criteria.values()) else IMPROVED)


if __name__ == "__main__":
    main()
