# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5"]
# ///
"""지금 팀 모델, Chronos-2, 처음 쓰던 Ridge를 같은 가짜 축제로 견주고, 서비스에 넣을 models.json을 만든다.

사용 (저장소 폴더에서. 결과는 data/ 아래로):
  uv run analysis/model_comparison.py --team <파일> --chronos <폴더 또는 파일> --ridge <폴더 또는 파일> --json data/results/models.json
입력은 동마다 한 줄인 가짜 축제 결과다. 열: event_id, pid, actual_sum, abs_err_sum, e(= log(실제/예측)).
만드는 방법과 결과: analysis/CHRONOS_79.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REP5 = {"부천-부천국제애니메이션페스티벌-2023", "수원-수원화성문화제-2024", "안양-안양충훈벚꽃축제-2024",
        "하남-이성산성문화제-2023", "화성-화성뱃놀이축제-2023"}
MODELS = [
    {"key": "team", "name": "우리 팀 모델", "is_official": True,
     "description": "축제 앞뒤 1년의 매출과 다른 시 동네의 매출로 배운 모델입니다. 사이트의 매출 효과는 이 모델로 계산했습니다."},
    {"key": "chronos", "name": "Chronos-2", "is_official": False,
     "description": "공개된 시계열 AI 모델입니다. 우리 자료로 따로 배우지 않고, 축제 전 1년의 매출과 다른 시 동네의 매출을 보고 예측합니다."},
    {"key": "ridge", "name": "처음 쓰던 모델", "is_official": False,
     "description": "축제 전 1년의 매출과 다른 시 동네의 매출로 배운 모델입니다."},
]


def read(path):
    """파일 하나 또는 폴더 안의 모든 CSV. festival_effect.py의 결과면 공간 위약의 ridge만 남긴다."""
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        sys.exit(f"{path}에 CSV가 없습니다")
    x = pd.concat([pd.read_csv(p, dtype={"pid": str}, encoding="utf-8-sig") for p in files])
    if "ptype" in x:
        x = x[(x.ptype == "spatial") & (x.window == "fest") & (x.model == "ridge") & x.e.notna()]
    if x.duplicated(["event_id", "pid"]).any():
        sys.exit(f"{path}에 같은 축제와 동이 두 번 들어 있습니다. 한 모델의 결과만 주세요")
    return x


def score(x):
    g = x.groupby("event_id")
    lo, hi = g.e.quantile(0.05), g.e.quantile(0.95)
    return pd.DataFrame({"low": np.expm1(lo), "high": np.expm1(hi), "width": hi - lo, "bias": g.e.mean().abs(),
                         "daily_error": g.abs_err_sum.sum() / g.actual_sum.sum(), "n": g.size()})


def compare(raw):
    """모든 모델이 같은 축제, 같은 동을 예측했을 때만 견준다."""
    keys = {k: set(zip(x.event_id, x.pid, strict=True)) for k, x in raw.items()}
    first = next(iter(keys.values()))
    if any(k != first for k in keys.values()):
        sys.exit(f"모델마다 가짜 축제가 다릅니다: { {k: len(v) for k, v in keys.items()} }")
    return {k: score(x) for k, x in raw.items()}


def interval(diff):
    """축제를 다시 뽑아 구한 평균 차이의 90% 구간."""
    pick = np.random.default_rng(0).integers(0, len(diff), (5000, len(diff)))
    return np.quantile(diff.values[pick].mean(axis=1), [0.05, 0.95])


def report(s):
    cols = ["width", "bias", "daily_error"]
    n = next(iter(s.values()))
    print(f"축제 {len(n)}회차, 가짜 축제 {n.n.sum():,}개. 모두 작을수록 좋음")
    print(pd.DataFrame({k: v[cols].mean() for k, v in s.items()}).T.round(4).to_string())
    print("\n대표 5건을 뺀 점수")
    print(pd.DataFrame({k: v[~v.index.isin(REP5)][cols].mean() for k, v in s.items()}).T.round(4).to_string())
    for other in ["ridge", "team"]:
        print(f"\nchronos - {other} (음수면 chronos가 좋음)")
        for c in cols:
            d = s["chronos"][c] - s[other][c]
            lo, hi = interval(d)
            print(f"  {c}: {d.mean():+.4f} (90% 구간 {lo:+.4f} ~ {hi:+.4f}), 더 좋은 축제 {(d < 0).sum()}/{len(d)}")


def to_json(s):
    first = next(iter(s.values()))
    return {"models": MODELS, "events": [
        {"event_id": ev, "test_count": int(first.n[ev]), "scores": [
            {"model": k, **{c: round(float(v.loc[ev, c]), 4) for c in ["low", "high", "width", "daily_error"]}}
            for k, v in s.items()]} for ev in first.index]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for m in MODELS:
        ap.add_argument(f"--{m['key']}", type=Path, required=True)
    ap.add_argument("--json", type=Path, help="서비스에 넣을 파일을 여기에 쓴다")
    a = ap.parse_args()
    s = compare({m["key"]: read(getattr(a, m["key"])) for m in MODELS})
    report(s)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(to_json(s), ensure_ascii=False, indent=1), encoding="utf-8")
        print("\n저장", a.json)
