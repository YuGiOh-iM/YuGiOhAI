"""analysis/model_comparison.py를 지어낸 값으로 돌려 보는 테스트.

실행 (저장소 폴더에서): uv run tests/test_model_comparison.py
"""
# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "pytest"]
# ///
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "analysis/model_comparison.py"


def raw(scale):
    e = np.linspace(-0.1, 0.1, 41) * scale
    rows = [{"event_id": ev, "pid": str(i), "actual_sum": 100.0, "abs_err_sum": 100 * abs(v), "e": v}
            for ev in ["가시-봄축제-2024", "나시-가을축제-2025"] for i, v in enumerate(e)]
    return pd.DataFrame(rows)


def run(tmp_path, **frames):
    args = []
    for k, x in frames.items():
        x.to_csv(tmp_path / f"{k}.csv", index=False)
        args += [f"--{k}", tmp_path / f"{k}.csv"]
    return subprocess.run([sys.executable, SCRIPT, *args, "--json", tmp_path / "models.json"], capture_output=True, text=True)


def test_scores_and_json(tmp_path):
    r = run(tmp_path, team=raw(0.5), chronos=raw(1), ridge=raw(2))
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "models.json").read_text(encoding="utf-8"))
    assert [m["key"] for m in d["models"]] == ["team", "chronos", "ridge"]
    assert [ev["test_count"] for ev in d["events"]] == [41, 41]
    s = d["events"][0]["scores"]
    assert [x["width"] for x in s] == [0.09, 0.18, 0.36]
    assert s[1]["low"] == pytest.approx(np.expm1(-0.09), abs=1e-4)
    assert "actual_sum" not in json.dumps(d)  # 매출액은 내보내지 않는다


def test_official_result_keeps_ridge_spatial_only(tmp_path):
    official = pd.concat([raw(2).assign(ptype=p, window="fest", model=m) for p, m in
                          [("spatial", "ridge"), ("spatial", "did"), ("temporal", "ridge")]])
    r = run(tmp_path, team=raw(0.5), chronos=raw(1), ridge=official)
    assert r.returncode == 0, r.stderr


def test_stops_when_tests_differ(tmp_path):
    r = run(tmp_path, team=raw(0.5), chronos=raw(1).iloc[1:], ridge=raw(2))
    assert r.returncode != 0
    assert "가짜 축제가 다릅니다" in r.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
