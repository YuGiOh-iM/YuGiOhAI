"""analysis/ridge_extra_features.py를 가상 자료로 돌려 보는 테스트. 실제 카드 데이터는 쓰지 않는다.

실행 (저장소 폴더에서): uv run tests/test_ridge_extra_features.py
"""
# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0", "pytest"]
# ///
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_festival_effect import make_inputs  # noqa: E402
from test_festival_effect import run as run_official  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "analysis/ridge_extra_features.py"
EVENT = "가시-축제0-2024"


def test_base_equals_official_ridge(tmp_path):
    """추가 입력이 없는 '기준'은 공식 Ridge의 가짜 축제 오차와 같아야 한다."""
    make_inputs(tmp_path)
    p = pd.read_csv(tmp_path / "panel.csv")
    p["incentive_pct"] = np.where(p.admi_cty_no % 2 == 0, 10.0, np.nan)
    for c in ["특보_아무거나", "same_concert", "nb_concert", "same_baseball", "same_soccer", "nb_baseball", "nb_soccer"]:
        p[c] = 0
    p.to_csv(tmp_path / "panel.csv", index=False)
    pd.DataFrame({"name": ["동행축제"], "start": ["2024-05-01"], "end": ["2024-05-28"]}).to_csv(tmp_path / "sales.csv", index=False)
    r = run_official(tmp_path, "placebo", tmp_path / "official", "--models", "ridge", events=EVENT)
    assert r.returncode == 0, r.stderr
    names = {"panel": "panel.csv", "festivals": "fest.csv", "flags": "flags.csv", "neighbors": "nb.json", "surge": "surge.csv",
             "sales": "sales.csv"}
    paths = [x for k, v in names.items() for x in (f"--{k}", str(tmp_path / v))]
    r = subprocess.run([sys.executable, str(SCRIPT), "run", str(tmp_path / "extra"), "--events", EVENT, "--jobs", "4", *paths],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr
    a = pd.concat(pd.read_csv(x) for x in (tmp_path / "official/placebo_amt_offline").glob("*.csv"))
    a = a[(a.ptype == "spatial") & (a.window == "fest") & (a.model == "ridge")]
    b = pd.read_csv(tmp_path / "extra/extra_features_amt_offline.csv", encoding="utf-8-sig")
    m = a.assign(pid=a.pid.astype(str)).merge(b[b.model == "기준"].assign(pid=lambda z: z.pid.astype(str)), on="pid")
    assert len(m) == len(a) > 0
    assert np.allclose(m.e_x, m.e_y, atol=1e-9)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
