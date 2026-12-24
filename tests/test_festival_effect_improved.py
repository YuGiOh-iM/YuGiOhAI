"""analysis/festival_effect_improved.py를 가상 자료로 처음부터 끝까지 돌려 보는 테스트. 실제 카드 데이터는 쓰지 않는다.

실행 (저장소 폴더에서): uv run tests/test_festival_effect_improved.py
자료는 test_festival_effect.py와 같고(축제 기간 매출 +30%), 결제 건수는 축제 기간에 10%만 올린다.
"""
# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0", "pytest"]
# ///
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_festival_effect import LIFT, make_inputs  # noqa: E402
from test_festival_effect import run as run_official  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "analysis/festival_effect_improved.py"
CNT_LIFT = 1.1
# 컴퓨터가 바쁠 때 스레드끼리 기다리느라 멈추는 것을 막는다. LightGBM은 LOKY_MAX_CPU_COUNT만 따른다
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"]:
    os.environ[k] = "1"
os.environ["PYTHONUTF8"] = "1"  # 윈도우에서 오류 문구의 한글이 깨지지 않게 한다


def run(d, stage, out, *extra):
    names = {"panel": "panel.csv", "festivals": "fest.csv", "flags": "flags.csv", "neighbors": "nb.json", "surge": "surge.csv"}
    paths = [x for k, v in names.items() for x in (f"--{k}", str(d / v))]
    return subprocess.run([sys.executable, str(SCRIPT), stage, str(out), "--events", "가시-축제0-2024,가시-축제1-2024",
                           "--jobs", "2", *paths, *extra], capture_output=True, text=True, encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs")
    make_inputs(d)
    p = pd.read_csv(d / "panel.csv")
    p["cnt_offline"] = (p.amt_offline / np.where(p.fest_main == 1, LIFT / CNT_LIFT, 1) / 100).round()
    p.to_csv(d / "panel.csv", index=False)
    return d


@pytest.fixture(scope="module")
def results(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")

    def official():
        return [run_official(data, s, out) for s in ["placebo", "choose", "actual"]]

    with ThreadPoolExecutor(3) as ex:  # 서로 기다릴 필요가 없는 계산은 함께 돌린다
        a = ex.submit(official)
        b = [ex.submit(run, data, "run", out, "--target", t) for t in ["amt_offline", "cnt_offline"]]
        done = a.result() + [x.result() for x in b]
        done += list(ex.map(lambda s: run(data, s, out), ["score", "compare", "both"]))
    for r in done:
        assert r.returncode == 0, r.stdout + r.stderr
    return out, {"compare": done[-2].stdout, "both": done[-1].stdout}


def test_formula_is_unchanged(results):
    """12/23 결과를 만든 계산 함수와 설정의 해시. 일부러 바꿨다면 결과도 다시 계산해야 한다."""
    stamp = json.loads((results[0] / "improved_amt_offline/stamp.json").read_text(encoding="utf-8"))
    assert stamp["core"] == "5adf315fd9ad63f8"
    assert stamp["improved"] == "9656aa43847657b3"


def test_finds_the_planted_effects(results):
    e = pd.read_csv(results[0] / "improved_both_events_gap8.csv", index_col="event_id")
    assert len(e) == 2
    assert np.allclose(e["매출_e_adj"], LIFT - 1, atol=0.08)
    assert np.allclose(e["건수_e_adj"], CNT_LIFT - 1, atol=0.05)
    assert (e["매출_lo90"] > 0).all()


def test_compare_reproduces_official_verdicts(results):
    assert "공식 판정을 다시 계산해 같은 축제: 2 / 2" in results[1]["compare"]


def test_refuses_to_mix_or_guess(data, results, tmp_path):
    other = tmp_path / "surge.csv"  # 급변 기간이 다른 입력
    pd.read_csv(data / "surge.csv").assign(end_month="2020-02").to_csv(other, index=False)
    cases = [("score", tmp_path / "a", [], "run을 먼저"),
             ("compare", tmp_path / "b", [], "공식 결과가 없습니다"),
             ("score", results[0], ["--surge", str(other)], "새 폴더를 쓰세요")]
    with ThreadPoolExecutor(3) as ex:
        got = list(ex.map(lambda c: run(data, c[0], c[1], *c[2]), cases))
    for (_, _, _, word), r in zip(cases, got):
        assert r.returncode != 0 and word in r.stderr, r.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "--durations=5"]))
