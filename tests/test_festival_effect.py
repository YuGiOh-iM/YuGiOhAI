"""analysis/festival_effect.py를 가상 자료로 처음부터 끝까지 돌려 보는 테스트. 실제 카드 데이터는 쓰지 않는다.

실행 (저장소 폴더에서, 1분 안팎): uv run tests/test_festival_effect.py
개최 동 매출을 축제 기간에만 30% 올린 자료를 만들고, 그 효과를 되찾는지 본다.
"""
# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0", "pytest"]
# ///
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "analysis/festival_effect.py"
CITIES = ["가시", "나시", "다시"]
LIFT = 1.3


def make_inputs(d):
    """3개 시 x 16개 동. 축제 80건은 스크립트가 확인하는 개수라 맞추고, 계산은 두 건만 한다."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", "2024-12-31")
    dongs = [f"{c}{i:07d}" for c in range(1, 4) for i in range(16)]
    city = {x: CITIES[int(x[0]) - 1] for x in dongs}
    starts = [pd.Timestamp("2024-06-01") + pd.Timedelta(days=7 * (i % 2)) for i in range(80)]
    # 시험할 두 건만 '가시'의 서로 다른 동. 나머지 78건은 자료 끝에 몰아 두고 계산하지 않는다
    fest = pd.DataFrame({"event_id": [f"가시-축제{i}-2024" for i in range(80)], "city": "가시", "days": 2,
                         "type": "주말 단발형", "main_dong": [dongs[i % 2] for i in range(80)], "start": starts})
    fest.loc[2:, "start"] = pd.Timestamp("2024-12-21")
    fest["end"] = fest.start + pd.Timedelta(days=1)

    common = np.cumsum(rng.normal(0, 0.01, len(dates))) + 0.2 * (dates.day_of_week >= 5)
    rows = []
    for x in dongs:
        sales = np.exp(12 + rng.normal(0, 0.5) + common + rng.normal(0, 0.03, len(dates)))
        main = np.zeros(len(dates), int)
        for r in fest[fest.main_dong == x].itertuples():
            main |= ((dates >= r.start) & (dates <= r.end)).astype(int)
        rows.append(pd.DataFrame({
            "date": dates, "admi_cty_no": x, "city": city[x], "has_card_data": 1, "dow": dates.day_of_week,
            "ta_avg_f": 15.0, "rn_day_f": 0.0, "is_heavy_rain": 0, "fest_main": main, "fest_same": main, "fest_nb_all": 0,
            "long_fest_main": 0, "is_clean_control_fest_only": 1 - main, "is_holiday": 0, "is_holiday_eve": 0,
            "is_seollal_chuseok": 0, "is_coupon_2025": 0, "amt_offline": np.where(main == 1, sales * LIFT, sales)}))
    panel = pd.concat(rows)
    panel.to_csv(d / "panel.csv", index=False)
    panel[["date", "admi_cty_no", "amt_offline"]].rename(columns={"amt_offline": "evening"}).to_csv(d / "hourly.csv", index=False)
    panel[["date", "admi_cty_no", "amt_offline"]].iloc[:-1].rename(columns={"amt_offline": "evening"}).to_csv(
        d / "hourly_short.csv", index=False)
    fest.to_csv(d / "fest.csv", index=False)
    # 비교 동에 영향이 없는 옛날 급변 기간 26줄
    pd.DataFrame({"admi_cty_no": [dongs[i] for i in range(26)], "start_month": "2020-01", "end_month": "2020-01"}).to_csv(
        d / "surge.csv", index=False)
    flags = panel.loc[panel.fest_main == 1, ["date", "admi_cty_no"]].assign(event_ids_same="가시-축제0-2024", long_event_ids_same=None)
    flags.to_csv(d / "flags.csv", index=False)
    (d / "nb.json").write_text(json.dumps({x: {"same_city": [], "all_12cities": []} for x in dongs}), encoding="utf-8")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs")
    make_inputs(d)
    return d


def run(d, stage, out, *extra, events="가시-축제0-2024,가시-축제1-2024"):
    names = {"panel": "panel.csv", "festivals": "fest.csv", "flags": "flags.csv", "neighbors": "nb.json", "surge": "surge.csv"}
    paths = [x for k, v in names.items() for x in (f"--{k}", str(d / v))]
    return subprocess.run([sys.executable, str(SCRIPT), stage, str(out), "--events", events,
                           "--jobs", "4", *paths, *extra], capture_output=True, text=True, encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def results(data, tmp_path_factory):
    """세 모델 전체 흐름과, 별도 매출 파일 + Ridge만 쓰는 흐름을 함께 돌린다."""
    root = tmp_path_factory.mktemp("out")
    hourly = ["--target", "evening", "--target-file", str(data / "hourly.csv"), "--models", "ridge", "--jobs", "2"]

    def full():
        return [run(data, s, root / "full") for s in ["placebo", "choose", "actual", "average"]]

    def ridge():
        return [run(data, s, root / "hourly", *hourly, events="가시-축제0-2024") for s in ["placebo", "score"]]

    with ThreadPoolExecutor(2) as ex:
        a, b = ex.submit(full), ex.submit(ridge)
        done = a.result() + b.result()
    for r in done:
        assert r.returncode == 0, r.stdout + r.stderr
    return root


def test_official_formula_is_unchanged(results):
    """12/23 공식 결과를 만든 계산 함수와 설정의 해시. 일부러 바꿨다면 공식 결과도 다시 계산해야 한다."""
    stamp = json.loads((results / "full/stamp_amt_offline.json").read_text(encoding="utf-8"))
    assert stamp["core"] == "5adf315fd9ad63f8"


def test_finds_the_planted_effect(results):
    e = pd.read_csv(results / "full/effects_amt_offline.csv", index_col="event_id")
    e = e[e.main_e_adj.notna()]
    assert len(e) == 2
    assert np.allclose(e.main_e_adj, LIFT - 1, atol=0.08)
    assert (e.main_lo90 > 0).all()


def test_model_is_chosen_from_fake_festivals_only(data, results, tmp_path):
    choice = json.loads((results / "full/choice.json").read_text(encoding="utf-8"))
    assert choice["main"] in ["ridge", "lgbm", "mlp"] and choice["n_events"] == 2
    r = run(data, "actual", tmp_path / "empty")  # 가짜 축제를 계산하지 않은 폴더에서는 실제 축제를 볼 수 없다
    assert r.returncode != 0 and not list((tmp_path / "empty").glob("effects_*"))


def test_other_sales_file_gives_same_ridge_numbers(results):
    key = ["event_id", "ptype", "pid", "window"]
    a, b = [pd.concat([pd.read_csv(p, dtype={"pid": str}) for p in sorted((results / x).glob("*.csv"))])
            for x in ["full/placebo_amt_offline", "hourly/placebo_evening"]]
    m = a[a.model == "ridge"].merge(b[b.model == "ridge"], on=key)
    assert len(m) == (b.model == "ridge").sum() > 0
    assert np.allclose(m.e_x, m.e_y, atol=1e-9)
    assert (results / "hourly/scores_evening.csv").exists() and not (results / "hourly/choice.json").exists()


def test_refuses_to_mix_or_guess(data, results, tmp_path):
    hourly = ["--target", "evening", "--models", "ridge"]
    cases = [("score", results / "hourly", [*hourly, "--target-file", str(data / "panel.csv")], "열이 없습니다"),
             ("placebo", tmp_path / "x", [*hourly, "--target-file", str(data / "hourly_short.csv")], "빠져 있습니다"),
             ("score", results / "full", ["--models", "ridge"], "새 폴더를 쓰세요"),
             ("choose", results / "full", ["--models", "ridge"], "placebo와 score에서만")]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda c: run(data, c[0], c[1], *c[2]), cases))
    for (_, _, _, word), r in zip(cases, got):
        assert r.returncode != 0 and word in r.stderr, r.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "--durations=5"]))
