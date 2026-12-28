# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "joblib"]
# ///
"""
실험 5: 확정 모델 PR #26(ridge_adaptive_prepost.py)을
전체 매출(amt_offline) · 음식업 매출(amt_food) · 오프라인 결제 건수(cnt_offline)
3종 타깃으로 확장해 79회차 입체 비교(공간+시간 위약, 공식 judge 규칙 동일 적용).

실행 예 (저장소 루트 폴더에서):
  uv run analysis/exp_pr26_multitarget_79.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ridge_adaptive_prepost as PR26  # noqa: E402

D = pd.Timedelta
MAX_TEMPORAL = 30


def judge(e, sp, tp):
    adj, c = e - sp.mean(), sp - sp.mean()
    hi, lo = c.quantile(0.95), c.quantile(0.05)
    if len(tp):
        t = tp - tp.mean()
        hi, lo = max(hi, t.quantile(0.95)), min(lo, t.quantile(0.05))
    n = len(c)
    lo90, hi90 = adj - hi, adj - lo
    p_up = (1 + (c >= adj).sum()) / (1 + n)
    p_down = (1 + (c <= adj).sum()) / (1 + n)
    verdict = ("증가" if lo90 > 0 and p_up <= 0.05 else
               "감소" if hi90 < 0 and p_down <= 0.05 else "효과 불분명")
    return {"e_adj": adj, "verdict": verdict}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="PR #26 3종 타깃(전체매출·음식업·결제건수) 79회차 확장 검증")
    DATA = Path("data")
    ap.add_argument("--panel", type=Path, default=DATA / "processed/train_panel/train_panel_10cities_dong_day.csv")
    ap.add_argument("--festivals", type=Path, default=DATA / "processed/unified_master/master_festivals.csv")
    ap.add_argument("--surge", type=Path, default=DATA / "external/매출급변_동_기간.csv")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", type=Path, default=None, help="선택: 3종 비교 CSV 저장 경로 (data/ 아래 권장)")
    args = ap.parse_args()

    p_fl = pd.read_csv(
        args.panel,
        usecols=["date", "admi_cty_no", "city", "fest_main", "fest_same", "fest_nb_all", "is_seollal_chuseok"],
        dtype={"admi_cty_no": str},
        parse_dates=["date"],
        encoding="utf-8-sig",
    )
    p_fl = p_fl[~p_fl.city.isin(["과천", "이천"])]
    anyfest = (
        p_fl.pivot(index="date", columns="admi_cty_no", values="fest_main").fillna(0)
        + p_fl.pivot(index="date", columns="admi_cty_no", values="fest_same").fillna(0)
        + p_fl.pivot(index="date", columns="admi_cty_no", values="fest_nb_all").fillna(0)
    ) > 0
    sc_flag = p_fl.drop_duplicates("date").set_index("date")["is_seollal_chuseok"].fillna(0).astype(bool)

    def temporal_windows(data, r):
        d, s, e = r.main_dong, r.start, r.end
        sc = sc_flag.reindex(data.DATES).fillna(False)
        cands = []
        for k in [k for k in range(-60, 61) if k]:
            ts, te = s + D(days=7 * k), e + D(days=7 * k)
            if ts < data.first_day[d] + D(days=373) or te + D(days=7) > data.last_day[d]:
                continue
            if not (te < s - D(days=7) or ts > e + D(days=7)):
                continue
            if anyfest[d].loc[ts - D(days=7): te + D(days=7)].any() or sc.loc[ts:te].any():
                continue
            cands.append((abs(k), ts, te))
        return [(ts, te) for _, ts, te in sorted(cands)[:MAX_TEMPORAL]]

    tables = []
    for target_col in ["amt_offline", "amt_food", "cnt_offline"]:
        t0 = time.time()
        data = PR26.PanelData(args.panel, args.festivals, args.surge, target=target_col)

        def eval_ev(ev):
            r = data.festivals.loc[ev]
            s, e = r.start, r.end
            if len(data.get_train_idx(s, e, r.main_dong, pre_only=True)) < PR26.MIN_TRAIN:
                return []
            pool = data.donors_for(s, e, r.city)
            jobs = [("actual", r.main_dong, r.main_dong, s, e, pool)]
            jobs += [("spatial", x, x, s, e, [y for y in pool if data.city_of[y] != data.city_of[x]]) for x in pool]
            jobs += [("temporal", str(ts.date()), r.main_dong, ts, te, data.donors_for(ts, te, r.city))
                     for ts, te in temporal_windows(data, r)]
            rows = []
            for ptype, pid, d, ws, we, dn in jobs:
                out = data.predict_window(d, dn, ws, we)
                if out is None:
                    continue
                act, pred = out
                a_sum, q_sum = float(act.sum()), float(pred.sum())
                if np.isfinite(a_sum) and np.isfinite(q_sum) and a_sum > 0 and q_sum > 0:
                    rows.append((ev, ptype, pid, a_sum, float(np.abs(act - pred).sum()), float(np.log(a_sum / q_sum))))
            return rows

        res_lists = Parallel(n_jobs=args.jobs, verbose=5)(delayed(eval_ev)(ev) for ev in list(data.festivals.index))
        df = pd.DataFrame([r for sub in res_lists for r in sub], columns=["event_id", "ptype", "pid", "actual_sum", "abs_err_sum", "e"])
        valid_evs = sorted(df[df.ptype == "actual"].event_id.unique())
        out = pd.DataFrame(index=valid_evs)
        for ev in valid_evs:
            g = df[df.event_id == ev]
            sp = g[g.ptype == "spatial"]
            tp = g[g.ptype == "temporal"]
            j = judge(g.e[g.ptype == "actual"].iloc[0], sp.e, tp.e)
            out.loc[ev, f"{target_col}_pct"] = np.expm1(j["e_adj"]) * 100
            out.loc[ev, f"{target_col}_판정"] = j["verdict"]
            out.loc[ev, f"{target_col}_폭"] = float(sp.e.quantile(0.95) - sp.e.quantile(0.05))
            out.loc[ev, f"{target_col}_wape"] = float(sp.abs_err_sum.sum() / sp.actual_sum.sum())
        print(f"[{target_col}] Done in {(time.time() - t0)/60:.1f} min | 폭={out[f'{target_col}_폭'].mean():.4f} | WAPE={out[f'{target_col}_wape'].mean()*100:.2f}% | 판정={out[f'{target_col}_판정'].value_counts().to_dict()}")
        tables.append(out)

    merged = tables[0].join(tables[1]).join(tables[2])
    any_inc = (merged["amt_offline_판정"] == "증가") | (merged["amt_food_판정"] == "증가") | (merged["cnt_offline_판정"] == "증가")
    print(f"\n3종 중 최소 1개 이상 '증가' 포착: {int(any_inc.sum())} / {len(merged)}건 ({any_inc.mean()*100:.1f}%)")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(args.out, index_label="event_id", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
