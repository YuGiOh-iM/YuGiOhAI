# /// script
# requires-python = "==3.12.*"
# dependencies = ["pandas==3.1.2", "numpy==2.5.5", "scikit-learn==1.10.0", "lightgbm==4.7.0"]
# ///
"""축제 매출 효과의 개선 모델 (참고 분석, YGO-EXP-12 · 13). 공식 판정은 festival_effect.py의 결과이고 바꾸지 않는다.

공식 매출 결과를 본 뒤에 만든 방법이다. 방법은 가짜 축제만 보고 골랐다.
데이터, 비교 동, 가짜 축제, 판정, 평균은 festival_effect.py의 함수를 그대로 쓴다. 다른 점:
  - 학습 기간: 시작 365일 전 ~ 8일 전에 종료 8일 뒤 ~ 365일 뒤를 더한다
  - 날짜 비중: 축제에서 60일 멀어질 때마다 절반
  - 입력: 비교 동 전체의 공통 흐름(주성분 15개)을 더한다
  - 벌점: 이어진 날짜 5묶음 교차검증으로 고른다

사용 (저장소 폴더에서. <out>은 data/ 아래로, 공식 결과와 같은 폴더를 쓴다):
  uv run analysis/festival_effect_improved.py run     <out>                       축제마다 파일 하나로 저장. 다시 돌리면 이어서 계산
  uv run analysis/festival_effect_improved.py run     <out> --target cnt_offline  매출 대신 결제 건수를 예측
  ... score   <out> [--target cnt_offline]   가짜 축제 점수만 보기
  ... compare <out>   판정과 평균을 공식 결과와 비교. 공식 코드의 actual과 run이 끝나야 실행됨
  ... both    <out>   매출과 건수를 함께 보고 종합. 매출과 건수의 run이 끝나야 실행됨
입력 경로 옵션(--panel 등)과 --events는 festival_effect.py와 같다. 자세한 설명: analysis/FESTIVAL_EFFECT_IMPROVED.md
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
import time
from pathlib import Path

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"  # 창 여러 개를 동시에 계산하므로 창 하나는 스레드 하나만 쓴다

ap = argparse.ArgumentParser(epilog="그 밖의 옵션은 festival_effect.py로 넘긴다")
ap.add_argument("stage", choices=["run", "score", "compare", "both"])
ap.add_argument("out", type=Path)
ap.add_argument("--target", default="amt_offline")
ap.add_argument("--jobs", type=int, default=-1)
A, rest = ap.parse_known_args()
if A.stage in ["compare", "both"] and A.target != "amt_offline":
    sys.exit(f"{A.stage}에는 --target을 쓰지 않습니다")
# festival_effect는 불러올 때 명령줄을 읽고 데이터를 연다. 병렬 작업 프로세스도 이 값을 물려받는다
sys.argv = ["festival_effect.py", "score", str(A.out), "--target", A.target, *rest]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import festival_effect as F  # noqa: E402

D = pd.Timedelta
ALPHAS = np.logspace(-3, 3, 13)
HALF_LIFE, N_PC, BACK, POST = 60, 15, 365, 365
VARIANTS = {"개선": 8, "개선(29일 뒤부터)": 29}  # 축제가 끝나고 며칠 뒤 자료부터 배우나. 29일은 효과가 오래 이어질 때의 확인용
UNCLEAR = "효과 불분명"
MAIN_GROUPS = ["주말 단발형 (중심)", "전체"]


# ---------- 모델 ----------
def fit_all(X, y, w, Z):
    """가중 Ridge. 벌점 13가지의 예측을 한 번에 구한다."""
    w = w / w.mean()
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd[sd == 0] = 1
    ym, r = np.average(y, weights=w), np.sqrt(w)
    U, S, V = np.linalg.svd((X - mu) / sd * r[:, None], full_matrices=False)
    b = (S[:, None] / (S[:, None] ** 2 + ALPHAS)) * (U.T @ ((y - ym) * r))[:, None]
    return ((Z - mu) / sd) @ (V.T @ b) + ym


def ridge(X, y, w, Z):
    idx, err = np.arange(len(y)), np.zeros(len(ALPHAS))
    for v in np.array_split(idx, 5):
        t = np.setdiff1d(idx, v)
        err += ((fit_all(X[t], y[t], w[t], X[v]) - y[v][:, None]) ** 2).mean(0)
    return fit_all(X, y, w, Z)[:, err.argmin()]


def train_days(s, e, d, gap):
    lo = max(s - D(days=BACK), F.first_day[d])
    m = (F.DATES >= lo) & (F.DATES <= s - D(days=8))
    m |= (F.DATES >= e + D(days=gap)) & (F.DATES <= min(e + D(days=POST), F.last_day[d]))
    t = F.DATES[m & ~F.own_mask(d).values]
    return t[F.Y[d].loc[t].notna().values]


def run_one(ev, ptype, pid, d, s, e, donors):
    """한 창의 결과 행. window: fest(축제 기간) · before(앞 7일) · after(뒤 7일)."""
    if len(F.train_dates(s, d)) < F.MIN_TRAIN or F.Y.loc[s:e, d].isna().any():
        return []
    pr = F.DATES[(F.DATES >= s - D(days=7)) & (F.DATES <= e + D(days=7))]
    act, rows = np.expm1(F.Y.loc[pr, d].values), []
    for name, gap in VARIANTS.items():
        a, y, b = F.features(d, donors, train_days(s, e, d, gap), pr)
        X = pd.concat([a, b])
        dn = F.Y.loc[X.index, donors]
        dn = dn.loc[:, dn.notna().all().values]
        U, S, _ = np.linalg.svd(((dn - dn.mean()) / dn.std().replace(0, 1)).values, full_matrices=False)
        X = np.hstack([X.values.astype(float), U[:, :N_PC] * S[:N_PC]])
        far = np.maximum(np.maximum((s - a.index).days, (a.index - e).days), 0)
        p = np.expm1(ridge(X[:len(a)], y.values, 0.5 ** (np.asarray(far, float) / HALF_LIFE), X[len(a):]))
        for w, k in {"fest": (pr >= s) & (pr <= e), "before": pr < s, "after": pr > e}.items():
            rows.append({"event_id": ev, "ptype": ptype, "pid": pid, "model": name, "window": w, "n_train": len(a),
                         "actual_sum": act[k].sum(), "pred_sum": p[k].sum(), "e": np.log(act[k].sum() / p[k].sum())})
    return rows


# ---------- 저장 · 읽기 ----------
CORE = "".join(inspect.getsource(x) for x in [fit_all, ridge, train_days, run_one])
CORE += repr((ALPHAS.round(6).tolist(), HALF_LIFE, N_PC, BACK, POST, VARIANTS))
STAMP = {k: F.STAMP[k] for k in ["panel", "fest", "surge", "core", "keep_surge", "libs"]}
STAMP["improved"] = hashlib.sha256(CORE.encode()).hexdigest()[:16]
if F.A.target_file:
    STAMP["target_file"] = F.sha(F.A.target_file)


def folder(target):
    return A.out / f"improved_{target}"


def same_run(target):
    """같은 폴더에 다른 데이터 · 코드 · 옵션의 결과가 섞이지 않게 막는다."""
    path = folder(target) / "stamp.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in {**old, **STAMP} if old.get(k) != STAMP.get(k)]
        if diff:
            sys.exit(f"[{A.stage}] {folder(target)}의 결과와 {diff}가 다릅니다. 새 폴더를 쓰세요")
    elif A.stage == "run":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(STAMP, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        sys.exit(f"[{A.stage}] run을 먼저 돌리세요: {target}")


def load(target, events):
    same_run(target)
    miss = [ev for ev in events if not (folder(target) / f"{ev}.csv").exists()]
    if miss:
        sys.exit(f"{target} 계산이 덜 끝났습니다: {len(miss)}건 남음 (예: {miss[0]})")
    return pd.concat([pd.read_csv(folder(target) / f"{ev}.csv", dtype={"pid": str}) for ev in events])


def width(x):
    return x.quantile(0.95) - x.quantile(0.05)


# ---------- 단계 ----------
def stage_run(meta, events):
    same_run(A.target)
    t0 = time.time()
    with Parallel(n_jobs=A.jobs) as par:
        for i, ev in enumerate(events, 1):
            path = folder(A.target) / f"{ev}.csv"
            if path.exists():
                continue
            r = F.f.loc[ev]
            pool = F.donors_for(r.start, r.end, r.city)
            jobs = [(ev, "actual", r.main_dong, r.main_dong, r.start, r.end, pool)]
            jobs += [(ev, "spatial", x, x, r.start, r.end, [y for y in pool if F.city_of[y] != F.city_of[x]]) for x in pool]
            jobs += [(ev, "temporal", str(ts.date()), r.main_dong, ts, te, F.donors_for(ts, te, r.city))
                     for ts, te in F.temporal_windows(r)]
            out = pd.DataFrame([x for rr in par(delayed(run_one)(*j) for j in jobs) for x in rr])
            tmp = path.with_suffix(".tmp")
            out.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(path)  # 다 쓴 파일만 완료로 본다
            print(f"{i}/{len(events)} {ev}: {len(jobs)}개, 누적 {(time.time() - t0) / 60:.1f}분", flush=True)


def stage_score(meta, events):
    """가짜 축제 점수. 실제 축제의 효과는 내지 않는다."""
    x = load(A.target, events)
    x = x[(x.ptype == "spatial") & (x.window == "fest") & np.isfinite(x.e)]
    s = x.groupby(["event_id", "model"]).e.agg(width90=width, bias="mean", n="size").reset_index()
    print(f"{A.target}: 축제 {s.event_id.nunique()}건의 공간 위약 점수 평균 (로그)")
    print(s.assign(abs_bias=s.bias.abs()).groupby("model")[["width90", "abs_bias", "n"]].mean().round(4).to_string())


def stage_compare(meta, events):
    if not (A.out / "effects_amt_offline.csv").exists():
        sys.exit("공식 결과가 없습니다. festival_effect.py를 actual까지 먼저 돌리세요")
    F.same_run("compare")  # 공식 결과도 같은 입력으로 계산했는지 확인
    x = load("amt_offline", events)
    old = pd.read_csv(A.out / "effects_amt_offline.csv", index_col="event_id").loc[events]
    q = F.load_placebo(events)
    q = q[q.model == "ridge"].assign(model="공식")
    a = pd.read_csv(A.out / "actual_raw_amt_offline.csv")
    a = a[(a.model == "ridge") & a.event_id.isin(events)].assign(model="공식", ptype="actual")
    use = ["event_id", "ptype", "pid", "model", "window", "e"]
    x = pd.concat([x[np.isfinite(x.e)][use], q[use], a[use]])
    models, out, avg = ["공식", *VARIANTS], pd.DataFrame(index=events), []
    for m in models:
        z = x[x.model == m]
        for ev in events:
            g = z[(z.event_id == ev) & (z.window == "fest")]
            sp = g.e[g.ptype == "spatial"]
            j = F.judge(g.e[g.ptype == "actual"].iloc[0], sp, g.e[g.ptype == "temporal"])
            if j["verdict"] != UNCLEAR and np.sign(j["e_adj"]) != np.sign(old.check_e_adj[ev]):
                j["verdict"] = UNCLEAR  # 공식 계산의 확인용 모델(LightGBM)과 방향이 반대
            for c in ["e_adj", "lo90", "hi90"]:
                out.loc[ev, f"{m}_{c}"] = np.expm1(j[c])
            out.loc[ev, f"{m}_판정"] = j["verdict"]
            out.loc[ev, f"{m}_공간폭"] = width(sp)
        unit = {"fest": m, "before": f"{m} 앞 7일", "after": f"{m} 뒤 7일"}
        z = z.assign(unit=z.window.map(unit))
        avg.append(F.average_table(meta, z[z.ptype == "actual"], z[z.ptype == "spatial"]))
    avg = pd.concat(avg)
    out.to_csv(A.out / "improved_compare_events.csv", index_label="event_id", encoding="utf-8-sig")
    avg.to_csv(A.out / "improved_compare_average.csv", index=False, encoding="utf-8-sig")
    print("공식 판정을 다시 계산해 같은 축제:", int((out["공식_판정"] == old.verdict).sum()), "/", len(events))
    print(avg[avg.group.isin(MAIN_GROUPS)][["unit", "group", "n_events", "mean", "lo90", "hi90", "verdict"]].round(3).to_string(index=False))
    for m in models:
        print(m, out[f"{m}_판정"].value_counts().to_dict(), "공간 위약 90% 폭", round(out[f"{m}_공간폭"].mean(), 4))
    d = out[out[[f"{m}_판정" for m in models]].ne(UNCLEAR).any(axis=1)]
    print(d[[f"{m}_{c}" for m in models for c in ["e_adj", "판정"]]].round(3).to_string())


def label(a, c):
    """매출 판정 a와 건수 판정 c의 종합."""
    if a == c:
        return {"증가": "둘 다 증가", "감소": "둘 다 감소"}.get(a, "둘 다 불분명")
    if UNCLEAR not in (a, c):
        return "서로 반대"
    return f"매출만 {a}" if c == UNCLEAR else f"건수만 {c}"


def stage_both(meta, events):
    """매출과 건수를 같은 조건으로 판정한다. 건수에는 확인용 모델이 없어 매출도 그 조건을 뺀다."""
    key = ["event_id", "ptype", "pid", "model", "window"]
    x = pd.concat({n: load(t, events).set_index(key).e for n, t in [("매출", "amt_offline"), ("건수", "cnt_offline")]}, axis=1)
    print("매출과 건수가 짝이 안 맞는 행:", int((~np.isfinite(x)).any(axis=1).sum()), "/", len(x))
    x = x[np.isfinite(x).all(axis=1)]
    x["건당 금액"] = x["매출"] - x["건수"]
    x, units = x.reset_index(), ["매출", "건수", "건당 금액"]
    for m, gap in VARIANTS.items():
        z, out, fake = x[x.model == m], pd.DataFrame(index=events), []
        for ev in events:
            g = z[(z.event_id == ev) & (z.window == "fest")]
            sp, tp, a = g[g.ptype == "spatial"], g[g.ptype == "temporal"], g[g.ptype == "actual"].iloc[0]
            lab = {}
            for u in units:
                j = F.judge(a[u], sp[u], tp[u])
                for k in ["e_adj", "lo90", "hi90"]:
                    out.loc[ev, f"{u}_{k}"] = np.expm1(j[k])
                out.loc[ev, f"{u}_판정"] = j["verdict"]
                c = sp[u] - sp[u].mean()  # 가짜 축제에도 같은 구간을 적용해 우연히 나오는 비율을 구한다
                lab[u] = np.where(c > j["e_adj"] - j["lo90"], "증가", np.where(c < j["e_adj"] - j["hi90"], "감소", UNCLEAR))
            out.loc[ev, "종합"] = label(out.loc[ev, "매출_판정"], out.loc[ev, "건수_판정"])
            fake.append(pd.Series([label(p, q) for p, q in zip(lab["매출"], lab["건수"])]).value_counts(normalize=True))
        out.to_csv(A.out / f"improved_both_events_gap{gap}.csv", index_label="event_id", encoding="utf-8-sig")
        luck = pd.concat(fake, axis=1).fillna(0).mean(axis=1) * len(events)
        print(f"\n[{m}] 종합 (우연 = 가짜 축제에서 나온 비율 x {len(events)})")
        print(pd.DataFrame({"실제": out["종합"].value_counts(), "우연": luck.round(1)}).fillna(0).to_string())
        for u in units:
            print(u, out[f"{u}_판정"].value_counts().to_dict())
        long = z.melt(["event_id", "ptype", "pid", "window"], units, "unit", "e")
        long["unit"] += long.window.map({"fest": "", "before": " 앞 7일", "after": " 뒤 7일"})
        avg = F.average_table(meta, long[long.ptype == "actual"], long[long.ptype == "spatial"])
        avg.to_csv(A.out / f"improved_both_average_gap{gap}.csv", index=False, encoding="utf-8-sig")
        print(avg[avg.group.isin(MAIN_GROUPS)][["unit", "group", "n_events", "mean", "lo90", "hi90", "verdict"]].round(3).to_string(index=False))


if __name__ == "__main__":
    META = F.make_meta()
    {"run": stage_run, "score": stage_score, "compare": stage_compare, "both": stage_both}[A.stage](META, F.picked(META))
