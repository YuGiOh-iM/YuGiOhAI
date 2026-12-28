# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "torch==2.6.0", "transformers==4.57.6"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu124", marker = "sys_platform != 'darwin'" }
#
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# ///
"""축제 후기에서 좋았던 점과 아쉬웠던 점을 모델로 세는 코드 (최종 모델, YGO-EXP-51 · 55).

  1. select   : 글이 "그 축제에 직접 다녀온 후기"인지 모델이 가린다
  2. split    : 글을 문장으로 자르고, 축제 경험을 말할 만한 문장만 남긴다
  3. keywords : 문장마다 키워드 25개(좋았던 점 13, 아쉬웠던 점 12)가 있는지 모델이 붙인다
  4. summary  : 축제 회차별로 글 수를 세어 "긍정 우세 / 부정 우세 / 엇갈림"을 정한다

정답이 있는 글은 그 글을 빼고 학습한 모델로만 예측한다(글 단위 5겹).
매출 계산(festival_effect.py)과는 이어지지 않는다. 후기 결과를 매출 모델의 입력으로 쓰지 않는다.

사용 (저장소 폴더에서. <in>과 <out>은 data/ 아래로):
  uv run analysis/festival_reviews.py split    <in> <out>
  uv run analysis/festival_reviews.py select   <in> <out>   GPU 권장
  uv run analysis/festival_reviews.py keywords <in> <out>   GPU 권장. 학습 30번. 멈췄다 다시 돌리면 이어서 계산
  uv run analysis/festival_reviews.py summary  <in> <out>
입력 파일과 읽을 때 주의할 점: analysis/FESTIVAL_REVIEWS.md
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)

POLARITIES = ("긍정", "부정")
KEYWORDS = [tuple(k.split(":")) for k in [
    "긍정:공연·퍼레이드가 볼만함", "긍정:꽃·풍경이 예쁨", "긍정:날씨가 좋음", "긍정:먹거리가 맛있고 다양함",
    "긍정:무료이거나 가격 부담이 적음", "긍정:불꽃·드론쇼·야간 조명이 멋짐", "긍정:쉴 곳·화장실이 편함",
    "긍정:아이·가족과 즐기기 좋음", "긍정:안내·직원이 친절함", "긍정:요트·배 타기가 좋음",
    "긍정:전시·상영작이 볼만함", "긍정:주차·셔틀이 편함", "긍정:체험이 다양하고 재미있음",
    "부정:공연·체험이 취소되거나 부족함", "부정:길이 어둡거나 미끄러움", "부정:꽃이 없거나 덜 핌",
    "부정:더위·추위·바람", "부정:먹거리·가격이 아쉬움", "부정:비로 차질", "부정:사람 많음·긴 줄",
    "부정:안내·운영이 부족함", "부정:앉을 곳·그늘·화장실 부족", "부정:예약 마감·매진", "부정:주차가 어려움",
    "부정:차 막힘·교통 불편",
]]
SEEDS, FOLDS = (1, 2, 3), 5
SELECT_CUT = 0.3               # 후기로 볼 확률 기준. 결과를 본 뒤 0.7에서 낮춘 값이다
MIN_GOLD, MIN_F1 = 10, 0.40    # 정답이 이보다 적거나 교차 예측 F1이 이보다 낮은 키워드는 집계에서 뺀다
MIN_DOCS, ENOUGH_DOCS = 3, 10  # 3건 미만은 판정하지 않고, 10건 미만은 "(참고)"를 붙인다


@dataclass(frozen=True)
class Task:
    base: str
    epochs: int
    max_len: int
    weight_rare: bool  # 정답이 드문 키워드의 비중을 높인다


SELECT = Task("Copycats/koelectra-base-v3-generalized-sentiment-analysis", 5, 256, False)
KEYWORD = Task("monologg/koelectra-base-v3-discriminator", 15, 128, True)


# ---------- 파일 ----------
def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ---------- 문장 ----------
SENTENCE_END = re.compile(r"(요|다|음|죠|네|듯|ㅎ|ㅋ|ㅠ|까|임|함|용|[.!?~^)])\s*$")
VISIT = re.compile(
    r"다녀왔|다녀온|다녀와|갔다|갔는데|갔어|갔습|갔더|갔던|가봤|가 봤|방문했|방문하였|방문한 |구경했|구경하고|구경을 |"
    r"보고 왔|보고왔|왔어요|왔습니다|왔는데|왔다|도착|참가했|즐겼|봤어|봤습|봤는데|먹었|사 먹|사먹")
TOPIC = re.compile("|".join([
    r"주차|셔틀|교통|막혀|막히|막혔|버스|만차",
    r"푸드트럭|먹거리|음식|가격|비싸|비쌌|저렴|부침개|맛있|맛없",
    r"공연|체험|불꽃|드론|상영|행렬|퍼레이드|능행차|전시|부스|조명",
    r"사람이 많|사람이 너무|사람들이 많|사람 많|인파|붐비|북적|바글|줄이|줄을|대기|기다리|기다렸|복잡",
    r"화장실|그늘|쉼터|안내|의자|앉을|유모차|표지판|어두워|어둡|미끄",
    r"벚꽃이 안|꽃이 안|안 ?폈|안 ?핀|안 ?피|벚꽃 ?없|꽃이 없|비가 |날씨|더워|더웠|추웠|추워|바람이",
]))


def sentences(text):
    """블로그 글은 마침표가 없는 줄이 많아, 끝맺는 글자나 길이(110자)로 자른다."""
    buf = ""
    for line in text.split("\n"):
        for part in re.split(r"(?<=[.!?~])\s+", line):
            buf = (buf + " " + part).strip()
            if SENTENCE_END.search(part) or len(buf) > 110:
                yield buf
                buf = ""
    if buf:
        yield buf


def topic_sentences(text):
    """축제 경험을 말할 만한 낱말이 있는 8~220자 문장. 같은 문장은 한 번만."""
    return [s for s in dict.fromkeys(sentences(text)) if 8 <= len(s) <= 220 and TOPIC.search(s)]


# ---------- 모델 ----------
def encode(tokenizer, texts, max_len, device):
    """texts는 문장이거나 (축제 이름, 글) 짝이다. 짝은 뒤쪽만 자른다."""
    if isinstance(texts[0], tuple):
        first, second = map(list, zip(*texts))
        enc = tokenizer(first, second, padding=True, truncation="only_second", max_length=max_len, return_tensors="pt")
    else:
        enc = tokenizer(list(texts), padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def train_predict(task, texts, Y, targets, seed):
    """texts와 정답 Y로 학습하고 targets의 확률을 돌려준다."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(task.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        task.base, num_labels=Y.shape[1], ignore_mismatched_sizes=True).to(device)

    Y = torch.tensor(Y, dtype=torch.float32)
    weight = None
    if task.weight_rare:
        n = Y.sum(0)
        weight = ((len(Y) - n) / n.clamp(min=1)).sqrt().clamp(1, 10).to(device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)

    head = [p for n, p in model.named_parameters() if n.startswith("classifier")]
    body = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    opt = torch.optim.AdamW([dict(params=body, lr=3e-5, peak=3e-5), dict(params=head, lr=3e-4, peak=3e-4)],
                            weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    batch, step = 16, 0
    steps = task.epochs * ((len(texts) + batch - 1) // batch)
    model.train()
    for _ in range(task.epochs):
        order = torch.randperm(len(texts)).tolist()
        for i in range(0, len(order), batch):
            ix = order[i:i + batch]
            for g in opt.param_groups:  # 처음 10%는 올리고 그 뒤로 0까지 내린다
                g["lr"] = g["peak"] * min(1, (step + 1) / (steps * 0.1), (steps - step) / (steps * 0.9))
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(**encode(tokenizer, [texts[j] for j in ix], task.max_len, device)).logits
            loss = loss_fn(logits.float(), Y[ix].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1

    model.eval()
    size = [len(t[1]) if isinstance(t, tuple) else len(t) for t in targets]
    order = sorted(range(len(targets)), key=size.__getitem__)  # 길이가 비슷한 것끼리 묶어 빈칸을 줄인다
    P = np.zeros((len(targets), Y.shape[1]), np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), 32):
            ix = order[i:i + 32]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(**encode(tokenizer, [targets[j] for j in ix], task.max_len, device)).logits
            P[ix] = logits.float().sigmoid().cpu().numpy()
    del model, opt
    torch.cuda.empty_cache()
    return P


def cached(cache, task, texts, Y, targets, seed):
    """학습 하나의 결과를 저장해 두고 다시 돌릴 때 건너뛴다. 자료나 설정이 바뀌면 새로 학습한다."""
    key = json.dumps([asdict(task), texts, Y.tolist(), targets, seed], ensure_ascii=False)
    path = cache / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.npy"
    if path.exists():
        return np.load(path)
    start = time.time()
    P = train_predict(task, texts, Y, targets, seed)
    if not np.isfinite(P).all():
        sys.exit("예측에 숫자가 아닌 값이 있습니다")
    cache.mkdir(parents=True, exist_ok=True)
    np.save(path, P)
    print(f"  학습 {len(texts)}개, 예측 {len(targets)}개, 시드 {seed}: {time.time() - start:.0f}초", flush=True)
    return P


# ---------- 1. 후기 고르기 ----------
# 이름이 비슷한 다른 지역 행사가 섞이는 두 축제는 지역과 이름이 함께 나와야 통과한다
STRICT = {"수원문화재야행": r"수원.{0,8}야행|야행.{0,8}수원", "페스티벌광명": r"페스티벌\s*광명|광명.{0,3}페스티벌"}


def countable(post):
    """집계에 넣어도 되는 글인가. use가 0인 글은 고르기 모델의 학습에만 쓴다."""
    if post["use"] not in ("0", "1"):
        sys.exit(f"posts.csv의 use는 0이나 1이어야 합니다: {post['doc']}")
    pattern = STRICT.get(post["festival"][:-4])
    named = not pattern or re.search(pattern, post["title"]) or len(re.findall(pattern, post["body"])) >= 2
    return post["use"] == "1" and bool(named)


def post_text(post):
    """(축제 이름 연도, 제목 + 첫 두 문장 + 방문을 말하는 문장 6개 + 끝 두 문장)"""
    S = list(sentences(post["body"]))
    visit = [s for s in S if VISIT.search(s)][:6]
    parts = [post["title"], *[s[:150] for s in S[:2]], *[s[:150] for s in visit], *[s[:80] for s in S[-2:]]]
    return post["festival"][:-4] + " " + post["festival"][-4:], " ".join(parts)


def select(inp, out):
    posts = {r["doc"]: r for r in read(inp / "posts.csv")}
    gold = {r["doc"]: int(r["y"]) for r in read(inp / "post_labels.csv")}
    known, rest = list(gold), [d for d in posts if d not in gold]
    order = list(range(len(known)))
    random.Random(7).shuffle(order)
    fold = np.zeros(len(known), int)
    fold[order] = np.arange(len(known)) % FOLDS

    y = np.array([[gold[d]] for d in known], np.float32)
    X, Xr = [post_text(posts[d]) for d in known], [post_text(posts[d]) for d in rest]
    P, Pr = np.zeros(len(known)), np.zeros(len(rest))
    for k in range(FOLDS):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        for s in SEEDS:
            q = cached(out / "cache", SELECT, [X[i] for i in tr], y[tr], [X[i] for i in te] + Xr, s)[:, 0]
            P[te] += q[:len(te)] / len(SEEDS)
            Pr += q[len(te):] / (len(SEEDS) * FOLDS)
    rows = [dict(doc=d, festival=posts[d]["festival"], p=round(float(p), 4), label=gold.get(d, ""),
                 picked=int(p >= SELECT_CUT and countable(posts[d])))
            for d, p in zip(known + rest, np.concatenate([P, Pr]))]
    write(out / "select.csv", rows, ["doc", "festival", "p", "picked", "label"])
    a = [r for r in rows if r["label"] != "" and posts[r["doc"]]["use"] == "1"]
    hit = sum(r["picked"] and r["label"] for r in a)
    print(f"고른 글 {sum(r['picked'] for r in rows)}/{len(rows)}건 | 정답이 있는 집계 대상 {len(a)}건에서 "
          f"정밀도 {hit / max(1, sum(r['picked'] for r in a)):.3f}, 재현율 {hit / max(1, sum(r['label'] for r in a)):.3f}")


# ---------- 2. 문장 자르기 ----------
def split(inp, out):
    rows = [dict(doc=p["doc"], sentence=s) for p in read(inp / "posts.csv") for s in topic_sentences(p["body"])]
    write(out / "sentences.csv", rows, ["doc", "sentence"])
    print(f"문장 {len(rows)}개")


# ---------- 3. 키워드 붙이기 ----------
def parse_labels(text):
    keys = {tuple(t.split(":", 1)) for t in text.split("|") if t}
    if bad := {k for k in keys if k[0] not in POLARITIES}:
        sys.exit(f"긍정/부정이 아닌 정답: {bad}")
    return keys


def matrix(rows):
    return np.array([[k in r["y"] for k in KEYWORDS] for r in rows], np.float32).reshape(len(rows), len(KEYWORDS))


def counts(Y, Z):
    return np.array([(Y * Z).sum(), Z.sum(), Y.sum()], float)  # 맞힌 수, 붙인 수, 정답 수


def f1(c):
    return float(2 * c[0] / max(1e-9, c[1] + c[2]))


def thresholds(Y, P):
    """긍정 하나, 부정 하나. F1이 가장 높은 값을 쓰고, 같으면 0.5에 가까운 값을 쓴다."""
    t = np.zeros(len(KEYWORDS))
    for pol in POLARITIES:
        c = [i for i, k in enumerate(KEYWORDS) if k[0] == pol]
        t[c] = max(np.arange(0.05, 0.96, 0.05), key=lambda a: (f1(counts(Y[:, c], P[:, c] >= a)), -abs(a - 0.5)))
    return t


def doc_folds(docs):
    docs = sorted(set(docs))
    random.Random(11).shuffle(docs)
    return {d: i % FOLDS for i, d in enumerate(docs)}


def training_rows(main, extra, fold, k):
    """k겹을 채점할 때 배울 문장. 채점할 글의 문장과, 글은 달라도 글자가 같은 문장을 뺀다."""
    held = {r["sentence"] for r in main if fold[r["doc"]] == k}
    return [r for r in main + extra if fold[r["doc"]] != k and r["sentence"] not in held]


def predict_keywords(main, extra, items, fold, run):
    """extra 없이 배운 모델 3개와 함께 배운 모델 3개의 평균. run(texts, Y, targets, seed) -> 확률.

    돌려주는 값: main의 교차 예측, items의 예측. 정답이 있는 글은 그 글을 뺀 겹만, 처음 보는 글은 다섯 겹을 평균한다."""
    F = np.array([fold[r["doc"]] for r in main])
    G = np.array([fold.get(r["doc"], -1) for r in items])
    P_main, P_items = np.zeros((len(main), len(KEYWORDS))), np.zeros((len(items), len(KEYWORDS)))
    arms = [[], extra] if extra else [[]]
    n = len(arms) * len(SEEDS)
    for add in arms:
        for k in range(FOLDS):
            te, need = np.flatnonzero(F == k), np.flatnonzero((G == k) | (G == -1))
            tr = training_rows(main, add, fold, k)
            targets = [main[i]["sentence"] for i in te] + [items[i]["sentence"] for i in need]
            for s in SEEDS:
                q = run([r["sentence"] for r in tr], matrix(tr), targets, s)
                P_main[te] += q[:len(te)] / n
                P_items[need] += q[len(te):] / n * np.where(G[need] == -1, 1 / FOLDS, 1.0)[:, None]
    return P_main, P_items


def decide(main, items, P_main, P_items, fold):
    """확률을 예/아니요로 바꾼다. 겹마다 다른 겹의 정답으로 정한 기준값을 쓴다."""
    Y, F = matrix(main), np.array([fold[r["doc"]] for r in main])
    T = np.stack([thresholds(Y[F != k], P_main[F != k]) for k in range(FOLDS)])
    T_all = thresholds(Y, P_main)
    Z_main = (P_main >= T[F]).astype(np.float32)
    Z_items = np.array([p >= (T[fold[r["doc"]]] if r["doc"] in fold else T_all) for r, p in zip(items, P_items)])
    c = counts(Y, Z_main)
    per = {":".join(k): counts(Y[:, j], Z_main[:, j]) for j, k in enumerate(KEYWORDS)}
    trusted = [k for k, v in per.items() if v[2] >= MIN_GOLD and f1(v) >= MIN_F1]
    cv = dict(문장=len(main), 글=len(set(r["doc"] for r in main)), F1=round(f1(c), 4),
              정밀도=round(c[0] / max(1, c[1]), 4), 재현율=round(c[0] / max(1, c[2]), 4),
              키워드별_F1={k: round(f1(v), 3) for k, v in per.items()}, 집계에_쓰는_키워드=trusted)
    return Z_items, cv


def keywords(inp, out):
    rows = [dict(doc=r["doc"], sentence=r["sentence"], y=parse_labels(r["labels"]), round=r["round"])
            for r in read(inp / "labels.csv")]
    main, extra = [r for r in rows if r["round"] == "main"], [r for r in rows if r["round"] == "extra"]
    fold = doc_folds(r["doc"] for r in main)
    if len(main) + len(extra) != len(rows) or not {r["doc"] for r in extra} <= set(fold):
        sys.exit("round는 main이나 extra여야 하고, extra의 글은 main에도 있어야 합니다")
    if {r["sentence"] for r in main} & {r["sentence"] for r in extra}:
        sys.exit("main과 extra에 같은 문장이 있습니다")
    path = inp / "sentences.csv"
    items = [dict(doc=d, sentence=s) for d, s in sorted(
        {(r["doc"], r["sentence"]) for r in read(path if path.exists() else out / "sentences.csv")})]
    P_main, P_items = predict_keywords(main, extra, items, fold, lambda *a: cached(out / "cache", KEYWORD, *a))
    Z, cv = decide(main, items, P_main, P_items, fold)
    n = Counter((r["doc"], KEYWORDS[j]) for r, z in zip(items, Z) for j in np.flatnonzero(z))
    write(out / "keywords.csv",
          [dict(doc=d, polarity=k[0], keyword=k[1], sentences=v, used=int(":".join(k) in cv["집계에_쓰는_키워드"]))
           for (d, k), v in sorted(n.items())], ["doc", "polarity", "keyword", "sentences", "used"])
    (out / "cv.json").write_text(json.dumps(cv, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"교차 예측 F1 {cv['F1']}, 정밀도 {cv['정밀도']}, 재현율 {cv['재현율']} | "
          f"집계에 쓰는 키워드 {len(cv['집계에_쓰는_키워드'])}/{len(KEYWORDS)}개")


# ---------- 4. 회차별로 세기 ----------
def side(p, n):
    return "긍정 우세" if p > n and p >= 2 * n else "부정 우세" if n > p and n >= 2 * p else "엇갈림"


def verdict(c):
    """더 많은 쪽으로 세든 한쪽 평가만 있는 글로 세든 2배 이상 차이 날 때만 "우세"로 쓴다."""
    if c["docs"] < MIN_DOCS:
        return "글이 적어 판정 안 함"
    a, b = side(c["positive_lean"], c["negative_lean"]), side(c["positive_only"], c["negative_only"])
    return (a if a == b else "엇갈림") + ("" if c["docs"] >= ENOUGH_DOCS else "(참고)")


def tally(docs, found):
    """docs: 글 -> 회차, found: 글 -> {(긍정/부정, 키워드)}. 글 하나는 키워드마다 한 번만 센다."""
    F, K = defaultdict(Counter), Counter()
    for d, festival in docs.items():
        keys = found.get(d, set())
        p, n = (sum(k[0] == pol for k in keys) for pol in POLARITIES)
        c = F[festival]
        c["docs"] += 1
        c["positive_lean" if p > n else "negative_lean" if n > p else "tie" if p else "no_opinion"] += 1
        if p or n:
            c["mixed" if p and n else "positive_only" if p else "negative_only"] += 1
        for k in keys:
            K[festival, *k] += 1
    return F, K


def summary(inp, out):
    docs = {r["doc"]: r["festival"] for r in read(out / "select.csv") if r["picked"] == "1"}
    found = defaultdict(set)
    for r in read(out / "keywords.csv"):
        if r["used"] == "1":
            found[r["doc"]].add((r["polarity"], r["keyword"]))
    F, K = tally(docs, found)
    cols = ["docs", "positive_lean", "tie", "negative_lean", "no_opinion", "positive_only", "mixed", "negative_only"]
    write(out / "festival_polarity.csv",
          [dict(festival=f, **{k: c[k] for k in cols}, verdict=verdict(c))
           for f, c in sorted(F.items(), key=lambda x: (-x[1]["docs"], x[0]))], ["festival", *cols, "verdict"])
    write(out / "festival_keywords.csv",
          [dict(festival=f, polarity=p, keyword=k, docs=v)
           for (f, p, k), v in sorted(K.items(), key=lambda x: (*x[0][:2], -x[1], x[0][2]))],
          ["festival", "polarity", "keyword", "docs"])
    print(f"후기 {len(docs)}건, 회차 {len(F)}개, {ENOUGH_DOCS}건 이상 {sum(c['docs'] >= ENOUGH_DOCS for c in F.values())}개")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["split", "select", "keywords", "summary"])
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    A = ap.parse_args()
    {"split": split, "select": select, "keywords": keywords, "summary": summary}[A.stage](A.inp, A.out)
