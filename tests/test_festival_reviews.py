"""analysis/festival_reviews.py 테스트. 문장은 모두 지어낸 것이고, 모델을 내려받거나 학습하지 않는다.

실행 (저장소 폴더에서): uv run tests/test_festival_reviews.py
"""
# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "pytest"]
# ///
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import festival_reviews as R  # noqa: E402

GOOD, BAD = ("긍정", "날씨가 좋음"), ("부정", "주차가 어려움")


def make_rows(n_docs=20):
    """글마다 문장 3개: 좋은 말, 아쉬운 말, 평가 없는 말"""
    rows = []
    for d in range(n_docs):
        for s, y in [(f"{d}번째 날씨가 좋았어요", {GOOD}), (f"{d}번째 주차가 힘들었어요", {BAD}), (f"{d}번째 안내문이에요", set())]:
            rows.append(dict(doc=f"글{d:02}", sentence=s, y=y))
    return rows


def oracle(texts, Y, targets, seed):
    """문장을 보고 정답 확률을 돌려주는 가짜 모델"""
    P = np.full((len(targets), len(R.KEYWORDS)), 0.1)
    for i, t in enumerate(targets):
        P[i, R.KEYWORDS.index(GOOD)] = 0.9 if "날씨" in t else 0.1
        P[i, R.KEYWORDS.index(BAD)] = 0.8 if "주차" in t else 0.1
    return P


def test_keyword_list():
    assert len(R.KEYWORDS) == len(set(R.KEYWORDS)) == 25
    assert {k[0] for k in R.KEYWORDS} == set(R.POLARITIES)


def test_topic_sentences():
    text = "주차가 너무 힘들었어요\n그냥 걸었어요\n공연이 재미있었어요. 주차가 너무 힘들었어요"
    assert R.topic_sentences(text) == ["주차가 너무 힘들었어요", "공연이 재미있었어요."]


def test_countable_blocks_other_city_and_training_only_posts():
    post = dict(use="1", festival="수원문화재야행2023", title="전주 문화재야행", body="전주 야행에 다녀왔어요")
    assert not R.countable(post)
    assert R.countable({**post, "title": "수원 문화재야행 후기"})
    assert R.countable({**post, "festival": "대부포도축제2023"})
    assert not R.countable({**post, "festival": "대부포도축제2023", "use": "0"})


def test_training_never_sees_scored_post_or_same_sentence():
    main = make_rows()
    main.append(dict(doc="글19", sentence=main[0]["sentence"], y={GOOD}))  # 다른 글에 글자가 같은 문장
    extra = [dict(doc="글00", sentence="0번째 추가 문장", y=set())]
    fold = R.doc_folds(r["doc"] for r in main)
    for k in range(R.FOLDS):
        tr = R.training_rows(main, extra, fold, k)
        held = [r for r in main if fold[r["doc"]] == k]
        assert not {r["doc"] for r in tr} & {r["doc"] for r in held}
        assert not {r["sentence"] for r in tr} & {r["sentence"] for r in held}


def test_predict_uses_only_held_out_fold_for_labelled_posts():
    main = make_rows()
    fold = R.doc_folds(r["doc"] for r in main)
    items = [dict(doc="글00", sentence="0번째 날씨가 좋았어요"), dict(doc="새글", sentence="날씨가 좋았어요")]
    seen = []

    def run(texts, Y, targets, seed):
        assert not set(texts) & set(targets)  # 채점하거나 집계할 문장을 배우지 않는다
        seen.append((len(texts), seed))
        return np.ones((len(targets), len(R.KEYWORDS)))

    extra = [dict(doc="글00", sentence="0번째 추가 문장", y=set())]
    P_main, P_items = R.predict_keywords(main, extra, items, fold, run)
    assert len(seen) == 2 * R.FOLDS * len(R.SEEDS)
    np.testing.assert_allclose(P_main, 1)  # 모델 6개의 평균이라 비중의 합이 1이어야 한다
    np.testing.assert_allclose(P_items, 1)


def test_decide_recovers_labels_and_drops_rare_keywords():
    main = make_rows()
    fold = R.doc_folds(r["doc"] for r in main)
    items = [dict(doc="새글", sentence="날씨가 좋았어요"), dict(doc="새글", sentence="주차가 힘들었어요")]
    Z, cv = R.decide(main, items, *R.predict_keywords(main, [], items, fold, oracle), fold)
    assert cv["F1"] == 1
    assert cv["집계에_쓰는_키워드"] == [":".join(GOOD), ":".join(BAD)]
    assert [[R.KEYWORDS[j] for j in np.flatnonzero(z)] for z in Z] == [[GOOD], [BAD]]


@pytest.mark.parametrize("n, good, bad, expected", [
    (2, 2, 0, "글이 적어 판정 안 함"),
    (9, 8, 1, "긍정 우세(참고)"),
    (12, 8, 4, "긍정 우세"),
    (12, 7, 5, "엇갈림"),
    (12, 3, 9, "부정 우세"),
])
def test_verdict(n, good, bad, expected):
    docs = {i: "가시축제2024" for i in range(n)}
    found = {i: {GOOD} if i < good else {BAD} for i in range(good + bad)}
    F, K = R.tally(docs, found)
    assert R.verdict(F["가시축제2024"]) == expected
    assert K["가시축제2024", *GOOD] == good


def test_verdict_needs_both_counts_to_agree():
    c = dict(docs=12, positive_lean=8, negative_lean=2, positive_only=3, negative_only=2)
    assert R.verdict(c) == "엇갈림"


def test_years_are_not_merged():
    F, _ = R.tally({"a": "가시축제2023", "b": "가시축제2024"}, {})
    assert {k: c["docs"] for k, c in F.items()} == {"가시축제2023": 1, "가시축제2024": 1}


def test_all_stages(tmp_path, monkeypatch):
    """split → select → keywords → summary를 파일로 이어 돌린다. 학습만 가짜 모델로 바꾼다."""
    calls = []

    def fake(task, texts, Y, targets, seed):
        calls.append(seed)
        if task is R.SELECT:
            return np.array([[0.9 if "다녀왔" in body else 0.1] for _, body in targets], np.float32)
        return oracle(texts, Y, targets, seed).astype(np.float32)

    monkeypatch.setattr(R, "train_predict", fake)
    inp, out = tmp_path / "in", tmp_path / "out"
    posts = []
    for i in range(40):
        visit = i % 4 != 3
        body = f"{i}번째 가시축제에 다녀왔어요\n{i}번째 날씨가 좋았어요" if visit else f"{i}번째 가시축제 안내문\n날씨 정보예요"
        posts.append(dict(doc=f"글{i:02}", festival="가시축제2023" if i % 2 else "가시축제2024", title="가시축제", body=body, y=int(visit), use=int(i != 0)))
    R.write(inp / "posts.csv", posts, ["doc", "festival", "title", "body", "use"])
    R.write(inp / "post_labels.csv", posts[:20], ["doc", "y"])
    labels = [dict(r, labels="|".join(":".join(k) for k in r["y"]), round="main") for r in make_rows()]
    R.write(inp / "labels.csv", labels, ["doc", "sentence", "labels", "round"])

    for stage in [R.split, R.select, R.keywords, R.summary]:
        stage(inp, out)
    result = {r["festival"]: r for r in R.read(out / "festival_polarity.csv")}
    assert {k: (r["docs"], r["positive_only"], r["verdict"]) for k, r in result.items()} == {
        "가시축제2024": ("19", "19", "긍정 우세"), "가시축제2023": ("10", "10", "긍정 우세")}
    assert [r["keyword"] for r in R.read(out / "festival_keywords.csv")] == ["날씨가 좋음"] * 2
    n = len(calls)
    assert n == 2 * R.FOLDS * len(R.SEEDS)
    R.select(inp, out)
    R.keywords(inp, out)
    assert len(calls) == n  # 다시 돌리면 저장해 둔 예측을 쓴다


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
