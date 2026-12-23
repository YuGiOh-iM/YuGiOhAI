"""
분석 대상 80회차 축제 방문 후기 URL 목록 수집 스크립트 (카카오/다음 검색 오픈 API)
- 입력: unified_master_data/master_festivals.csv (status == '분석 대상', 80회차)
- 인증: 워크스페이스 루트 .env의 KAKAO_REST_API_KEY (절대 커밋 금지)
- 카카오 데브톡 정책 준수:
  - 검색 API 응답의 제목·요약문은 저장하지 않고, 원문 확인용 URL 메타데이터
    (event_id, channel, pub_date, url)만 추출합니다.
  - 실제 본문 감성분석은 원문 페이지에서 네이버 후기와 동일 기준으로 수행합니다.
  - 매출 예측 모델 입력으로 사용하지 않고, 결과 해석 보조용으로만 활용합니다.
"""

from __future__ import annotations

import csv
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"
FESTIVALS_PATH = BASE_DIR / "unified_master_data" / "master_festivals.csv"
OUT_DIR = BASE_DIR / "review_data"
OUT_CSV = OUT_DIR / "kakao_review_urls_80festivals.csv"

CHANNELS = [
    ("blog", "https://dapi.kakao.com/v2/search/blog", 3),   # up to 150 per query
    ("cafe", "https://dapi.kakao.com/v2/search/cafe", 2),   # up to 100 per query
]


def load_env(path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def fetch_kakao(url_base: str, query: str, api_key: str, page: int = 1, size: int = 50) -> dict:
    qs = urllib.parse.urlencode({"query": query, "sort": "accuracy", "page": page, "size": size})
    req = urllib.request.Request(
        f"{url_base}?{qs}",
        headers={"Authorization": f"KakaoAK {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_queries(city: str, name: str, year: str) -> list[str]:
    q1 = f"{year} {name} 후기"
    if city in name:
        q2 = f"{name} {year} 주차 먹거리"
    else:
        q2 = f"{city} {name} {year} 후기"
    return [q1, q2]


def main():
    env = load_env(ENV_PATH)
    key = env.get("KAKAO_REST_API_KEY", "")
    if not key or "여기에_" in key:
        raise SystemExit("ERROR: .env에 KAKAO_REST_API_KEY를 먼저 입력해 주세요.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fests = []
    with open(FESTIVALS_PATH, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["status"] == "분석 대상":
                fests.append(r)

    rows = []
    seen = set()
    api_calls = 0

    for fest in fests:
        ev = fest["event_id"]
        s_str = fest["start"]
        e60_str = (datetime.strptime(fest["end"], "%Y-%m-%d") + timedelta(days=60)).strftime("%Y-%m-%d")
        queries = build_queries(fest["city"], fest["name"], fest["year"])

        for ch, url_base, max_pages in CHANNELS:
            for q in queries:
                for pg in range(1, max_pages + 1):
                    api_calls += 1
                    try:
                        data = fetch_kakao(url_base, q, key, page=pg, size=50)
                    except Exception:
                        break
                    docs = data.get("documents", [])
                    if not docs:
                        break
                    for d in docs:
                        url = (d.get("url") or "").strip()
                        dt_raw = (d.get("datetime") or "")[:10]
                        if not url or not dt_raw or not (s_str <= dt_raw <= e60_str):
                            continue
                        dedup_key = (ev, url)
                        if dedup_key in seen:
                            continue
                        seen.add(dedup_key)
                        rows.append(
                            {
                                "event_id": ev,
                                "channel": ch,
                                "pub_date": dt_raw,
                                "url": url,
                            }
                        )
                    if data.get("meta", {}).get("is_end", True):
                        break
                    time.sleep(0.06)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["event_id", "channel", "pub_date", "url"])
        w.writeheader()
        w.writerows(rows)

    print(f"Done: {len(rows):,} URLs across {len(fests)} festivals ({api_calls} API calls) -> {OUT_CSV}")


if __name__ == "__main__":
    main()
