"""기상청 API허브 호출 공통 함수. 인증키는 환경변수나 .env에서만 읽고, 출력과 캐시 파일에 남기지 않는다."""

import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://apihub.kma.go.kr/api/"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def get_key():
    """환경변수 KMA_API_KEY, 없으면 저장소 맨 위 .env의 KMA_API_KEY를 쓴다."""
    key = os.environ.get("KMA_API_KEY", "").strip()
    if not key and ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "KMA_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise SystemExit("인증키가 없습니다. 환경변수 KMA_API_KEY 또는 .env에 넣어 주세요 (.env.example 참고).")
    return key


def fetch(path, params, cache_file):
    """응답 원문을 돌려준다. cache_file이 있으면 API를 부르지 않는다."""
    if cache_file.exists() and cache_file.stat().st_size > 0:
        return cache_file.read_text(encoding="utf-8")

    key = get_key()
    url = BASE + path + "?" + urllib.parse.urlencode({**params, "authKey": key})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                raw = r.read()
            break
        except OSError as e:
            # 오류 메시지에 URL(인증키)이 섞일 수 있어 종류만 출력한다
            print(f"  재시도 {attempt + 1}: {cache_file.name} {type(e).__name__} {getattr(e, 'code', '')}")
            time.sleep(2 * (attempt + 1))
    else:
        raise SystemExit(f"호출 실패: {cache_file.name}")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp949", "replace")
    text = text.replace(key, "***")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(text, encoding="utf-8")
    time.sleep(0.15)
    return text
