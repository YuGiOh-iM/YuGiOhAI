# YuGiOhAI — 유희왕 팀 (AI)

iM Digital Banker Academy 팀 프로젝트 (2026-12-21 ~ 2027-01-04).
데이터: 신용카드 사용 내역 + 상권분석 데이터. 주제는 정해지면 적는다.

데이터 전처리 · EDA · 모델링 · 실험 기록.

## 작업 방식

1. `main`에서 브랜치를 딴다: `feat/기능`, `fix/버그`, `docs/문서`
2. PR 제목은 말머리로 시작한다: `feat: 무엇을 했는지` (feat · fix · docs · refactor · test · chore). 없으면 병합이 막힌다.
3. PR을 올리고 팀원 1명 승인 후 병합한다. `main`에 직접 push하지 않는다.
4. 병합하면 작업 브랜치는 자동으로 지워진다.

자세한 규칙: [팀 컨벤션](https://github.com/YuGiOh-iM/.github/blob/main/CONTRIBUTING.md)

## 주의

- 원본 데이터(카드 · 상권)는 **절대 커밋하지 않는다.** `.gitignore`가 막지만 `git status`로 한 번 더 본다.
- API 키 · 비밀번호는 `.env`에만 둔다. `.env.example`에 이름만 적는다.
