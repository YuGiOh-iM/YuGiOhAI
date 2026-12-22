# preprocessing — 카드 데이터 전처리

## aggregate_monthly.py

경기도 카드소비 월별 zip을 **월 × 행정동 × 업종 × 연령 × 성별**로 집계해 월마다 parquet 하나로 저장합니다. 12/21 탐색 분석(EDA)에 쓴 집계입니다.

```
pip install polars
python preprocessing/aggregate_monthly.py --out data/processed/monthly 카드소비_zip_폴더/*.zip
```

- zip 파일 이름은 `202412.zip`처럼 연월 6자리로 끝나야 합니다.
- 읽지 못한 시는 결과에서 빠지고, 오류를 출력한 뒤 종료 코드 1로 끝납니다. 처음 받은 2024년 10월 zip은 용인 파일이 손상돼 여기에 걸립니다.
- 날짜와 시간대는 남지 않습니다. 축제 효과 분석에 쓰는 일별 집계는 이 스크립트로 만들 수 없습니다.
- 결과 파일은 커밋하지 않습니다.
