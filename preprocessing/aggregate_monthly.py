"""경기도 카드소비 월별 zip을 월 × 행정동 × 업종 × 연령 × 성별로 집계한다.

사용: python preprocessing/aggregate_monthly.py --out data/processed/monthly data/raw/*.zip
"""
import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import polars as pl

CITIES = ['수원', '용인', '화성', '안산', '안양', '시흥', '하남', '광명', '포천', '부천', '이천', '과천']
SCHEMA = {
    'ta_ymd': pl.Utf8, 'admi_cty_no': pl.Utf8, 'card_tpbuz_cd': pl.Utf8,
    'sex': pl.Utf8, 'age': pl.Int32,
}
COLUMNS = [*SCHEMA, 'amt', 'cnt']
KEYS = ['admi_cty_no', 'card_tpbuz_cd', 'age', 'sex']


def find_city(name):
    """zip 안 파일 이름에서 시 이름을 찾는다. 깨진 한글과 #Uxxxx 표기도 처리한다."""
    try:
        name = name.encode('cp437').decode('utf-8')
    except UnicodeError:
        pass
    name = re.sub(r'#U([0-9a-fA-F]{4})', lambda m: chr(int(m[1], 16)), name)
    return next((c for c in CITIES if c in name), None)


def aggregate_csv(path, ym, city):
    # 2024년 12월 파일은 CP949지만 쓰는 열은 모두 ASCII라 utf8-lossy로 읽어도 값이 같다.
    df = pl.read_csv(path, columns=COLUMNS, schema_overrides=SCHEMA,
                     ignore_errors=True, encoding='utf8-lossy')
    return (
        df.drop_nulls(['admi_cty_no', 'card_tpbuz_cd', 'age', 'amt'])
        .filter(pl.col('ta_ymd').str.slice(0, 6) == ym)
        .group_by(KEYS).agg(pl.col('amt').sum(), pl.col('cnt').sum())
        .with_columns(pl.lit(city).alias('city'), pl.lit(ym).alias('ym'))
    )


def aggregate_zip(path, out_dir):
    """월 하나를 집계해 저장하고, 읽지 못한 파일의 오류 목록을 돌려준다."""
    ym = path.stem[-6:]
    parts, errors = [], []
    with zipfile.ZipFile(path) as zf, tempfile.TemporaryDirectory() as tmp:
        for info in zf.infolist():
            if info.is_dir():
                continue
            city = find_city(info.filename)
            if city is None:
                errors.append(f'{ym} 시 이름을 찾지 못함: {info.filename}')
                continue
            try:
                csv = Path(zf.extract(info, tmp))
                parts.append(aggregate_csv(csv, ym, city))
                csv.unlink()
            except (zipfile.BadZipFile, pl.exceptions.PolarsError) as e:
                errors.append(f'{ym} {city}: {e}')
    if parts:
        pl.concat(parts).sort(['city', *KEYS]).write_parquet(out_dir / f'{ym}.parquet')
    print(f'{ym}: {len(parts)}개 시, {sum(map(len, parts)):,}행', flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zips', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    errors = [e for z in args.zips for e in aggregate_zip(z, args.out)]
    for e in errors:
        print('오류:', e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
