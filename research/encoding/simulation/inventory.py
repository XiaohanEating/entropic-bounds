"""Tabulate observation windows and layout counts. Preserve the source time resolution."""
from pathlib import Path
import argparse
import hashlib
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'qiskit-calibration-drift/data/train-00000-of-00001.parquet'
TABLE = ROOT / 'research/encoding/evidence/devices.csv'
RAW_SHA = '7d1006baaaa4dda2ca1d29a487bafcfef18a6f31ba57fb049a5d98c69a736dd3'
FIELDS = ['backend','property_family','property','qubit_a','qubit_b','value',
          'unit','is_failure_ceiling','observed_time','calibrated_time']


def inventory(source=DATA, export=None):
    if source == DATA:
        with source.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == RAW_SHA
    raw = pl.scan_parquet(source).select(FIELDS)
    if export:
        raw.sink_parquet(export, compression='zstd', compression_level=5, maintain_order=True)
    obs = pl.col('observed_time')
    summary = raw.group_by('backend').agg(
        obs.min().alias('first_utc'), obs.max().alias('last_utc'),
        obs.dt.strftime('%Y-%m').n_unique().alias('months'), pl.len().alias('records'),
        pl.col('property_family').is_in(['sx_error','cz_error']).sum().alias('sx_cz_rows')
    ).collect().rename({'backend':'chip'})
    paths = pl.read_csv(ROOT/'research/pilot/evidence/paths.csv')
    bounds = ROOT/'research/bounds/evidence'
    pairs = pl.read_csv(ROOT/'research/encoding/evidence/monthly/pairs.csv').with_columns(
        pl.col('cell').str.split(':').list.first().alias('chip'))
    for name, df in [('path3', paths), ('chain4',pl.read_parquet(bounds/'path.parquet')),
                     ('star4',pl.read_parquet(bounds/'star.parquet')), ('paired_paths',pairs)]:
        summary = summary.join(df.group_by('chip').len(name=name),on='chip',validate='1:1')
    assert summary.select('records','months','path3','chain4','star4','paired_paths').sum().row(0) == (
        39960868, 40, 8971, 10986, 1699, 7995)
    summary.sort('chip').write_csv(TABLE)
    print(TABLE.read_text(encoding='utf8'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DATA)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    inventory(args.source, args.export)
