"""Reconstruct the latest visible calibration for each site at month end."""
from pathlib import Path
import itertools
import json
import polars as pl
from polars import col as c
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DATA=ROOT/'qiskit-calibration-drift/data/train-00000-of-00001.parquet'
OUT=HERE/'evidence'
def manifest():
    data=pl.scan_parquet(DATA)
    ends=data.group_by('backend',c('observed_time').dt.strftime('%Y-%m').alias('month')).agg(
        c('observed_time').max().alias('asof')).sort('backend','month').collect()
    rows=data.filter(c('property_family').is_in(['sx_error','cz_error'])).select(
        'backend','property_family','qubit_a',c('qubit_b').fill_null(-1).cast(pl.Int64),
        'value','observed_time','calibrated_time','is_failure_ceiling').with_columns(
        pl.max_horizontal('observed_time','calibrated_time').alias('available'),
        pl.min_horizontal('qubit_a','qubit_b').alias('a'),pl.max_horizontal('qubit_a','qubit_b').alias('b')
    ).collect()
    records=[]; summary=[]; states=[]
    for name,g in rows.partition_by('backend',as_dict=True).items():
        chip=name[0]
        g=g.sort(['available','calibrated_time','qubit_a'])
        current={}
        stream=iter(g.select('a','b','calibrated_time','observed_time','value','is_failure_ceiling','available').iter_rows())
        row=next(stream,None)
        for _,month,at in ends.filter(c('backend')==chip).iter_rows():
            while row and row[-1]<=at:
                a,b,t,o,v,bad,_=row
                if (a,b) not in current or current[a,b][0]<t:
                    current[a,b]=(t,o,v,bad)
                elif current[a,b][0]==t and current[a,b][2]!=v:
                    raise ValueError('CZ directions disagree')
                row=next(stream,None)
            adj={}; valid={}
            for (a,b),(t,o,v,bad) in sorted(current.items()):
                states.append((chip,month,at,a,b,t,o,v,bad))
                if a>=0:
                    adj.setdefault(a,[]).append(b);adj.setdefault(b,[]).append(a)
                if not bad and v is not None:valid[a,b]=v
            n=ok=0
            for b in sorted(adj):
                for a,z in itertools.combinations(sorted(adj[b]),2):
                    n+=1
                    keys=[(-1,j) for j in (a,b,z)]+[tuple(sorted(k)) for k in [(a,b),(b,z)]]
                    if all(k in valid for k in keys):
                        records.append((chip,month,a,b,z,*[valid[k] for k in keys]))
                        ok+=1
            summary.append(dict(chip=chip,month=month,at=at.isoformat(),paths=n,usable=ok))
    return (pl.DataFrame(records,schema=['chip','month','a','b','c','sx0','sx1','sx2','left','right'],
                         orient='row').sort('chip','month','a','b','c'),summary,
            pl.DataFrame(states,schema=['chip','month','at','a','b','cal','obs','rate','ceiling'],orient='row'))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    paths,summary,states=manifest()
    paths.write_csv(OUT/'paths.csv')
    states.write_parquet(OUT/'states.parquet')
    (OUT/'coverage.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(pl.DataFrame(summary).group_by('chip').agg(pl.len(),pl.sum('paths','usable')))
    print(paths.height)
