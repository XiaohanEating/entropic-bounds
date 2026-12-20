from pathlib import Path
import hashlib,json,sys,time,platform,os
from datetime import datetime,timezone
import numpy as np
import scipy
import polars as pl
from model import circuits,compile_circuit,predict,exact,blocks,rob,scale,R0
from archive import OUT,DATA,HERE,ROOT

def digest(f):
    with f.open('rb') as inp:return hashlib.file_digest(inp,'sha256').hexdigest()
def lock():
    src=[HERE/f for f in ['protocol.md','archive.py','model.py','run.py','validate.py','summary.py']]
    src+=[DATA,ROOT/'baseline/RoM-handbook-main/exputils/RoM/custom.py',ROOT/'baseline/RoM-handbook-main/data/Amat/Amat3.npz']
    src+=[OUT/k for k in ['paths.csv','coverage.json','states.parquet']]
    plan=dict(files={p.relative_to(ROOT).as_posix():digest(p) for p in src},
              configs=list(map(list,circuits())),channels=['depol','phase'],
              versions=[sys.version,platform.platform(),np.__version__,scipy.__version__,pl.__version__],
              threads={k:os.environ.get(k) for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','POLARS_MAX_THREADS']})
    f=OUT/'lock.json'
    if f.exists():
        old=json.loads(f.read_text('utf8'))
        old.pop('utc')
        if plan!=old:raise RuntimeError('Plan or inputs changed. Do not mix runs.')
    else:
        plan['utc']=datetime.now(timezone.utc).isoformat()
        with f.open('x',encoding='utf8') as fp:json.dump(plan,fp,indent=2)
    return plan
def exponential(rates,compiled,channel):
    hits,sites,_=compiled
    powers=np.eye(5,dtype=int)[sites].T@hits
    return rob(blocks(np.exp(-(rates*scale(channel))@powers)))
def run():
    plan=lock()
    df=pl.read_csv(OUT/'paths.csv')
    rates=df.select('sx0','sx1','sx2','left','right').to_numpy()
    both=np.vstack([rates,rates[:,[0,1,2,4,3]]])
    assert len(rates)==8971
    for channel in plan['channels']:
        start=time.perf_counter()
        dest=OUT/channel;dest.mkdir(exist_ok=True)
        for i,cfg in enumerate(plan['configs']):
            file=dest/f'{i:03}.parquet'
            if file.exists():continue
            c=compile_circuit(cfg,channel)
            slopes=predict(both,c,channel)
            approx=exponential(both,c,channel)
            eps=512*np.finfo(float).eps
            if np.max(np.diff(slopes,axis=1))>eps:raise ArithmeticError('convexity')
            values=exact(both,c,channel)
            if not np.all(np.isfinite(values)) or values[:,0].min()<1-eps or values[:,0].max()>R0+eps:
                raise ArithmeticError('state')
            out=np.column_stack([slopes,approx,values])
            names=['gate','site','joint','exp','rom','en']
            res=pl.DataFrame({k+suffix:arr[:,j] for arr,suffix in zip(np.split(out,2),['0','1']) for j,k in enumerate(names)})
            tmp=file.with_suffix('.tmp')
            res.write_parquet(tmp,compression='zstd')
            tmp.rename(file)
        print(channel,len(list(dest.glob('*.parquet'))),time.perf_counter()-start,flush=True)
if __name__=='__main__':run()
