"""Recompute paired effects and crossed resampling directly from the stored results."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from archive import OUT
from run import lock

def measures(frame):
    r=np.sqrt(2.)
    y=frame['rom1'].to_numpy()-frame['rom0'].to_numpy()
    e=frame['en1'].to_numpy()-frame['en0'].to_numpy()
    def get(key,k):return frame[key+str(k)].to_numpy()
    def delta(key):
        return np.clip(r+get(key,1),1,r)-np.clip(r+get(key,0),1,r)
    gate,site,joint=[np.abs(delta(key)-y) for key in ('gate','site','joint')]
    expo=abs(get('exp',1)-get('exp',0)-y)
    oracle=np.minimum.reduce([abs(y),gate,site])
    eps=512*np.finfo(float).eps
    sign=np.where((abs(y)<=eps)|(abs(e)<=eps),0,np.sign(y)*np.sign(e))
    gap=get('gate',0)-get('joint',0)
    return dict(zero=abs(y),gate=gate,site=site,oracle=oracle,joint=joint,exp=expo,
                diff=gate-joint,vs_site=site-joint,vs_oracle=oracle-joint,vs_zero=abs(y)-joint,
                opposite=(sign<0),same=(sign>0),tie=(sign==0),abs_en=abs(e),
                gap=gap,nonadd=(gap>eps),win=(gate-joint>eps),loss=(joint-gate>eps),
                rom0=get('rom',0),clip=(r+get('joint',0)<1),signed=y)
def summary(channel,configs):
    paths=pl.read_csv(OUT/'paths.csv')
    cells,ids=np.unique(np.array([a+':'+b for a,b in paths.select('chip','month').iter_rows()]),return_inverse=True)
    chips=sorted({k.split(':')[0] for k in cells})
    months=[np.flatnonzero([k.startswith(chip) for k in cells]) for chip in chips]
    assert len(cells)==40 and sum(map(len,months))==len(cells)
    tab=[];count=np.bincount(ids)
    for cid in range(len(configs)):
        data=pl.read_parquet(OUT/channel/f'{cid:03}.parquet')
        assert data.height==paths.height
        m=measures(data);keys=list(m)
        tab.append(np.array([np.bincount(ids,weights=x)/count for x in m.values()]).T)
    tab=np.stack(tab)
    assert np.isfinite(tab).all()
    bychip=np.stack([tab[:,jj].mean(1) for jj in months])
    def fmt(x):return dict(zip(keys,x.tolist()))
    cfg=np.array(configs)
    rng=np.random.default_rng(20261219)
    # Array dimensions: seed, chip-month, metric. Paired designs remain together.
    seed=np.stack([tab[cfg[:,3]==j].mean(0) for j in range(8)])
    monthly=np.zeros((2000,len(cells)))
    for ix in months:
        n=len(ix);length=int(np.ceil(np.cbrt(n)))
        starts=rng.integers(0,n,size=(2000,int(np.ceil(n/length))))
        draws=((starts[:,:,None]+np.arange(length))%n).reshape(2000,-1)[:,:n]
        for k,idx in enumerate(ix):monthly[:,idx]=(draws==k).mean(1)/len(months)
    weights=rng.multinomial(8,np.full(8,1/8),size=2000)/8
    draws=np.einsum('bi,bj,ijk->bk',weights,monthly,seed,optimize=True)
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    out=dict(n=len(configs)*paths.height,avg=fmt(bychip.mean((0,1))),lower=fmt(lo),upper=fmt(hi),
             chip={k:fmt(x.mean(0)) for k,x in zip(chips,bychip)})
    for ix,title in enumerate(['rounds','inject','order','seed']):
        out[title]={str(k):fmt(bychip[:,cfg[:,ix]==k].mean((0,1))) for k in np.unique(cfg[:,ix])}
    np.savez_compressed(OUT/(channel+'_means.npz'),means=tab,labels=cells,keys=keys)
    return out
if __name__=='__main__':
    plan=lock()
    res={k:summary(k,plan['configs']) for k in plan['channels']}
    (OUT/'summary.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8')
    for name,stats in res.items():
        print(name,stats['n'])
        for k,v in stats['avg'].items():print(k,*(f'{a:.8g}' for a in [v,stats['lower'][k],stats['upper'][k]]))
