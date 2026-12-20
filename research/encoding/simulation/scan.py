"""Noise bias and coarsening of the observed two-bit syndrome, not the latent Pauli."""
from pathlib import Path
import sys,json,time,hashlib,itertools
import numpy as np
import polars as pl
D=Path(__file__).resolve().parents[1]
OUT=D/'evidence'
sys.path.insert(0,str(D.parent/'entropy'))
import study as st
T=np.sqrt(2.)
EPS=st.EPS
GRID=[('depol',1/3,1/15)]+[(f'eta_{j:02}',u,u) for j,u in enumerate(sorted(set([i/10 for i in range(11)]+[1/15,1/3])))]
# Singletons 00,01,10,11 and projections on first, second and parity.
MASK=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[0,1,0,1],[0,0,1,1],[0,1,1,0]],float)
def compile_powers(cfg):
    inject=cfg[1]
    a,b=sorted(set(range(3))-{inject})
    v=[]
    for p,mask in itertools.product(st.local,range(4)):
        factors=[st.I]*3
        factors[inject]=p
        if mask&1:factors[a]=st.Z
        if mask&2:factors[b]=st.Z
        v.append(st.kron(factors))
    v=np.stack(v)
    out=np.zeros((5,2,16),int)
    for u,pos in st.gates(cfg):
        v=u@v@u.conj().T
        z=st.kron([st.Z if i in st.SITE[pos] else st.I for i in range(3)])
        anti=lambda a:abs(v@a-a@v).max((1,2))>1
        active=np.logical_or.reduce([anti(st.gate(p,i)) for i in st.SITE[pos] for p in (st.X,st.Z)])
        odd=anti(z)
        out[pos,0]+=active&~odd
        out[pos,1]+=odd
    return out
def joint(rates,powr,u,v):
    prod=np.ones((len(rates),16))
    for j in range(5):
        dim,eta=(2,u) if j<3 else (4,v)
        p=rates[:,j,None]*(dim+1)/dim
        for odd in (0,1):
            f=odd*eta+(dim*dim/2-odd)*(1-eta)/(dim*dim-2)
            a=1-2*p*f
            count=powr[j,odd]
            if count.max():
                prod*=np.column_stack([a**k for k in range(count.max()+1)])[:,count]
    q=(prod@st.TRANSFORM).reshape(-1,4,4)
    assert q.min()>-EPS and abs(q.sum((1,2))-1).max()<EPS
    return np.maximum(q,0)
def scores(q):
    g=b=r=0.
    sums=q.sum(2)
    for z in (q@MASK.T,sums[:,:,None]-q@MASK.T):
        a=z.max(1);w=z.sum(1)
        g=g+a
        b=b+np.maximum(0,2*a-w)
        r=r+np.maximum(w,T*np.maximum(abs(z[:,0]-z[:,3]),abs(z[:,1]-z[:,2])))
    return g,b,r
def statistics(g,b,r):
    dr=r[:,5]-r[:,4]; de=np.log2(1+b[:,5])-np.log2(1+b[:,4])
    conflict=(abs(dr)>EPS)&(abs(de)>EPS)&(dr*de<0)
    split=(np.minimum(r[:,4],r[:,5])<=1+EPS)&(np.maximum(r[:,4],r[:,5])>1+EPS)
    mg=g>=g.max(1)[:,None]-EPS
    mb=b>=b.max(1)[:,None]-EPS
    mr=r>=r.max(1)[:,None]-EPS
    rgap=r.max(1)-np.where(mb,r,0).max(1)
    x,y=g[:,4:6],b[:,4:6]
    low=np.maximum(1,T*y)
    more=1+np.maximum(0,1+(2+T)*y-4*x)
    high=1+(T-1)*y
    avg=lambda a:a.mean(1)
    ok=(low<=1+EPS)&(more>1+EPS)
    return dict(conflict=conflict,loss=abs(dr)*conflict,cross=split,conflict_cross=split&conflict,
                magic_absent=avg(r[:,4:6]<=1+EPS),wB=avg(high-low),wGB=avg(high-more),cert=avg(ok),
                no_GB=~(mg&mb).any(1),no_BR=~(mb&mr).any(1),no_all=~(mg&mb&mr).any(1),
                best_B_cost=rgap,gain_R=r.max(1)-r[:,4:6].max(1),
                parity_best=mr[:,6],max_R=r.max(1))
def run():
    paths=st.OUT/'paths.csv'
    files=[paths,Path(st.__file__),Path(__file__),D/'protocol.md',D.parent/'pilot/model.py']
    lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    f=OUT/'scan.lock'
    if f.exists():assert json.loads(f.read_text())==lock
    else:f.write_text(json.dumps(lock,indent=2))
    df=pl.read_csv(paths)
    rates=df[:,5:].to_numpy()
    chips,months=df['chip'].to_numpy(),df['month'].to_numpy()
    cells,ids=np.unique([a+':'+b for a,b in zip(chips,months)],return_inverse=True)
    counts=np.bincount(ids)
    weight=np.zeros(len(df))
    for chip in np.unique(chips):
        ix=chips==chip
        weight[ix]=1/(4*len(np.unique(months[ix]))*counts[ids[ix]]*len(st.GRIDS))
    powers=[compile_powers(c) for c in st.GRIDS]
    reference=json.loads((st.RESULT/'paired.json').read_text())
    result={}
    t=time.perf_counter()
    for name,u,v in GRID:
        save=OUT/(name+'.npz')
        if not save.exists():
            monthly=[];lost=[];weights=[];ixs=[];worst=0.
            for cid,powr in enumerate(powers):
                q=joint(rates,powr,u,v)
                if name=='depol' or v==1:
                    err=abs(q-st.joint(st.GRIDS[cid],rates,'depol' if name=='depol' else 'phase')).max()
                    worst=max(err,worst);assert err<EPS
                g,b,r=scores(q)
                metrics=statistics(g,b,r)
                conflict=metrics['conflict']
                lost.append(metrics['loss'][conflict]);weights.append(weight[conflict])
                ixs.append(np.flatnonzero(conflict)+cid*len(df))
                monthly.append(np.array([np.bincount(ids,weights=a)/counts for a in metrics.values()]).T)
                if cid==0:print(name,'first config',time.perf_counter()-t,flush=True)
            tmp=save.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,cube=monthly,names=list(metrics),cells=cells,loss=np.concatenate(lost),w=np.concatenate(weights),ix=np.concatenate(ixs),maxerr=worst)
            tmp.replace(save)
        with np.load(save) as d:
            stat=st.aggregate(d['cube'],cells,d['names'].tolist())
            loss=d['loss']; w=d['w']
            order=np.argsort(loss)
            quantiles=[.5,.90,.95,.99,1.]
            qloss=loss[order][np.searchsorted(np.cumsum(w[order])/np.cumsum(w[order])[-1],quantiles)]
            a=stat['mean']
            assert abs(a['conflict']-w.sum())<1e-12
            if name=='depol' or v==1:
                ref=reference['depol' if name=='depol' else 'phase']['mean']
                assert max(abs(a['conflict']-ref['opposite']),abs(a['loss']-ref['rom_cost']))<1e-12
            stat.update(name=name,eta1=u,eta2=v,quantiles=qloss.tolist(),n_conflict=len(w),
                        conditional_loss=a['loss']/a['conflict'],rel_width=1-a['wGB']/a['wB'],
                        conditional_cross=a['conflict_cross']/a['conflict'],maxerr=float(d['maxerr']))
            result[name]=stat
            print(name,stat['conditional_loss'],a['no_BR'],time.perf_counter()-t,flush=True)
    (OUT/'scan.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    pl.DataFrame([{**r['mean'],**{k:r[k] for k in ['name','eta1','eta2','conditional_loss','rel_width','conditional_cross']}} for r in result.values()]).write_csv(OUT/'bias.csv')
if __name__=='__main__':run()
