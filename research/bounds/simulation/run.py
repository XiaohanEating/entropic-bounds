"""Paired interval widths and rolling forecasts. Run with a single writer."""
import hashlib,json,os,time,sys
from datetime import datetime,timezone
from channels import *
from scipy.special import xlogy
import scipy

METRICS='G B R wG wB wGB certG certB certGB magic saveG saveB'.split()
PRED='persist base entropy ordered base_minus_entropy persist_minus_base ordered_minus_entropy'.split()

def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lock():
    paths=[DATA,BASE/'protocol.md',*sorted((BASE/'simulation').glob('*.py'))]
    spec=dict(inputs={f.name:sha(f) for f in paths},versions=[sys.version,np.__version__,pl.__version__,scipy.__version__],
              threads=[os.environ[k] for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','POLARS_MAX_THREADS']],configs=CONFIGS)
    f=OUT/'lock.json'
    if f.exists():
        prev=json.loads(f.read_text())
        prev.pop('utc')
        assert prev==json.loads(json.dumps(spec))
    else:
        f.write_text(json.dumps(dict(**spec,utc=datetime.now(timezone.utc).isoformat()),indent=2))
def summarize(cube,cells,names):
    rng=np.random.default_rng(20261231)
    cfg=np.asarray(CONFIGS)
    bychip={c:np.flatnonzero([m.startswith(c+':') for m in cells]) for c in sorted({m.split(':')[0] for m in cells})}
    weights=np.zeros((2000,len(cells)))
    for ix in bychip.values():
        n=len(ix)
        length=int(np.ceil(np.cbrt(n)))
        st=rng.integers(0,n,size=(2000,int(np.ceil(n/length))))
        ids=((st[:,:,None]+np.arange(length))%n).reshape(2000,-1)[:,:n]
        for j,k in enumerate(ix):weights[:,k]=(ids==j).mean(1)/len(bychip)
    seq=np.stack([cube[cfg[:,3]==j].mean(0) for j in range(16,24)])
    each=np.stack([cube[:,ix].mean(1) for ix in bychip.values()])
    boot=np.einsum('bi,bj,ijk->bk',rng.multinomial(8,np.full(8,1/8),size=2000)/8,weights,seq,optimize=True)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    fmt=lambda x:dict(zip(names,x.tolist()))
    out=dict(mean=fmt(each.mean((0,1))),lo=fmt(lo),hi=fmt(hi),
             chip={chip:fmt(v.mean(0)) for chip,v in zip(bychip,each)})
    for j,k in enumerate(['depth','input','order','seed']):
        out[k]={str(v):fmt(each[:,cfg[:,j]==v].mean((0,1))) for v in np.unique(cfg[:,j])}
    return out

def pairing(df):
    index={(chip,np.datetime64(m,'M'),*g):i for i,(chip,m,*g) in enumerate(df[:,:6].iter_rows())}
    pairs=[(index[(chip,m-1,*g)],j,str(m)) for (chip,m,*g),j in index.items() if (chip,m-1,*g) in index]
    return (np.array(col) for col in zip(*pairs))
def forecast(rates,src,dst,months,R):
    u=rates[src]
    p=u/u.sum(1,keepdims=True)
    base=np.column_stack([np.ones(len(u)),R[src],u.sum(1),u.max(1),(u*u).sum(1)])
    features=[base,np.column_stack([base,-xlogy(p,p).sum(1)/np.log(2)]),np.column_stack([base,u])]
    y=R[dst]
    preds=[R[src]]
    for X in features:
        pred=np.full_like(y,np.nan)
        for m in np.unique(months)[1:]:
            train,test=months<m,months==m
            pred[test]=X[test]@np.linalg.lstsq(X[train],y[train],rcond=None)[0]
        preds.append(pred)
    return np.column_stack(preds)

def run():
    lock()
    start=time.perf_counter()
    report={}
    for kind in EDGES:
        df,total=graphs(kind)
        rates=df[:,6:].to_numpy()
        cells,idx=np.unique([a+':'+b for a,b in df[:,:2].iter_rows()],return_inverse=True)
        src,dst,months=pairing(df)
        test=months!=min(months)
        tcell,ti=np.unique(cells[idx[dst[test]]],return_inverse=True)
        df.write_parquet(OUT/f'{kind}.parquet')
        np.savez(OUT/f'{kind}_time.npz',src=src,dst=dst,test=test,months=months)
        report[kind]=dict(total=total,usable=len(df),unique=df.select('chip','a','b','c','d').unique().height,
                          n_cells=len(cells),n_test_months=len(tcell),pairs=len(dst),predicted=int(test.sum()),months=sorted(set(months)))
        # Each aggregate has one row per fixed device and calendar month.
        def group(x,ids):
            return np.stack([np.bincount(ids,weights=v)/np.bincount(ids) for v in x.T],axis=1)
        for noise in ('depol','phase'):
            key=kind+'_'+noise
            folder=OUT/key
            folder.mkdir(exist_ok=True)
            print(key,report[kind]['usable'],flush=True)
            checks=[]
            cubes=[]
            forecasts=[]
            for j,cfg in enumerate(CONFIGS):
                f=folder/f'{j:03}.npz'
                if not f.exists():
                    q=field(kind,cfg,rates,noise)
                    i=(j*127+7)%len(df)
                    err=abs(q[i]-convolution(kind,cfg,rates[i],noise)).max()
                    assert err<1e-12
                    full=np.stack([score(v) for v in readouts(q)])
                    one=full[1:4].mean(0)
                    moments=[]
                    for a in [full[0],one,full[-1]]:
                        moments.append(group(np.column_stack((a,a[:,3]-a[:,5],a[:,4]-a[:,5])),idx))
                    preds=forecast(rates,src,dst,months,one[:,2])
                    ae=abs(preds[test]-one[dst[test],2,None])
                    mae=group(np.column_stack((ae,ae[:,1]-ae[:,2],ae[:,0]-ae[:,1],ae[:,3]-ae[:,2])),ti)
                    assert np.isfinite(mae).all()
                    tmp=f.with_suffix('.work.npz')
                    np.savez_compressed(tmp,raw=full[:,:,:3],monthly=moments,mae=mae,predictions=preds[test],check=[i,err])
                    tmp.replace(f)
                with np.load(f) as data:
                    checks.append(data['check'])
                    cubes.append(data['monthly'])
                    forecasts.append(data['mae'])
            cube=np.stack(cubes)
            fore=np.stack(forecasts)
            np.savez_compressed(OUT/(key+'.npz'),cube=cube,cells=cells,metrics=METRICS,forecast=fore,target=tcell,predictors=PRED,checks=checks)
            result={name:summarize(cube[:,i],cells,METRICS) for i,name in enumerate(['none','one','all'])}
            result.update(forecast=summarize(fore,tcell,PRED),maxerr=float(np.max(checks,axis=0)[1]))
            report[kind][noise]=result
            print(result['one']['mean'],result['forecast']['mean'],time.perf_counter()-start,flush=True)
    (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':run()
