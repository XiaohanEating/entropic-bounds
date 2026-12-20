"""Supplementary analysis on the same error probabilities with two input probes."""
from study import *
from crosscheck import verify_spectrum


def channel(q):
    p = q.sum(1)
    beta = np.maximum(0, 2*q.max(1)-p).sum(1)
    e = np.log2(1+beta)
    r = np.maximum(p,R0*np.maximum(abs(q[:,0]-q[:,3]),abs(q[:,1]-q[:,2]))).sum(1)
    lower = np.maximum(1.,R0*beta)
    upper = 1+(R0-1)*beta
    assert min((r-lower).min(),(upper-r).min()) >= -EPS
    return e, r, upper-lower


def run_paired():
    lock()
    df = pl.read_csv(OUT/'paths.csv')
    raw = df.select("sx0","sx1","sx2","left","right").to_numpy()
    cells, ids = np.unique([a+":"+b for a,b in df.select("chip","month").iter_rows()],return_inverse=True)
    counts = np.bincount(ids)
    summary = {}
    for ch in ["depol","phase"]:
        monthly = []
        for cid,cfg in enumerate(GRIDS):
            prob = joint(cfg,raw,ch)
            ref = pl.read_parquet(RESULT/ch/f"{cid:03}.parquet")
            e0,r0,w0 = channel(record(prob,"first"))
            e1,r1,w1 = channel(record(prob,"second"))
            for k,rom in enumerate([r0,r1]):
                np.testing.assert_allclose(rom,ref["rom"+str(k)].to_numpy(),rtol=0,atol=EPS)
            dr,de = r1-r0,e1-e0
            dh = (ref['H11']-ref['H10']).to_numpy()
            valid = (abs(dr)>EPS)&(abs(de)>EPS)
            conflict = valid & (np.sign(dr)!=np.sign(de))
            gain = valid & (abs(dh)>EPS)&(np.sign(dh)!=np.sign(de))
            stats = dict(opposite=conflict,same=valid&~conflict,tie=~valid,
                         lower_entropy_higher_en_lower_magic=gain&conflict,
                         abs_en=abs(de),rom_cost=np.where(conflict,abs(dr),0.),
                         max_width_mean=(w0+w1)/2,actual_h1_cost=abs(dr)*((dr*dh>0)&(abs(dh)>EPS)&(abs(dr)>EPS)))
            keys = list(stats)
            monthly.append(np.array([np.bincount(ids,weights=x)/counts for x in stats.values()]).T)
        cube = np.stack(monthly)
        res = aggregate(cube,cells,keys)
        summary[ch] = res
        print(ch,[(key,*(round(res[k][key],9) for k in ['mean','lo','hi'])) for key in keys])
        np.savez_compressed(RESULT/f"{ch}_paired.npz",cells=cells,keys=keys,cube=cube)
    b = 1/R0
    values = []
    for group in [[(1-b)/2,(1-b)/2],[0.,.5]]:
        tag = [b,1-b]
        prob = np.zeros((1,4,2))
        prob[0,3,:]=np.array(tag)*group
        prob[0,0,:]=np.array(tag)*(1-np.array(group))
        e,r,w = channel(prob)
        T = np.array([1,np.exp(1j*np.pi/4)])/R0
        rho = np.zeros((4,4),complex)
        for k,m in product(range(2),[0,3]):
            t = np.kron(local[m]@T,np.eye(2)[k])
            rho += prob[0,m,k]*np.outer(t,t.conj())
        value,res,dual=lp(rho)
        assert abs(r[0]-value)<1e-10
        values.append(dict(en=e[0],rom=r[0],lp=value,err=abs(value-r[0]),
                           Hmin=scores(prob)["Hinf"][0],Hsign=scores(prob)["Hsign"][0]))
    assert abs(values[1]["rom"]-values[0]["rom"]-(1-1/R0))<EPS
    summary["sharp_bound"] = values
    print(values)
    (RESULT/"paired.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run_paired()
