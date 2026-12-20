"""Recount the new certifications and independently test noisy-syndrome optimization."""
from pathlib import Path
import sys,json
import numpy as np
from scan import OUT,D,st,EPS,compile_powers,joint,scores
sys.path.insert(0,str(D/'theory'))
from check import enum

def bootstrap(cube,cells,first):
    rng=np.random.default_rng(20261231 if first==16 else 20261227)
    cw=np.zeros((2000,len(cells)))
    chips=sorted({s.split(':')[0] for s in cells})
    for chip in chips:
        ix=np.flatnonzero([s.startswith(chip+':') for s in cells])
        n=len(ix);l=int(np.ceil(np.cbrt(n)))
        starts=rng.integers(0,n,(2000,(n+l-1)//l))
        draw=((starts[:,:,None]+np.arange(l))%n).reshape(2000,-1)[:,:n]
        for j,i in enumerate(ix):cw[:,i]=(draw==j).mean(1)/len(chips)
    w=rng.multinomial(8,np.full(8,1/8),size=2000)/8
    return np.einsum('ij,ik,jkl->il',w,cw,cube.reshape(-1,8,len(cells),cube.shape[2]).mean(0),optimize=True)

def four():
    source=D.parent/'bounds/evidence'
    res={}
    for name in ('path_depol','path_phase','star_depol','star_phase'):
        z=np.load(source/(name+'.npz'))
        a=z['cube'][:,1]
        x=np.stack([a[:,:,8]-a[:,:,7],1-a[:,:,7],a[:,:,9]-a[:,:,7]],axis=2)
        df=st.pl.read_parquet(source/(name.split('_')[0]+'.parquet'))
        cells,ids=np.unique([a+':'+b for a,b in df[:,:2].iter_rows()],return_inverse=True)
        assert np.array_equal(cells,z['cells'])
        counts=np.bincount(ids)
        n=0
        for i in range(len(x)):
            path=source/name/f'{i:03}.npz'
            if path.exists():
                with np.load(path) as item:g,b,r=item['raw'][1:4].transpose(2,0,1)
            else:
                # The compact archive carries the calibration rows and all monthly
                # summaries. Rebuild large per-circuit arrays on demand in memory.
                sys.path.insert(0,str(D.parent/'bounds/simulation'))
                import channels as ch
                kind,noise=name.split('_')
                q=ch.field(kind,ch.CONFIGS[i],df[:,6:].to_numpy(),noise)
                g,b,r=np.stack([ch.score(v)[:,:3] for v in list(ch.readouts(q))[1:4]]).transpose(2,0,1)
            cert=(np.sqrt(2)*b<=1+1e-13)&(1+(2+np.sqrt(2))*b-4*g>1e-13)
            n+=int(cert.sum())
            assert abs(np.bincount(ids,weights=cert.mean(0))/counts-x[i,:,0]).max()<1e-12
        boot=bootstrap(x,cells,16)
        chips=sorted({c.split(':')[0] for c in cells})
        chip=np.stack([x[:,[s.startswith(c+':') for s in cells]].mean(1) for c in chips])
        u=chip.mean((0,1))
        res[name]=dict(cert=u[0],conditional=u[0]/u[1],among_true_missed=u[0]/u[2],
              ci=np.quantile(boot[:,0],[.025,.975]).tolist(),n=n,total=len(df)*192*3,
              chip=dict(zip(chips,chip[:,:,0].mean(1).tolist())),depth=chip[:,:,0].reshape(4,3,64).mean((0,2)).tolist())
    return res

def three():
    import polars as pl
    df=pl.read_csv(st.OUT/'paths.csv')
    rates=df[:,5:].to_numpy()
    cells,ids=np.unique([a+':'+b for a,b in df[:,:2].iter_rows()],return_inverse=True)
    counts=np.bincount(ids)
    refs=json.loads((OUT/'scan.json').read_text())
    ans={}
    for tag,model in [('depol','depol'),('eta_12','phase')]:
        z=np.load(OUT/(tag+'.npz'));data=z['cube'];names=z['names'].tolist()
        x=data[:,:,[names.index(k) for k in ['loss','conflict','conflict_cross','best_B_cost','no_BR']]]
        y=bootstrap(x,cells,8)
        boot=np.stack([y[:,0]/y[:,1],y[:,2]/y[:,1],y[:,3]/y[:,4]],axis=1)
        intervals=np.quantile(boot,[.025,.975],axis=0).T
        # Direct Bloch contractions using a different Pauli character table, all seven partitions.
        sens=[];worst=0.
        for i,cfg in enumerate(st.GRIDS):
            q=st.joint(cfg,rates,model)
            vals=enum(q,np.tile([1/np.sqrt(2),1/np.sqrt(2),0],(len(q),1)))
            g,b,e=vals.transpose(2,0,1)
            v=[]
            for eps in [EPS/8,EPS,8*EPS,1e-9,1e-6]:
                m=vals>=vals.max(1,keepdims=True)-eps
                no=~(m[:,:,1]&m[:,:,2]).any(1)
                v.append(np.bincount(ids,weights=no)/counts)
            worst=max(worst,abs(v[1]-data[i,:,names.index('no_BR')]).max())
            sens.append(np.stack(v,axis=1))
        levels=st.aggregate(np.stack(sens),cells,['eps_div8','eps','eps_x8','1e-9','1e-6'])
        m=refs[tag]['mean']
        ans[tag]=dict(ci=intervals.tolist(),cost_if_disjoint=m['best_B_cost']/m['no_BR'],sensitivity=levels['mean'],max_month_gap=worst)
    return ans
if __name__=='__main__':
    result=dict(four=four(),three=three())
    print(json.dumps(result,indent=2))
    (OUT/'verification.json').write_text(json.dumps(result,indent=2))
