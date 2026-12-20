"""Independent density evolution, full stabilizer LP and partial transpose."""
import json,sys
from itertools import product
import numpy as np
from scipy.sparse import load_npz
import polars as pl
from archive import OUT, ROOT
from model import gates,local,I,Z,OPS,kron,circuits
rom=ROOT/'baseline/RoM-handbook-main'
sys.path.insert(0,str(rom))
from exputils.RoM.custom import calculate_RoM_custom

def density(cfg,rates,channel):
    vec=[np.array([1,0],complex)]*3
    vec[cfg[1]]=np.array([1,np.exp(1j*np.pi/4)])/np.sqrt(2)
    psi=kron(vec)
    rho=np.outer(psi,psi.conj())
    for u,j in gates(cfg):
        rho=u@rho@u.conj().T
        parts=[j] if j<3 else [j-3,j-2]
        d=2**len(parts)
        if channel=='depol':
            choices=[local if k in parts else [I] for k in range(3)]
            paulis=[kron(v) for v in product(*choices)]
            prob=rates[j]*d/(d-1)
        else:
            paulis=[kron([Z if k in parts else I for k in range(3)])]
            prob=rates[j]*(d+1)/d
        rho=(1-prob)*rho+prob*sum(p@rho@p for p in paulis)/len(paulis)
    return rho

def validate():
    df=pl.read_csv(OUT/'paths.csv')
    rates=df.select('sx0','sx1','sx2','left','right').to_numpy()
    mat=load_npz(rom/'data/Amat/Amat3.npz')
    results=[]
    for ci,channel in enumerate(['depol','phase']):
        for j,chip in enumerate(sorted(df['chip'].unique())):
            ids=np.flatnonzero(df['chip'].to_numpy()==chip)
            for k,depth in enumerate([1,2,4]):
                idx=ids[(len(ids)*(k+1))//4]
                cid=k*48+((j+k)%3)*16+((j+ci)%2)*8+j
                cfg=list(circuits())[cid]
                assert cfg[0]==depth
                r=pl.read_parquet(OUT/channel/f'{cid:03}.parquet').row(idx.item(),named=True)
                for layout in [0,1]:
                    vals=rates[idx].copy()
                    if layout: vals[[3,4]]=vals[[4,3]]
                    rho=density(cfg,vals,channel)
                    target=np.einsum('pij,ji->p',OPS,rho).real
                    value,x=calculate_RoM_custom(mat,target,method='scipy')
                    en=np.log2(np.linalg.norm(rho.reshape([2]*6).swapaxes(1,4).reshape(8,8),ord='nuc'))
                    results.append([channel,chip,cid,int(idx),layout,value,en,abs(value-r['rom'+str(layout)]),
                                    abs(en-r['en'+str(layout)]),np.max(abs(mat@x-target))])
    out=pl.DataFrame(results,schema=['channel','chip','cid','path','layout','lp','trace','rom_err','en_err','residual'],orient='row')
    out.write_csv(OUT/'independent.csv')
    print(out.height,out.select(pl.max('rom_err','en_err','residual')))
if __name__=='__main__':validate()
