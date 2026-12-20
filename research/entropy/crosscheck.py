"""Independent bounds, asymmetric example and weighted audit on saved paired data."""
from pathlib import Path
from itertools import permutations, product
import json
import numpy as np
from scipy.special import xlogy
import polars as pl
from study import RESULT, OUT, I, X, Z, lp, R0, EPS, GRIDS, joint, density, gates


def verify_spectrum():
    # Complete grid on a 4-simplex of label probabilities with denominator 32.
    q = np.array([(a,b,c,32-a-b-c) for a,b,c in product(range(33),repeat=3)
                  if a+b+c <= 32],dtype=float)/32
    s = np.sort(q,axis=1)[:,::-1]
    a,b,c,d = s.T
    results = []
    for order in permutations(range(4)):
        i,x,y,z = s[:,order].T
        results.append(np.maximum(1.,(abs(i+x-y-z)+abs(i-x+y-z))/R0))
    low = np.maximum(1.,R0*(a-b))
    high = np.maximum(1.,R0*(a-d))
    err = max(abs(np.min(results,axis=0)-low).max(),abs(np.max(results,axis=0)-high).max())
    assert err<EPS
    assert (low>=np.maximum(1.,R0*(2*a-1))-EPS).all() and (high<=np.maximum(1.,R0*a)+EPS).all()
    return dict(vectors=len(q),assignments=len(results),error=err)


def asymmetric():
    T = np.array([1,np.exp(1j*np.pi/4)])/R0
    bell = np.array([1,0,0,1])/R0
    output = []
    for kept,missed,op,r in [("X",1/6,Z,1/4),("Z",1/4,X,1/6)]:
        other = X if kept=="X" else Z
        def state(ket,identity):
            rho = np.zeros((2*len(ket),)*2,complex)
            for i,j in product(range(2),repeat=2):
                U = np.linalg.matrix_power(other,i) @ np.linalg.matrix_power(op,j)
                branch = np.kron(identity,U) @ ket
                vec = np.kron(branch,np.eye(2)[i])
                rho += np.outer(vec,vec.conj())*[1-r,r][i]*[1-missed,missed][j]
            return rho
        m = state(T,np.eye(1))
        pair = state(bell,I)
        v,res,dual = lp(m)
        e = np.log2(np.linalg.norm(pair.reshape(2,4,2,4).transpose(2,1,0,3).reshape(8,8),ord='nuc'))
        p = np.array([missed,1-missed])
        assert abs(v-max(1.,R0*(1-missed*(1+(kept=='X')))))<1e-10
        assert abs(e-np.log2(2-2*missed))<EPS
        output.append(dict(keep=kept,unseen=missed,H1=-xlogy(p,p).sum()/np.log(2),
                           bell_en=e,rom=v,residual=res,dual=dual))
    return output


def bell_identity(cfg, rates, channel):
    # Direct propagation of a reference Bell pair through a physical circuit.
    a,b = sorted(set(range(3))-{cfg[1]})
    psi = np.zeros(16,complex)
    psi[0] = psi[8+2**(2-cfg[1])] = 1/R0
    rho = np.outer(psi,psi.conj())
    paulis = [I,X,1j*X@Z,Z]
    for u,j in gates(cfg):
        U = np.kron(I,u)
        rho = U @ rho @ U.conj().T
        parts = [j] if j<3 else [j-3,j-2]
        dim = 2**len(parts)
        if channel=='phase':
            ps = [np.kron(np.kron(*p[:2]),p[2]) for p in [[Z if k in parts else I for k in range(3)]]]
            prob = rates[j]*(dim+1)/dim
        else:
            ps = [np.kron(np.kron(*p[:2]),p[2]) for p in product(*[paulis if k in parts else [I] for k in range(3)])]
            prob = rates[j]*dim/(dim-1)
        rho = (1-prob)*rho+prob*sum(np.kron(I,p)@rho@np.kron(I,p) for p in ps)/len(ps)
    for u,_ in reversed(list(gates(cfg))):
        U = np.kron(I,u)
        rho = U.conj().T @ rho @ U
    dist = np.zeros((4,4))
    for k,j in product(range(4),repeat=2):
        tag = j%2*2**(2-a)+j//2*2**(2-b)
        vec = np.zeros(16,complex)
        vec[tag]=vec[tag+8+2**(2-cfg[1])]=1/R0
        op = [I]*3
        op[cfg[1]]=paulis[k]
        vec = np.kron(I,np.kron(np.kron(*op[:2]),op[2]))@vec
        dist[k,j] = np.vdot(vec,rho@vec).real
    return np.max(abs(dist-joint(cfg,rates[None,:],channel)[0]))


def archive_audit():
    df = pl.read_csv(OUT/'paths.csv')
    weights = np.zeros(len(df))
    for g in df['chip'].unique():
        chip = (df['chip']==g).to_numpy()
        months = df['month'].to_numpy()
        for m in set(months[chip]):
            sel = chip & (months==m)
            weights[sel] = 1/(4*len(set(months[chip]))*sel.sum())
    references = json.loads((RESULT/'summary.json').read_text())
    checks = pl.read_csv(RESULT/'checks.csv').filter(pl.col('keep')=='first')
    out = {}
    raw = df.select('sx0','sx1','sx2','left','right').to_numpy()
    for ch in ('depol','phase'):
        bell = max(bell_identity(GRIDS[i],raw[k],ch) for i,k in checks.filter(pl.col('channel')==ch).select('cid','row').iter_rows())
        assert bell < EPS
        values = []
        n = 0
        for cid in range(len(GRIDS)):
            table = pl.read_parquet(RESULT/ch/f'{cid:03}.parquet')
            n += len(table)
            assert np.isfinite(table.to_numpy()).all()
            r = (table['rom1']-table['rom0']).to_numpy()
            h = (table['H11']-table['H10']).to_numpy()
            wrong = ((r>EPS)&(h>EPS))|((r< -EPS)&(h< -EPS))
            values.append([weights@wrong,weights@abs(r),weights@(wrong*abs(r))])
        assert n==1291824
        diff = abs(np.mean(values,axis=0)-[references[ch]['mean'][key] for key in ['H1_wrong','abs_delta','H1_regret']]).max()
        assert diff < EPS
        out[ch] = dict(pairs=n,mean_error=diff,full_distribution_error=bell,checks=len(checks)//2)
    return out


if __name__=="__main__":
    result = dict(bounds=verify_spectrum(),asymmetric=asymmetric(),audit=archive_audit())
    print(result)
    (RESULT/"crosscheck.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
