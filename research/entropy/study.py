"""Physical error records and Magic, with bit order I X Y Z for logical Pauli labels."""
from pathlib import Path
import hashlib, json, sys, time
from itertools import product
from datetime import datetime, timezone
import numpy as np
import polars as pl
from scipy.special import xlogy
from scipy.sparse import load_npz, hstack
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
sys.path.insert(0, str(PILOT))
from model import I, X, Y, Z, local, gates, kron, SITE, gate, scale, R0, compile_circuit, exact
from run import lock
from validate import density
from archive import ROOT, OUT

RESULT = HERE / "evidence"
FILES = ROOT / "baseline/RoM-handbook-main/data/Amat"
GRIDS = list(product([1, 2, 4], range(3), range(2), range(8, 16)))
EPS = 512 * np.finfo(float).eps
SIGNS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
WALSH = np.array([[(-1)**((i & j).bit_count()) for j in range(4)] for i in range(4)])
TRANSFORM = np.kron(SIGNS, WALSH) / 16
KEEP = {"none": [0,0,0,0], "first": [0,1,0,1], "second": [0,0,1,1], "both": [0,1,2,3]}


def joint(cfg, rates, channel):
    """Fourier inversion of 16 error characters. No state observables as inputs."""
    inject = cfg[1]
    a, b = [i for i in range(3) if i != inject]
    ops = []
    for logical, mask in product(local, range(4)):
        v = [I, I, I]
        v[inject] = logical
        v[a] = Z if mask & 1 else I
        v[b] = Z if mask & 2 else I
        ops.append(kron(v))
    ops = np.stack(ops)
    powers = np.zeros((5, 16), dtype=int)
    for u, j in gates(cfg):
        ops = u @ ops @ u.conj().T
        if channel == "depol":
            checks = [gate(p,k) for k in SITE[j] for p in (X,Z)]
        else:
            assert channel == "phase"
            checks = [kron([Z if k in SITE[j] else I for k in range(3)])]
        powers[j] += np.logical_or.reduce([np.abs(ops @ q - q @ ops).max((1,2)) > 1 for q in checks])
    coeff = np.ones((len(rates), 16))
    for j in range(5):
        coeff *= (1 - rates[:, j, None]*scale(channel)[j])**powers[j]
    q = (coeff @ TRANSFORM).reshape(-1,4,4)
    if q.min() < -EPS:
        raise ArithmeticError("negative probability")
    # Independent Pauli errors with strictly positive local probabilities.
    # The accessible labels form the span of the allowed elementary faults.
    reachable = np.all(TRANSFORM[:, powers.sum(0)==0] > 0, axis=1)
    if np.all(rates > 0):
        assert np.max(np.abs(q.reshape(-1,16)[:,~reachable]),initial=0.) <= EPS
        q.reshape(-1,16)[:,~reachable] = 0.
    q = np.clip(q, 0., 1.)
    np.testing.assert_allclose(q.sum((1,2)), 1., atol=EPS, rtol=0)
    return q/q.sum((1,2),keepdims=True)


def record(q, name):
    k = KEEP[name]
    return q @ np.eye(max(k)+1)[k]


def scores(q):
    p = q.sum(1)
    signs = np.einsum("al,nlk->nak", SIGNS[1:3], q)
    guess = (p/2 + np.abs(signs).sum(1)/4)
    g = guess.sum(1)
    cond = lambda v: np.divide(v,p,out=np.zeros_like(v),where=p>0)
    h = -np.log2(np.where(p>0,cond(guess),1.))
    r = (p*np.maximum(1., R0*(2*np.exp2(-h)-1))).sum(1)
    # Independent evaluation from the two antipodal pairs.
    pair = np.maximum(abs(q[:,0]-q[:,3]),abs(q[:,1]-q[:,2]))
    oracle = np.maximum(p,R0*pair).sum(1)
    np.testing.assert_allclose(r,oracle,atol=EPS,rtol=0)
    low = np.maximum(1.,R0*(2*g-1))
    high = 1+(R0-1)*(2*g-1)
    assert np.min(r-low) >= -EPS and np.min(high-r) >= -EPS
    h1 = (xlogy(p,p).sum(1)-xlogy(q,q).sum((1,2)))/np.log(2)
    return dict(H1=h1,H2=-2*np.log2(np.sqrt((q*q).sum(1)).sum(1)),
                Hinf=-np.log2(q.max(1).sum(1)), Hsign=-np.log2(g), rom=r,
                lower=low,upper=high,err=abs(oracle-r))


def statistics(s, t):
    delta = s["rom"]-t["rom"]
    result = dict(abs_delta=abs(delta),random_regret=abs(delta)/2,
                  first_gain=delta,lower_slack=(s["rom"]-s["lower"]+t["rom"]-t["lower"])/2)
    for mode in ("H1","H2","Hinf","Hsign"):
        diff = t[mode]-s[mode]
        opposite = np.sign(diff)*np.sign(delta)<0
        for factor in (1, .125, 8):
            tol = EPS*factor
            changed = abs(delta)>tol
            decided = changed & (abs(diff)>tol)
            wrong = decided & opposite
            if factor == 1:
                result[mode+"_wrong"] = wrong
                result[mode+"_correct"] = decided & ~opposite
                result[mode+"_unresolved"] = changed & ~decided
                result["same_rom"] = ~changed
                result[mode+"_regret"] = abs(delta)*(wrong+.5*(changed & ~decided))
            else:
                result[mode+"_wrong_"+str(factor)] = wrong
    return result


def direct_rho(cfg, rates, ch, which):
    state = density(cfg,rates,ch)
    for u,_ in reversed(list(gates(cfg))):
        state = u.conj().T @ state @ u
    i = cfg[1]
    x,y = sorted(set(range(3))-{i})
    perm = [i,x,y] if which == "first" else [i,y,x]
    return np.trace(state.reshape([2]*6).transpose(perm+[j+3 for j in perm]),axis1=2,axis2=5).reshape(4,4)


def lp(rho):
    k = int(np.log2(len(rho)))
    mats = [np.kron(np.kron(*p[:2]),p[2]) if k==3 else np.kron(*p) if k==2 else p[0]
            for p in product(local,repeat=k)]
    mat = load_npz(FILES/f"Amat{k}.npz")
    v = np.einsum("pij,ji->p",mats,rho).real
    ans = linprog(np.ones(2*mat.shape[1]),A_eq=hstack((mat,-mat)),b_eq=v,method="highs-ds",
                  options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
    if not ans.success:
        raise ArithmeticError(ans.message)
    return ans.fun, np.max(abs(ans.con)), np.max(abs(mat.T @ ans.eqlin.marginals))-1


def examples():
    # Build with physical X and Z gates, trace erased records and solve by full LP.
    T = np.array([1,np.exp(1j*np.pi/4)])/R0
    bell = np.array([1,0,0,1])/R0
    rows = []
    for q in [0,1/8,(1-1/R0)/2,1/6,1/4,1-1/R0,.5]:
        for keep,index in KEEP.items():
            n = max(index)+1
            psi = np.zeros((2*n,2*n), complex)
            choi = np.zeros((4*n,4*n), complex)
            dist = np.zeros((1,4,n))
            for x,z in product(range(2),repeat=2):
                w = q**(x+z)*(1-q)**(2-x-z)
                m = np.linalg.matrix_power(X,x) @ np.linalg.matrix_power(Z,z)
                tag = np.eye(n)[index[x+2*z]]
                dist[0,[[0,3],[1,2]][x][z],index[x+2*z]] += w
                pure = np.kron(m@T,tag)
                pair = np.kron(np.kron(I,m)@bell,tag)
                psi += w*np.outer(pure,pure.conj())
                choi += w*np.outer(pair,pair.conj())
            v,res,dual = lp(psi)
            en = np.log2(np.linalg.norm(choi.reshape(2,2*n,2,2*n).swapaxes(0,2).reshape(4*n,4*n),ord="nuc"))
            info = scores(dist)
            theory = dict(none=max(1.,(1-2*q)*(1-q)*R0),first=max(1.,R0*(1-2*q)),
                          second=max(1.,R0*(1-q)),both=R0)[keep]
            assert max(abs(theory-v),abs(theory-info["rom"][0]),res,dual)<1e-9
            if keep in ("first","second"):
                assert abs(en-np.log2(2-2*q)) < EPS
            rows.append(dict(q=q,keep=keep,**{s:y[0] for s,y in info.items()},
                             theory=theory,lp=v,lp_err=abs(theory-v),residual=res,dual=dual,bell_en=en))
    for name,pairs in [("spread",[.25,.25]),("concentrated",[0.,.5])]:
        d = np.zeros((1,4,2))
        d[0,3] = np.array(pairs)/2
        d[0,0] = .5-d[0,3]
        rho = np.zeros((4,4),complex)
        for k,m in product(range(2),[0,3]):
            pure = np.kron(local[m]@T,np.eye(2)[k])
            rho += d[0,m,k]*np.outer(pure,pure.conj())
        v,res,dual = lp(rho)
        info = scores(d)
        theory = 1. if name=="spread" else (R0+1)/2
        assert max(abs(theory-v),abs(theory-info["rom"][0]),res,dual)<1e-9
        rows.append(dict(q=.25,keep=name,**{s:y[0] for s,y in info.items()},
                         theory=theory,lp=v,lp_err=abs(theory-v),residual=res,dual=dual,bell_en=None))
    return pl.DataFrame(rows)


def aggregate(cube, cells, keys):
    rng = np.random.default_rng(20261227)
    months = {chip:np.flatnonzero([m.startswith(chip) for m in cells]) for chip in sorted({s.split(":")[0] for s in cells})}
    cfg = np.array(GRIDS)
    bychip = np.stack([cube[:,ix].mean(1) for ix in months.values()])
    seed = np.stack([cube[cfg[:,3]==j].mean(0) for j in range(8,16)])
    monthly = np.zeros((2000,len(cells)))
    for ix in months.values():
        n = len(ix)
        length = int(np.ceil(np.cbrt(n)))
        start = rng.integers(0,n,size=(2000,int(np.ceil(n/length))))
        draws = ((start[:,:,None]+np.arange(length))%n).reshape(2000,-1)[:,:n]
        for j,k in enumerate(ix):
            monthly[:,k] = (draws==j).mean(1)/len(months)
    weights = rng.multinomial(8,np.full(8,1/8),size=2000)/8
    bootstrap = np.einsum("bi,bj,ijk->bk",weights,monthly,seed,optimize=True)
    lo,hi = np.quantile(bootstrap,[.025,.975],axis=0)
    fmt = lambda x: dict(zip(keys,x.tolist()))
    res = dict(mean=fmt(bychip.mean((0,1))),lo=fmt(lo),hi=fmt(hi),
               chips={chip:fmt(v.mean(0)) for chip,v in zip(months,bychip)})
    for j,field in enumerate(("rounds","injection","order","seed")):
        res[field] = {str(k):fmt(bychip[:,cfg[:,j]==k].mean((0,1))) for k in np.unique(cfg[:,j])}
    return res


def run():
    old = lock()
    RESULT.mkdir(exist_ok=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = [Path(__file__),HERE/"问题与检验.md",OUT/"lock.json",FILES/"Amat1.npz",FILES/"Amat2.npz"]
    manifest = dict(inputs={p.name:sha(p) for p in files},configs=GRIDS,versions=old["versions"],threads=old["threads"])
    path = RESULT/"lock.json"
    if path.exists():
        saved = json.loads(path.read_text())
        saved.pop("utc")
        assert saved == json.loads(json.dumps(manifest)), "inputs changed"
    else:
        path.write_text(json.dumps(dict(**manifest,utc=datetime.now(timezone.utc).isoformat()),indent=2))
    start = time.perf_counter()
    toy = examples()
    toy.write_csv(RESULT/"examples.csv")
    df = pl.read_csv(OUT/"paths.csv")
    rates = df.select("sx0","sx1","sx2","left","right").to_numpy()
    cells, ids = np.unique([a+":"+b for a,b in df.select("chip","month").iter_rows()],return_inverse=True)
    counts = np.bincount(ids)
    assert len(cells)==40 and len(df)==8971
    checks = []
    summary = {}
    for ch in old["channels"]:
        folder = RESULT/ch
        folder.mkdir(exist_ok=True)
        monthly = []
        check = {}
        for j,chip in enumerate(sorted(set(df["chip"]))):
            ix = np.flatnonzero(df["chip"].to_numpy()==chip)
            for k,depth in enumerate((1,2,4)):
                cid = GRIDS.index((depth,(k+j)%3,j%2,8+j+k))
                check[cid] = int(ix[len(ix)//2])
        worst = 0.
        for cid,cfg in enumerate(GRIDS):
            raw = joint(cfg,rates,ch)
            first,second = [scores(record(raw,o)) for o in ("first","second")]
            full = scores(raw)["rom"]
            erased = scores(record(raw,"none"))["rom"]
            ref = exact(rates,compile_circuit(cfg,ch),ch,False)
            worst = max(worst,abs(full-ref).max())
            assert worst<EPS and np.min(np.minimum(first["rom"],second["rom"])-erased)>=-EPS
            assert np.min(full-np.maximum(first["rom"],second["rom"]))>=-EPS
            if cid in check:
                i = check[cid]
                for keep,info in zip(("first","second"),(first,second)):
                    v,res,dual = lp(direct_rho(cfg,rates[i],ch,keep))
                    err = abs(v-info["rom"][i])
                    assert max(err,res,dual)<1e-9
                    checks.append(dict(channel=ch,cid=cid,row=i,keep=keep,lp=v,err=err,residual=res,dual=dual))
            stats = statistics(first,second)
            keys = list(stats)
            monthly.append(np.array([np.bincount(ids,weights=x)/counts for x in stats.values()]).T)
            data = pl.DataFrame({k+str(j):v for j,info in enumerate((first,second)) for k,v in info.items()
                                 if k in ("H1","H2","Hinf","Hsign","rom")})
            data.write_parquet(folder/f"{cid:03}.parquet",compression="zstd")
        cube = np.stack(monthly)
        assert np.isfinite(cube).all()
        summary[ch] = dict(aggregate(cube,cells,keys),max_full_err=worst,n=len(df)*len(GRIDS))
        np.savez_compressed(RESULT/f"{ch}.npz",cells=cells,keys=keys,cube=cube)
        print(ch,summary[ch]["mean"],flush=True)
    assert len(checks)==48
    pl.DataFrame(checks).write_csv(RESULT/"checks.csv")
    (RESULT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("seconds",time.perf_counter()-start)


if __name__=="__main__":
    run()
