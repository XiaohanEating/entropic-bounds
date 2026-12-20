"""Four-qubit graph enumeration and independent error propagation."""
import itertools as it
from pathlib import Path
import numpy as np
import polars as pl

BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'evidence'
OUT.mkdir(exist_ok=True)
DATA=BASE.parent/'pilot/evidence/states.parquet'
EDGES={'path':[(0,1),(1,2),(2,3)], 'star':[(0,1),(0,2),(0,3)]}
CONFIGS=list(it.product((1,2,4),range(4),range(2),range(16,24)))
T=np.sqrt(2.)
W=np.array([[(-1)**((i&j).bit_count()) for j in range(8)] for i in range(8)])
S=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])
H=np.kron(S,W)/32
def graphs(kind):
    rows=[]
    total=0
    for (chip,month),df in pl.read_parquet(DATA).partition_by(['chip','month'],as_dict=True).items():
        rates={}
        adj={}
        for a,b,v,bad in df.select('a','b','rate','ceiling').iter_rows():
            if a>=0:
                adj.setdefault(a,set()).add(b)
                adj.setdefault(b,set()).add(a)
            if not bad and v is not None: rates[a,b]=v
        for a in sorted(adj):
            if kind=='path':
                cand=((a,b,c,d) for b in sorted(adj[a]) for c in sorted(adj[b]-{a})
                      for d in sorted(adj[c]-{a,b}) if a<d)
            else:
                cand=((a,*leaves) for leaves in it.combinations(sorted(adj[a]),3))
            for nodes in cand:
                total+=1
                keys=[(-1,n) for n in nodes]+[tuple(sorted((nodes[i],nodes[j]))) for i,j in EDGES[kind]]
                if all(k in rates for k in keys):
                    rows.append((chip,month,*nodes,*[rates[k] for k in keys]))
    df=pl.DataFrame(rows,schema=['chip','month','a','b','c','d',*[f'r{i}' for i in range(7)]],orient='row').sort('chip','month','a','b','c','d')
    return df,total

def sequence(kind,cfg):
    depth,inj,reverse,seed=cfg
    rng=np.random.default_rng(20261218+seed)
    for _ in range(depth):
        for i in range(4):
            a,b=rng.integers(4,size=2)
            yield i,(i,),a%2,b%2
        for j in (range(2,-1,-1) if reverse else range(3)):
            yield j+4,EDGES[kind][j],0,0

def field(kind,cfg,rates,noise):
    """Propagate logical characters over the ideal encoder, then multiply noise eigenvalues."""
    x=np.zeros((4,32),int)
    z=np.zeros_like(x)
    k=cfg[1]
    x[k]=np.repeat([0,1,1,0],8)
    z[k]=np.repeat([0,0,1,1],8)
    for j,i in enumerate(sorted(set(range(4))-{k})):
        z[i]=(np.arange(32)>>j)&1
    powers=np.zeros((7,32),int)
    for pos,where,a,b in sequence(kind,cfg):
        i=where[0]
        if len(where)==1:
            z[i]^=x[i]*a
            x[i]^=z[i]
            z[i]^=x[i]*b
        else:
            j=where[1]
            z[i]^=x[j]
            z[j]^=x[i]
        powers[pos]+=np.bitwise_or.reduce((x|z)[list(where)],axis=0) if noise=='depol' else np.bitwise_xor.reduce(x[list(where)],axis=0)
    scale=np.repeat([2.,4/3] if noise=='depol' else [3.,2.5],[4,3])
    coeff=np.ones((len(rates),32))
    for i in range(7):
        v=1-rates[:,i]*scale[i]
        coeff*=np.stack([v**j for j in range(cfg[0]+1)],axis=1)[:,powers[i]]
    q=(coeff@H).reshape(-1,4,8)
    assert q.min()>-1e-13 and abs(q.sum((1,2))-1).max()<1e-13
    q=np.maximum(q,0)
    return q/q.sum((1,2),keepdims=True)

def convolution(kind,cfg,rates,noise):
    """Enumerate local Pauli errors, undo prefix gates, and convolve the resulting labels."""
    seq=list(sequence(kind,cfg))
    q=np.zeros(32)
    q[0]=1.
    for step,(pos,loc,_,_) in enumerate(seq):
        weight=rates[pos]*(1+2**(-len(loc)))
        errs=list(it.product(range(4),repeat=len(loc)))[1:] if noise=='depol' else [(3,)*len(loc)]
        nxt=(1-weight)*q
        for error in errs:
            # Single-site label encodes I,X,Y,Z in that order.
            v=[0]*4
            for i,e in zip(loc,error):v[i]=e
            for _,sites,a,b in seq[step::-1]:
                i=sites[0]
                if len(sites)==1:
                    if b:v[i]=[0,2,1,3][v[i]]
                    v[i]=[0,1,3,2][v[i]]
                    if a:v[i]=[0,2,1,3][v[i]]
                else:
                    j=sites[1]
                    if v[i] in (1,2):v[j]^=3
                    if v[j] in (1,2):v[i]^=3
            label=8*v.pop(cfg[1])+sum(2**j for j,e in enumerate(v) if e in (1,2))
            nxt+=weight/len(errs)*q[np.arange(32)^label]
        q=nxt
    return q.reshape(4,8)

def readouts(q):
    yield q.sum(2,keepdims=True)
    for j in range(3):
        yield q@np.eye(2)[(np.arange(8)>>j)&1]
    yield q

def score(q):
    p=q.sum(1)
    a=q.max(1)
    g=a.sum(1)
    b=np.maximum(0,2*a-p).sum(1)
    r=np.maximum(p,T*np.maximum(abs(q[:,0]-q[:,3]),abs(q[:,1]-q[:,2]))).sum(1)
    lo=np.stack([np.maximum(1,T*(2*g-1)),np.maximum(1,T*b),1+np.maximum(0,1+(2+T)*b-4*g)])
    hi=1+(T-1)*np.stack([(4*g-1)/3,b,b])
    assert np.max(lo-r)<1e-12 and np.max(r-hi)<1e-12
    return np.column_stack((g,b,r,(hi-lo).T,(lo.T>1+1e-13),r>1+1e-13))
