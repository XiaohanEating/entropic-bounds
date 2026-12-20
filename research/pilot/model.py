"""Three-qubit Clifford response. Pauli order I X Y Z, qubit 0 leftmost."""
from itertools import product
import numpy as np
I,X,Y,Z=local=np.array([np.eye(2),[[0,1],[1,0]],[[0,-1j],[1j,0]],np.diag([1,-1])])
S=np.diag([1,1j])
SX=((1+1j)*I+(1-1j)*X)/2
def kron(v):
    return np.kron(np.kron(v[0],v[1]),v[2])
def gate(u,j):
    return kron([u if i==j else I for i in range(3)])
CZ=[np.diag([(-1)**(b[j]*b[j+1]) for b in product(range(2),repeat=3)]) for j in [0,1]]
OPS=np.array([kron(v) for v in product(local,repeat=3)])
H=np.array([[(-1)**((s&t).bit_count()) for t in range(4)] for s in range(4)])/4
R0=np.sqrt(2.)
SITE=[(0,),(1,),(2,),(0,1),(1,2)]
def circuits():
    for depth,inject,order,seed in product([1,2,4],range(3),range(2),range(8)):
        yield depth,inject,order,seed
def gates(cfg):
    depth,_,order,seed=cfg
    rng=np.random.default_rng(20261218+seed)
    for _ in range(depth):
        for j in range(3):
            a,b=rng.integers(0,4,2)
            yield gate(np.linalg.matrix_power(S,int(b))@SX@np.linalg.matrix_power(S,int(a)),j),j
        for j in [order,1-order]: yield CZ[j],3+j
def initial(inject):
    q=[i for i in range(3) if i!=inject]
    strings=[]
    for m in [I,X,Y]:
        for idx in range(4):
            factors=[I,I,I];factors[inject]=m
            for k,site in enumerate(q):
                if idx&(1<<k):factors[site]=Z
            strings.append(kron(factors))
    return np.array(strings)
BASE=np.repeat([1,1/R0,1/R0],4)
def compile_circuit(cfg,channel):
    ops=initial(cfg[1]); hits=[];sites=[]
    for u,j in gates(cfg):
        ops=u@ops@u.conj().T
        if channel=='depol':
            # Nonidentity on the acted-on subsystem iff at least one X/Z anticommutes.
            hit=np.zeros(12,dtype=bool)
            for k in SITE[j]:
                for p in (X,Z):
                    q=gate(p,k)
                    hit |= np.abs(ops@q-q@ops).max(axis=(1,2))>1
        elif channel=='phase':
            q=kron([Z if k in SITE[j] else I for k in range(3)])
            hit=np.abs(ops@q-q@ops).max(axis=(1,2))>1
        else: raise KeyError(channel)
        hits.append(hit);sites.append(j)
    # Middle-qubit partial transpose multiplies each string by its Y sign.
    pt=ops.reshape(12,2,2,2,2,2,2).swapaxes(2,5).reshape(12,64)/8
    return np.array(hits,dtype=int),np.array(sites),pt
def blocks(coef):
    return (coef*BASE).reshape(-1,3,4)@H
def rob(b):
    return np.maximum(b[:,0,:],np.abs(b[:,1:,:]).sum(axis=1)).sum(axis=1)
def direction(b):
    # The occupied zero syndrome has a strict X+Y maximizer.
    return b[:,1:,0].sum(axis=1)+rob(b[:,:,1:])
def scale(channel):
    return np.array([2,2,2,4/3,4/3] if channel=='depol' else [3,3,3,2.5,2.5])
def predict(rates,compiled,channel):
    hits,sites,_=compiled
    a=rates*scale(channel)
    per_gate=direction(blocks(-hits))
    additive=a[:,sites]@per_gate
    sums=np.eye(5)[sites].T@hits
    joint=direction(blocks(-a@sums))
    # Treat each physical site separately, but let all visits at that site interact.
    grouped=a@direction(blocks(-sums))
    return np.column_stack([additive,grouped,joint])
def exact(rates,compiled,channel,full=True):
    hits,sites,pt=compiled
    a=rates*scale(channel)
    powers=np.eye(5,dtype=int)[sites].T@hits
    # Integer powers support negative attenuation as well.
    coeff=np.ones((len(a),12))
    for j,p in enumerate(powers):
        coeff *= (1-a[:,j,None])**p
    r=rob(blocks(coeff))
    if not full:return r
    mats=((coeff*BASE)@pt).reshape(-1,8,8)
    en=np.log2(np.abs(np.linalg.eigvalsh(mats)).sum(axis=1))
    return np.column_stack([r,en])
