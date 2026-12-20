"""Symbolic facets, support-function LPs and binary synthesis, independent of calibration."""
import itertools as it
import json
from pathlib import Path
import sympy as sp
import numpy as np
from scipy.optimize import linprog
OUT=Path(__file__).resolve().parents[1]/'evidence'
OUT.mkdir(exist_ok=True)
# Pauli actions on x,y,z as columns
M=2*np.column_stack([np.ones(3),np.eye(3)])-1
def facets():
    s,c,g,b,e=sp.symbols('s c g b e')
    t=(1-c)/(s-c)
    V=sp.Matrix([[sp.Rational(1,4),0,0,1],[sp.Rational(1,2),0,0,1],[(1+t)/2,t,0,1],[1,1,s-1,1]])
    lam=sp.Matrix([[g,b,e,1]])*V.inv()
    expected=[2+2*b-4*g, (4*g-1-2*b)-(b-e/(s-1))/t-e/(s-1),(b-e/(s-1))/t,e/(s-1)]
    assert all(sp.simplify(x-y)==0 for x,y in zip(lam,expected))
    assert sp.simplify(lam[1]*(1-c)-(e-(s-c)*b+(1-c)*(4*g-1-2*b)))==0
    return dict(weights=[str(sp.factor(x)) for x in lam],det=str(sp.factor(V.det())))
def eval_q(q,r):
    p=q.sum(1)
    a=q.max(1)
    return np.stack([a.sum(1),np.maximum(0,2*a-p).sum(1),np.maximum(0,(abs(M@q)*r[None,:,None]).sum(1)-p).sum(1)],axis=1)
def check(r,rng):
    s,c=r.sum(),r.min()
    magic=s>1+1e-12
    V=np.array([[.25,0.,0.],[.5,0.,0.],[1.,1.,max(s-1,0)]])
    if magic:
        t=(1-c)/(s-c)
        V=np.vstack((V,[(1+t)/2,t,0]))
    directions=rng.normal(size=(12,3))
    if magic:
        from scipy.spatial import ConvexHull
        directions=np.vstack([directions,ConvexHull(V).equations[:,:3]])
    # Move any dominant label to I by a Pauli correction. Maximise each direction on every
    # linear sector of the exact Bloch norm, including every possible sign pattern.
    J=np.ones(4)
    a=np.eye(4)[0]
    faces=np.vstack([np.zeros(4),np.array(list(it.product([-1,1],repeat=3)))@(r[:,None]*M)-J])
    branches=np.stack([np.zeros(4),2*a-J])
    vals=[]
    for h,f in it.product(branches,faces):
        A=np.vstack([np.eye(4)-a,branches-h,faces-f])
        for j,v in enumerate(directions):
            obj=v@np.stack([a,h,f])
            result=linprog(-obj,A_ub=A,b_ub=np.zeros(len(A)),A_eq=[J],b_eq=[1],method='highs')
            if result.status==2:continue
            assert result.success
            vals.append([j,-result.fun])
    support=np.array([max(y for i,y in vals if i==j) for j in range(len(directions))])
    lp_err=float(abs(support-(directions@V.T).max(1)).max())
    # Include the vertices, all edge midpoints, generic interior points and each face.
    ix=np.eye(len(V))
    w=np.vstack([ix,*[(ix[i]+ix[j])/2 for i,j in it.combinations(range(len(V)),2)],
                 rng.dirichlet(np.ones(len(V)),4096),*[rng.dirichlet(np.ones(len(V)-1),512)@np.delete(ix,j,axis=0) for j in range(len(V))]])
    target=w@V
    g,b,e=target.T
    p=((s-c)*b-e)/(1-c) if magic else b
    u=g-(p+b)/2
    q=np.zeros((len(g),4,2))
    q[:,0,0]=(p+b)/2
    q[:,1+r.argmin(),0]=(p-b)/2
    q[:,0,1]=u
    q[:,1:,1]=(1-p-u)[:,None]/3
    synth_err=float(abs(eval_q(q,r)-target).max())
    assert q.min()>-1e-12 and max(lp_err,synth_err)<1e-10
    return dict(r=r.tolist(),lp_runs=len(directions)*18,feasible=len(vals),lp_err=lp_err,n=len(g),synthesis_err=synth_err)
if __name__=='__main__':
    rng=np.random.default_rng(20261230)
    cases=[np.array(v,float) for v in [[0,0,0],[0,1,0],[.2,.3,.5],[.7,.2,.3],[.48,.5,.51],[.6,.8,0]]]
    cases.extend([np.ones(3)/np.sqrt(3),np.array([1,1,0])/np.sqrt(2)])
    cases.extend(abs(rng.normal(size=3)) for _ in range(6))
    for v in cases[8:]:v/=np.linalg.norm(v)
    results=dict(**facets(),cases=[check(r,rng) for r in cases])
    print(results)
    (OUT/'geometry.json').write_text(json.dumps(results,indent=2))
