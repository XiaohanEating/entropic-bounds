"""Exact-label closed form checked against exhaustive partitions, including ties."""
from pathlib import Path
import json,itertools
import numpy as np
OUT=Path(__file__).resolve().parents[1]/'evidence'
M=np.vstack((np.eye(4),[[1,1,0,0],[1,0,1,0],[1,0,0,1]]))
keys=['I','X','Y','Z','V','parity','U']
S=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])
def enum(q,r):
    z=q@M.T
    g=b=e=0
    for p in (z,q.sum(2,keepdims=True)-z):
        w=p.sum(1)
        a=p.max(1)
        g=g+a
        b=b+np.maximum(0,2*a-w)
        e=e+np.maximum(0,(abs(p.transpose(0,2,1)@S)*abs(r[:,None])).sum(2)-w)
    return np.stack([g,b,e],axis=-1)
def check(q,r):
    order=np.argsort(-q,axis=1)
    a,b,c,d=np.take_along_axis(q,order,axis=1).T
    s=abs(r).sum(1);k=np.maximum(0,s-1)
    comps=abs(r).copy()
    comps[np.arange(len(r)),(order[:,0]^order[:,1])-1]=0
    h=1+s-2*comps.max(1)
    isolated=k*a
    paired=k*(a+b)-h*(c+d)
    opt=np.column_stack([a+b,np.maximum(a,2*(a+b)-1),np.maximum(isolated,paired)])
    raw=enum(np.eye(4)*q[:,:,None],r)
    # Construct the proposed maximizer independently of enumeration scores.
    labels=order[:,0]^np.where(paired>isolated,1+comps.argmax(1),0)
    selected=np.zeros_like(q)
    selected[np.arange(len(r)),order[:,0]]=1
    selected[np.arange(len(r)),labels]=1
    idx=(abs(selected[:,None]-M).sum(2)%4==0).argmax(1)
    err=max(abs(raw.max(1)-opt).max(),abs(raw[np.arange(len(r)),idx]-opt).max())
    assert err<2e-12
    return float(err)
def main():
    rng=np.random.default_rng(20261233)
    probs=np.array([(a,b,c,32-a-b-c) for a,b,c in itertools.product(range(33),repeat=3) if a+b+c<=32])/32
    err=0
    for r in [[1/np.sqrt(2),1/np.sqrt(2),0],np.ones(3)/np.sqrt(3),[0,0,0],[.2,.3,.5],[.16,.78,.41],[.8,0,-.6]]:
        err=max(err,check(probs,np.tile(r,(len(probs),1))))
    for _ in range(20):
        q=rng.dirichlet(np.ones(4),size=5000)
        r=rng.normal(size=(5000,3))
        r/=np.linalg.norm(r,axis=1,keepdims=True)
        r[2500:]*=rng.random((2500,1))**(1/3)
        err=max(err,check(q,r))
    T=np.array([[1.,1.,0.]])/np.sqrt(2)
    point=enum(np.diag([15.,5,1,3])[None]/24,T)[0]
    rows={name:dict(G=g,B=b,E=np.log2(1+b),R=1+e) for name,(g,b,e) in zip(keys,point)}
    gb=np.array([[1,1,1,0],[0,1,1,1],[0,0,0,1],[1,0,0,0]]).T/8
    case=enum(gb[None],T)[0]
    assert not ((case[:,:2]==case[:,:2].max(0)).all(1)).any()
    gaps=[]
    for vec in [T[0],np.ones(3)/np.sqrt(3),np.array([.13,.85,.42])]:
        s=sum(vec);m=min(vec);t=(1-m)/(s-m);l=1+vec.argmin()
        for d in (1e-2,1e-4,1e-6,1e-8):
            q=np.zeros((4,4))
            q[0,0]=t;q[0,1]=(1-t)/2;q[l,1]=(1-t)/2-d;q[l,2]=d
            v=enum(q[None],vec[None])[0]
            cost=v[:,2].max()-v[v[:,1]>=v[:,1].max()-1e-13,2].max()
            assert abs(cost-((s-1)*t-2*(s-m)*d))<1e-12
            gaps.append([s,m,d,cost])
    report=dict(grid=len(probs),states=6,random=100000,error=err,point=rows,no_GB=case.tolist(),gaps=gaps)
    (OUT/'optimal.json').write_text(json.dumps(report,indent=2))
    print(err,rows)
if __name__=='__main__':main()
