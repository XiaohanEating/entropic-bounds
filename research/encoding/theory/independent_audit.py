"""Independent check by direct trace-norm and single-qubit tomography."""
from pathlib import Path
import numpy as np
import json, csv, itertools
OUT=Path(__file__).resolve().parents[1]/'evidence'/'audit'
OUT.mkdir(exist_ok=True,parents=True)
P=np.array([np.eye(2),[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
bell=np.array([1,0,0,1])/np.sqrt(2)
phi=np.array([np.kron(a,P[0])@bell for a in P])
partial=np.einsum('ni,nj->nij',phi,phi.conj()).reshape(4,2,2,2,2).swapaxes(2,4).reshape(4,4,4)
mask=np.array([[int((x>>i)&1) for i in range(4)] for x in (1,2,4,8,3,5,9)])
labels=['I','X','Y','Z','V','parity','U']
def score(q,r):
    rho=(P[0]+np.einsum('ni,ijk->njk',r,P[1:]))/2
    states=P[None]@rho[:,None]@P[None]
    bvec=np.einsum('nlij,kji->nlk',states,P[1:]).real
    p=q[:,None,:]*mask[None]
    vals=0
    for v in (p,q[:,None,:]-p):
        pt=np.einsum('nkl,lij->nkij',v,partial)
        w=v.sum(2)
        vals=vals+np.stack([v.max(2),np.abs(np.linalg.eigvalsh(pt)).sum(2)-w,np.maximum(w,np.abs(v@bvec).sum(2))],2)
    return vals
def test(q,r):
    a,b,c,d=np.sort(q)[:,::-1].T
    order=np.argsort(-q,kind='stable')
    j=order[:,0]^order[:,1]
    s=np.abs(r).sum(1)
    m=np.min(abs(r),1)
    k=np.maximum(0,s-1)
    h=1+s-2*np.where(np.arange(1,4)==j[:,None],-1,abs(r)).max(1)
    goal=np.stack((a+b,np.maximum(a,2*(a+b)-1),1+np.maximum(k*a,k*(a+b)-h*(c+d))),1)
    vals=score(q,r)
    err=np.max(np.abs(vals-goal[:,None]),2).min(1)
    g,B,R=vals.transpose(2,0,1)
    lo=1+np.maximum(0,(s-m)[:,None]*B-(1-m)[:,None]*(4*g-1-2*B))
    hi=1+k[:,None]*B
    return float(max(err.max(),abs(vals.max(1)-goal).max(),(lo-R).max(),(R-hi).max()))
def main():
    grid=np.array([(i,j,k,32-i-j-k) for i in range(33) for j in range(33-i) for k in range(33-i-j)])/32
    T=np.array([1.,1.,0.])/np.sqrt(2)
    F=np.ones(3)/np.sqrt(3)
    vectors=[T,F,[0,0,0],[1,0,0],[0.2,-0.3,0.5],[0,0.8,-0.6],[.16,.78,.41]]
    worst=0
    for vec in vectors:
        worst=max(worst,test(grid,np.tile(vec,(len(grid),1))))
    gen=np.random.default_rng(20261243)
    for _ in range(20):
        q=gen.dirichlet([1]*4,size=2500)
        v=gen.normal(size=(2500,3))
        v/=np.linalg.norm(v,axis=1)[:,None]
        v[1250:]*=gen.random((1250,1))**(1/3)
        worst=max(worst,test(q,v))
    assert worst<1e-12
    with (OUT/'partitions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['probe','record','G','B','log_negativity','R'])
        for n,r in [('T',T),('F',F)]:
            for name,(g,b,R) in zip(labels,score(np.array([[15,5,1,3]])/24,r[None])[0]):
                w.writerow([n,name,g,b,np.log2(1+b),R])
    data=dict(grid=len(grid),vectors=len(vectors),random=50000,worst=worst,seed=20261243)
    (OUT/'audit.json').write_text(json.dumps(data,indent=2))
    print(data)
if __name__=='__main__':main()
