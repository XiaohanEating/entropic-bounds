"""Independent bounds from product measurements, without a Pauli-channel assumption."""
from itertools import product
import csv
from measure import np,load,decode,plans,dump,DEST,chernoff,old

def bell_bounds(x,shots):
    v=x[0,:,6:,:]
    counts=np.stack([v[:,:,0]+v[:,:,1],v[:,:,0]+v[:,:,2],v[:,:,0]+v[:,:,3]],axis=-1)
    l,h=chernoff(counts,shots,.05/264)
    def features(raw):
        t=raw.reshape(4,3,3,3)
        return np.column_stack([t[:,:,:,0].mean(2),t[:,:,:,1].mean(1),t[:,:,:,2].reshape(4,9)])
    lo,hi=features(l),features(h)
    mid=(lo+hi)/2;rad=(hi-lo)/2
    I=np.eye(2)
    P=old.P
    ops=np.array([np.kron(a,I) for a in P]+[np.kron(I,a.T) for a in P]+[np.kron(a,b.T) for a,b in product(P,repeat=2)])/4
    def expand(name):
        z=err=0.
        grad=np.zeros_like(mid)
        for mass in plans('T')[name]:
            w=mass.sum();m=mass/w
            pt=np.eye(4)/4+np.einsum('p,pij->ij',m@mid,ops)
            eig,basis=np.linalg.eigh(pt)
            gap=eig[1]-eig[0]
            r=np.linalg.norm(m@rad)/2
            assert eig[0]+r<0 and eig[1]-r>0
            u=basis[:,0]
            z-=2*w*eig[0]
            grad-=2*mass[:,None]*np.einsum('i,pij,j->p',u.conj(),ops,u).real
            err+=2*w*r*r/(gap-2*r)
        return z,grad,err
    a,g,err=expand('E_U')
    b,f,err2=expand('E_V')
    half=np.sum(abs(g-f)*rad)
    return dict(B_U_minus_V=[a-b-half-err2,a-b+half+err],center=a-b,linear=half,
                remainder_U=err,remainder_V=err2,
                identity_XY=[lo[0,7],hi[0,7]],Z_YX=[lo[1,9],hi[1,9]])
def independent(x,shots):
    results={}
    for j,probe in [(0,'T'),(3,'F')]:
        lo,hi=chernoff(x[0,:,j:j+3,0],shots,.05/264)
        a,b=lo[3],hi[3]
        # Flag and even block are active, the flag complement has zero excess.
        def norm_bounds(weights):
            l=np.array(weights)@lo;h=np.array(weights)@hi
            return np.maximum(0,np.maximum(l,-h)).sum(),np.maximum(abs(l),abs(h)).sum()
        assert norm_bounds([15,0,0,0])[0]>15 and norm_bounds([15,0,0,1])[0]>16
        assert norm_bounds([0,3,5,1])[1]<9
        # In occupied axes signs are fixed. In the T z axis use reverse triangle.
        idx=2 if probe=='T' else 3
        assert np.all(lo[0,:idx]>0) and np.all((15*lo[0]+lo[3])[:idx]>0)
        loss=max(0,norm_bounds([0,3,5,0])[1]-8)
        extra=max(abs(a[2]),abs(b[2])) if idx==2 else 0.
        results[probe]=[(1-b[:idx].sum()-extra-loss)/24,(1-a[:idx].sum()+extra)/24]
    return results
def main():
    arr,_=decode(load('counts.json'))
    x=arr['early']+arr['late']
    out=bell_bounds(x,6144)
    out['flag_minus_parity']=independent(x,6144)
    for row in csv.DictReader((DEST/'shared.csv').open(encoding='utf8')):
        if row['negative']=='E_parity':
            lo,hi=out['flag_minus_parity'][row['probe']]
            assert 0<lo<=float(row['low'])+1e-10 and hi>=float(row['high'])-1e-10
    dump('crosscheck.json',out)
    print(out)
if __name__=='__main__':main()
