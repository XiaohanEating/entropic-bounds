"""Familywise raw-count bounds by binomial inversion, valid also at kinks."""
from scipy.stats import beta
from replay import OUT,PLANS,POS,psd,bell,stack,specs,batches,recover,N,np,json,measures
def binomial(k,n,tail):
    a=beta.ppf(tail,np.maximum(k,1),n-k+1)
    b=beta.isf(tail,k+1,np.maximum(n-k,1))
    return np.where(k==0,0,a)*2-1,np.where(k==n,1,b)*2-1
def intervals(counts,alpha=.05):
    # Joint family: twelve T means, 36 Bell settings with three measured signs each.
    d=stack(counts)
    n=d.sum(2)
    if np.min(n)<=0:raise ValueError('empty setting')
    tail=alpha/(2*(12+36*3))
    tl,th=binomial(d[:,:3,0],n[:,:3],tail)
    v=d[:,3:,:]
    k=np.stack([v[:,:,0]+v[:,:,1],v[:,:,0]+v[:,:,2],v[:,:,0]+v[:,:,3]],axis=2)
    bl,bh=binomial(k,n[:,3:,None],tail)
    mu=k*2/n[:,3:,None]-1
    # Averaging repeated local Pauli means preserves interval coverage.
    def pack(x):
        a=x.reshape(4,3,3,3)
        return np.column_stack([a[:,:,:,0].mean(2),a[:,:,:,1].mean(1),a[:,:,:,2].reshape(4,9)])
    radius=np.linalg.norm(np.maximum(abs(pack(bh)-pack(mu)),abs(pack(bl)-pack(mu))),axis=1)
    est=measures(d/n[:,:,None])
    result={}
    for name,m in PLANS.items():
        lo,hi=m@tl,m@th
        mass=m.sum(1)
        low=np.maximum(mass,np.maximum.reduce([lo,-hi,np.zeros_like(lo)]).sum(1)).sum()
        high=np.maximum(mass,np.maximum(abs(lo),abs(hi)).sum(1)).sum()
        result[name+'_R']=[float(low),float(min(np.sqrt(3),high))]
        # Euclidean projection onto density matrices contracts Hilbert-Schmidt distance.
        eps=float((m@radius).sum())
        norm=2**est[name+'_E']
        result[name+'_E']=[float(np.log2(max(1,norm-eps))),float(np.log2(min(2,norm+eps)))]
    for name,lo,hi in [('spectrum','spectrum_X','spectrum_Z'),('conflict','conflict_X','conflict_Z'),('flags','spread','concentrated')]:
        for r in 'RE':
            a,b=result[lo+'_'+r],result[hi+'_'+r]
            result[name+'_delta_'+r]=[b[0]-a[1],b[1]-a[0]]
    return result
if __name__=='__main__':
    out={}
    for mode in ['ideal','rotation','readout','relaxation']:
        counts=recover(specs,batches,json.loads((OUT/(mode+'.json')).read_text()),POS,N)
        out[mode]=intervals(counts)
        print(mode,{k:v for k,v in out[mode].items() if 'delta' in k})
    (OUT/'simultaneous.json').write_text(json.dumps(out,indent=2))
