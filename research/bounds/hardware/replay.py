"""Synthetic SDK payloads and same-count paired resource estimates."""
from prepare import OUT, recover, Result, np, product, json
from functools import reduce
I,X,Y,Z=np.array([np.eye(2),[[0,1],[1,0]],[[0,-1j],[1j,0]],np.diag([1,-1])])
T=np.sqrt(2.)
P=np.array([X,Y,Z])
gates=dict(x=X,z=Z,h=(X+Z)/T,t=np.diag([1,np.exp(1j*np.pi/4)]),s=np.diag([1,1j]),sdg=np.diag([1,-1j]),
           myhalf=(I+1j*Y)/T,yhalf=(I-1j*Y)/T)
kron=lambda xs:reduce(np.kron,xs)
specs=json.loads((OUT/'settings.json').read_text())
batches=json.loads((OUT/'batches.json').read_text())
POS={n:list(range(n))[::-1] for n in range(1,5)}
W=np.array([1,-1])
N=8192
SEED=20261228
def probability(record,mode,payload=None):
    n=len(record['basis'])
    local=lambda a,j:kron([np.asarray(a) if i==j else I for i in range(n)])
    state=np.zeros((2**n,2**n),complex)
    state[0,0]=1
    ops=record['ops']
    if payload:
        idx=payload['initial_layout'].index
        ops=[[op['name'],*map(idx,op['qubits'])] for op in payload['instructions']]
    barrier=max(i for i,o in enumerate(ops) if o[0]=='barrier')
    for i,(op,*sites) in enumerate(ops):
        if op=='barrier' and i==barrier and record['probe']!='readout':
            if mode=='rotation':
                u=local(np.diag([1,np.exp(1j*np.pi/4)]),0)
                state=u@state@u.conj().T
            if mode=='relaxation':
                ks=[local(k,0) for k in (np.diag([1,np.sqrt(.9)]),[[0,np.sqrt(.1)],[0,0]])]
                state=sum(k@state@k.conj().T for k in ks)
        if op in ('measure','barrier','reset'):continue
        if op in ('cx','cz'):
            a,b=sites
            u=local((I+Z)/2,a)+local((I-Z)/2,a)@local(X if op=='cx' else Z,b)
        else:u=local(gates[op],sites[0])
        state=u@state@u.conj().T
    prob=np.maximum(0,np.diag(state).real)
    if mode=='readout':
        prob=kron([np.array([[.98-.003*j,.04+.004*j],[.02+.003*j,.96-.004*j]]) for j in range(n)])@prob
    return prob/prob.sum()
def psd(a):
    """Nearest density matrix in Hilbert-Schmidt norm, by projection of eigenvalues."""
    x,v=np.linalg.eigh(a)
    y=x[...,::-1]
    tau=np.max((np.cumsum(y,-1)-1)/np.arange(1,5),axis=-1)
    return (v*np.maximum(0,x-tau[...,None])[...,None,:])@v.conj().swapaxes(-1,-2)
def bell(prob):
    p=prob.reshape(-1,3,3,2,2)
    c=np.einsum('nabij,i,j->nab',p,W,W)
    l=np.einsum('nabij,i->na',p,W)/3
    r=np.einsum('nabij,j->nb',p,W)/3
    rho=np.broadcast_to(np.eye(4),(len(p),4,4)).astype(complex).copy()
    for i in range(3):
        rho+=l[:,i,None,None]*np.kron(P[i],I)+r[:,i,None,None]*np.kron(I,P[i])
        for j in range(3):rho+=c[:,i,j,None,None]*np.kron(P[i],P[j])
    return psd(rho/4)
def en(mats):
    pt=mats.reshape(-1,2,2,2,2).swapaxes(2,4).reshape(-1,4,4)
    return float(np.log2(abs(np.linalg.eigvalsh(pt)).sum()))
def plans():
    for name,x,z in [('spectrum',(1-1/T)/2,(1-1/T)/2),('conflict',.25,1/6)]:
        w=np.outer([1-x,x],[1-z,z]).ravel()
        for keep,bits in [('X',[0,0,1,1]),('Z',[0,1,0,1]),('none',[0]*4),('full',range(4))]:
            yield name+'_'+keep,np.eye(max(bits)+1)[bits].T*w
    b=1/T
    yield 'spread',np.outer([b,1-b],[(1+b)/2,(1-b)/2,0,0])
    yield 'concentrated',np.array([[b,0,0,0],[(1-b)/2,(1-b)/2,0,0]])
    yield 'identity',np.array([[1.,0,0,0]])
PLANS=dict(plans())
def measures(d):
    v=d[:,:3,:2]@W
    rho=bell(d[:,3:,:].reshape(-1,4))
    out={}
    for key,m in PLANS.items():
        out[key+'_R']=float(np.maximum(m.sum(1),abs(m@v).sum(1)).sum())
        out[key+'_E']=en(np.einsum('kl,lij->kij',m,rho))
    for name,lo,hi in [('spectrum','spectrum_X','spectrum_Z'),('conflict','conflict_X','conflict_Z'),('flags','spread','concentrated')]:
        for label in 'RE':
            out[name+'_delta_'+label]=out[hi+'_'+label]-out[lo+'_'+label]
    return out
def stack(p):
    d=np.zeros((4,12,4))
    for j,a in enumerate(p[:48]):d[j//12,j%12,:len(a)]=a
    return d
def extra(p):
    sel=lambda label:[v for s,v in zip(specs,p) if s['probe']==label]
    process=(np.array(sel('process'))@W).reshape(3,2,3)
    transfer=(process[:,0]-process[:,1]).T/2
    bias=process.mean(1).mean(0)
    ans=dict(transfer=transfer.tolist(),off_diagonal=float(np.linalg.norm(transfer-np.diag(transfer.diagonal()))),offset=float(np.linalg.norm(bias)))
    def col(t,swap):
        a,b,c=(2*t,t,2*t) if swap else (2*t,2*t,t)
        w=kron([[1-h,h] for h in [a,b,c]])
        d=np.einsum('j,jabc->abc',w,np.array(sel('collision')).reshape(8,3,2,4))
        return float(np.maximum(d.sum(1).mean(0),abs(d[:,0]-d[:,1]).sum(0)).sum())
    ans['exchange']=col(.01,True)-col(.01,False)
    # Read both ancillas in Z. Retain either one by summing over the other.
    t=np.array(sel('nativeT')).reshape(3,2,2,2,2)
    pair=np.array(sel('nativeBell')).reshape(9,2,2,2,2,2)
    for order,keep in product(range(2),range(2)):
        u=t[:,order].sum(axis=3-keep)
        v=pair[:,order].sum(axis=3-keep).transpose(2,0,1,3).reshape(2,9,4)
        w=v.sum(2).mean(1)
        rr=np.maximum(u.sum(1).mean(0),abs(u[:,0]-u[:,1]).sum(0)).sum()
        mats=bell(np.divide(v,w[:,None,None],where=w[:,None,None]>0,out=np.zeros_like(v)))*w[:,None,None]
        vec=np.array([[1,0,0,1],[0,1,1,0],[0,1,-1,0],[1,0,0,-1]])/T
        diag=vec@mats@vec.T
        off=diag.copy()
        off[:,range(4),range(4)]=0
        ans[f'native_{order}_{keep}']=dict(R=float(rr),E=en(mats),G_twirl=float(diag.diagonal(axis1=1,axis2=2).real.max(1).sum()),
                                           off_Bell=float(np.linalg.norm(off)))
    return ans
def corrected(p):
    mats={n:np.stack([v for s,v in zip(specs,p) if s['probe']=='readout' and len(s['basis'])==n],axis=1) for n in POS}
    # Unconstrained inverse can yield signed frequencies. Keep the unprojected T estimates.
    return [np.linalg.solve(mats[len(s['basis'])],v) for s,v in zip(specs,p)]
def crossfit(counts,rng):
    a=np.array([rng.multivariate_hypergeometric(c,N//2) for c in counts[:48] if len(c)==2]).reshape(4,3,2)
    total=np.array([c for c in counts[:48] if len(c)==2]).reshape(4,3,2)
    ans={}
    for key,m in PLANS.items():
        v=m@(a@W)*2/N
        u=m@((total-a)@W)*2/N
        witness=lambda x,y:np.where(abs(x).sum(1)>m.sum(1),(np.sign(x)*y).sum(1),m.sum(1)).sum()
        ans[key]=float((witness(v,u)+witness(u,v))/2)
    return ans
def sampled(mode,p,rng):
    raw=[]
    for b in batches:
        children=[]
        for j,i in enumerate(b['indices']):
            d={format(l,'0%db'%b['n'])[::-1]:int(k) for l,k in enumerate(rng.multinomial(N,p[i])) if k}
            children.append(dict(circuit_index=j,counts=d))
        raw.append(children)
    (OUT/(mode+'.json')).write_text(json.dumps(raw))
    counts=recover(specs,batches,raw,POS,N)
    prob=[q/N for q in counts]
    main=measures(stack(prob))
    corr=corrected(prob)
    res=dict(raw=main,inverted=measures(stack(corr)),witness=crossfit(counts,rng),diagnostic=extra(prob),corrected_diagnostic=extra(corr))
    boot=[]
    for _ in range(600):
        draw=[rng.multinomial(N,q)/N for q in prob]
        boot.append([list(measures(stack(v)).values()) for v in (draw,corrected(draw))])
    np.savez_compressed(OUT/(mode+'_bootstrap.npz'),values=boot,keys=list(main))
    lower,upper=np.quantile(boot,[.025,.975],axis=0)
    for j,k in enumerate(['raw','inverted']):
        res[k+'_intervals']={name:[lo,hi] for name,lo,hi in zip(main,lower[j],upper[j])}
    return res
def run():
    rng=np.random.default_rng(SEED)
    results=dict(seed=SEED,shots=N,boots=600,submitted=0)
    ideal=[probability(s,'ideal') for s in specs]
    err=max(abs(ideal[i]-probability(specs[i],'ideal',p)).max() for b in batches for i,p in zip(b['indices'],b['payloads']))
    assert err<1e-12
    results['serialization_error']=float(err)
    ref=measures(stack(ideal))
    assert abs(ref['spectrum_delta_R']-(T-1)/2)<1e-12 and abs(ref['flags_delta_R']-(1-1/T))<1e-12
    assert abs(ref['conflict_delta_R']-(.75*T-1))<1e-12 and abs(ref['conflict_delta_E']-np.log2(.9))<1e-12
    assert abs(extra(ideal)['exchange']-(.01*(T-1)+.0004))<1e-12
    for mode in ['ideal','readout','rotation','relaxation']:
        p=[probability(s,mode) for s in specs]
        results[mode]=dict(exact=measures(stack(p)),exact_diagnostic=extra(p),**sampled(mode,p,rng))
        print(mode,results[mode]['raw']['flags_delta_R'],results[mode]['inverted']['flags_delta_R'],flush=True)
    (OUT/'replay.json').write_text(json.dumps(results,allow_nan=False,indent=2))
if __name__=='__main__':run()
