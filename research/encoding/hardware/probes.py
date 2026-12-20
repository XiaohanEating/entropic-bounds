"""60 independent probe settings. The only cloud client operations are local serialization."""
from pathlib import Path
import sys,json,math
import numpy as np
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D.parent/'bounds/hardware'))
import replay as old
from prepare import spec, QuantumCircuit, build,serialize_circuit,deserialize_circuit,serialize_circuits,counts_array
from intervals import binomial
OUT=D/'evidence'/'probes'
OUT.mkdir(exist_ok=True)
T=np.sqrt(2.);F=np.sqrt(3.)
VEC={'T':np.array([1,1,0])/T,'F':np.ones(3)/F}
old.gates['fprep']=np.array([[np.cos(np.arccos(1/F)/2),-np.sin(np.arccos(1/F)/2)],[np.sin(np.arccos(1/F)/2),np.cos(np.arccos(1/F)/2)]])
def make():
    specs=[]
    for x,z in old.product(range(2),repeat=2):
        branches=[s for s in old.specs[:48] if s['x']==x and s['z']==z]
        specs.extend(branches[:3])
        for axis in 'XYZ':
            ops=[('ry',float(np.arccos(1/F)),0),('t',0),('barrier',)]
            if z:ops.append(('z',0))
            if x:ops.append(('x',0))
            specs.append(spec('F',axis,ops,x=x,z=z))
        specs.extend(branches[3:])
    return specs
SPECS=make()
def probs(s,mode):
    s=dict(s,ops=[('fprep',0) if o[0]=='ry' else o for o in s['ops']])
    return old.probability(s,mode)
def prepare():
    rng=np.random.default_rng(20261234)
    batches=[]
    for n,layout in [(1,[1]),(2,[1,0])]:
        ids=rng.permutation([j for j,s in enumerate(SPECS) if len(s['basis'])==n]).tolist()
        cs=[build(SPECS[j],QuantumCircuit) for j in ids]
        pl=serialize_circuits(cs,initial_layout=layout)
        for j,p in zip(ids,pl):
            restored=serialize_circuit(deserialize_circuit(p),initial_layout=layout)
            for left,right in zip(p['instructions'],restored['instructions'],strict=True):
                np.testing.assert_allclose(left['params'],right['params'],atol=1e-14,rtol=0)
                right['params']=left['params']
            assert restored==p
            for op in p['instructions']:
                if op['name']=='su2':
                    a=np.array(op['params']).reshape(2,2,2)
                    np.testing.assert_allclose(a[:,:,0]+1j*a[:,:,1],old.gates['fprep'],atol=1e-14)
            assert [o['clbits'][0] for o in p['instructions'] if o['name']=='measure']==list(range(n))
        batches.append(dict(indices=ids,layout=layout,n=n,payloads=pl))
    (OUT/'batches.json').write_text(json.dumps(batches,indent=2))
    (OUT/'settings.json').write_text(json.dumps(SPECS,indent=2))
    return batches
def plans(probe):
    m=dict(old.PLANS)
    # Input branch order I,Z,X,Y. Rows are unnormalized probabilities for the two records.
    m['entropy']=np.array([[.5,0,0,0],[.125]*4])
    m['sameB']=np.array([[.75,.25,0,0]])
    t=1/T if probe=='T' else (1-1/F)/(F-1/F)
    m['D0']=np.outer([t,1-t],[(1+t)/2,(1-t)/2,0,0])
    m['D1']=np.array([[t,0,0,0],[(1-t)/2,(1-t)/2,0,0]])
    for mask,name in zip([[1,0,0,0],[0,0,1,0],[0,0,0,1],[0,1,0,0],[1,0,1,0],[1,0,0,1],[1,1,0,0]],['I','X','Y','Z','V','parity','U']):
        m['E_'+name]=np.stack([mask,1-np.array(mask)])*np.array([15,3,5,1])/24
    return m
def samples(mode,n,reps,rng):
    x=np.zeros((reps,4,15,4))
    for j,s in enumerate(SPECS):
        v=probs(s,mode)
        x[:,j//15,j%15,:len(v)]=rng.multinomial(n,v,size=reps) if n else v
    return x
def parse(raw,positions,n):
    batches=json.loads((OUT/'batches.json').read_text())
    rows=old.recover(SPECS,batches,raw,positions,n)
    x=np.zeros((1,4,15,4))
    for j,row in enumerate(rows):x[0,j//15,j%15,:len(row)]=row
    return x

# Bell basis I,Z,X,Y. Pauli transfer is obtained solely from Bell settings.
C=np.array([[1,-1,1],[-1,1,1],[1,1,-1],[-1,-1,-1]])
bellbasis=np.array([[1,0,0,1],[1,0,0,-1],[0,1,1,0],[0,1,-1,0]])/T
def bell_stats(x,n,interval=binomial):
    w=x[:,:,6:,:]
    p=w/(n or 1)
    mats=old.bell(p.reshape(-1,4)).reshape(len(x),4,4,4)
    bb=bellbasis@mats@bellbasis.T
    diag=np.diagonal(bb,axis1=-2,axis2=-1).real
    off=bb-diag[:,:,:,None]*np.eye(4)
    parity=w[:,:,[0,4,8],0]+w[:,:,[0,4,8],3]
    if n:
        lo,hi=interval(parity,n,.05/(2*132))
        qlo=(1+lo@np.maximum(C.T,0)+hi@np.minimum(C.T,0))/4
        qhi=(1+hi@np.maximum(C.T,0)+lo@np.minimum(C.T,0))/4
        qlo=np.maximum(qlo,0);qhi=np.minimum(qhi,1)
    else:qlo=qhi=diag
    return mats,diag,qlo,qhi,off
def bell_en(m,mats):
    mixed=np.einsum('kl,nlij->nkij',m,mats)
    pt=mixed.reshape(-1,len(m),2,2,2,2).swapaxes(3,5).reshape(-1,len(m),4,4)
    return np.log2(abs(np.linalg.eigvalsh(pt)).sum((1,2)))
def analysis(x,n,probe,allplans=True,interval=binomial):
    s,h=(T,0.) if probe=='T' else (F,1/F)
    j=0 if probe=='T' else 3
    d=x[:,:,j:j+3,:2]
    raw=d@old.W/(n or 1)
    lengths=np.linalg.norm(raw,axis=-1)
    vec=raw/np.maximum(1.,lengths)[...,None]
    vl,vh=interval(d[:,:,:,0],n,.05/(2*132)) if n else (raw,raw)
    mats,diag,ql,qh,off=bell_stats(x,n,interval)
    result={}
    for name,m in plans(probe).items():
        if not allplans and name not in ['entropy','sameB','spectrum_X','spectrum_Z','D1','D0','conflict_X','conflict_Z','E_I','E_parity']:continue
        w=m.sum(1)
        p=m@diag
        a=p.max(2);g=a.sum(1);b=np.maximum(0,2*a-w).sum(1)
        lower=lambda g,b:1+np.maximum(0,(s-h)*b-(1-h)*(4*g-1-2*b))
        upper=lambda b:1+(s-1)*b
        lowB=lambda b:1+np.maximum(0,(s-h)*b-(1-h))
        # Extremize the piecewise linear lower-bound argument over per-block a intervals.
        al=np.maximum(w/4,(m@ql).max(2))
        ah=np.minimum(w,(m@qh).max(2))
        # Incompatible sample intervals give a vacuous model interval.
        bad=al>ah+1e-13
        ah=np.maximum(ah,al)
        al=np.where(bad,w/4,al)
        ah=np.where(bad,w,ah)
        bh=np.maximum(0,2*ah-w).sum(1)
        arg=lambda a:(s-h+2*(1-h))*np.maximum(0,2*a-w)-4*(1-h)*a
        joint_lo=1+np.maximum(0,1-h+arg(np.clip(w/2,al,ah)).sum(1))
        vlo,vhi=m@vl,m@vh
        wl=np.maximum(np.maximum(vlo,-vhi),0).sum(2)/w-1
        wh=np.maximum(abs(vlo),abs(vhi)).sum(2)/w-1
        W=abs(m@vec).sum(2)/w-1
        rom=lambda z:1+(np.maximum(0,z)*w).sum(1)
        pred=lower(g,b);measured=rom(W)
        item=dict(G=g,B=b,H=-np.log2(g),W=W,Wlo=wl,Whi=wh,R=measured,Rlo=rom(wl),Rhi=rom(wh),
                  pred=pred,high=upper(b),B_only=lowB(b),pred_lo=joint_lo,B_only_hi=lowB(bh),
                  cert=(joint_lo>1+1e-12)&(lowB(bh)<=1+1e-12)&~bad.any(1),Glo=al.sum(1),Ghi=ah.sum(1))
        if allplans:
            rawW=abs(m@raw).sum(2)/w-1
            item.update(rawW=rawW,rawR=rom(rawW),raw_components=raw,physical_components=vec,
                        radial_excess=np.maximum(0.,lengths-1.))
            # The T or F output only enters this independent diagnostic, never the prediction.
            ref=(p@(C*np.array([1,-1,1])))*VEC[probe]
            delta=np.linalg.norm(m@vec-ref,axis=2).sum(1)
            mix=np.einsum('kl,nlij->nkij',m,off)
            dist=abs(np.linalg.eigvalsh(mix)).sum((1,2))
            obs=bell_en(m,mats)
            item.update(E=obs,delta_input=delta,delta_Choi=dist,Bell_off_F=np.linalg.norm(mix,axis=(2,3)).sum(1),
                        excess_outside=np.maximum.reduce([pred-measured,measured-upper(b),np.zeros(len(x))]),
                        widened_low=np.maximum(1,pred-F*delta),widened_high=np.minimum(F,upper(b)+F*delta),
                        pred_hi=upper(bh),invalid_intervals=bad.any(1),
                        bell_discrepancy=abs(2**obs-1-b),B_allowance=2*dist)
        result[name]=item
    return result

def main():
    batches=prepare()
    data={}
    for i,mode in enumerate(['ideal','readout','rotation','relaxation']):
        raw=[];x=samples(mode,8192,1,np.random.default_rng(20261235+i))
        for b in batches:
            vals=[]
            for j,k in enumerate(b['indices']):
                part=x[0,k//15,k%15,:2**b['n']]
                vals.append(dict(circuit_index=j,counts={format(t,'0%db'%b['n'])[::-1]:int(a) for t,a in enumerate(part)}))
            raw.append(vals)
        (OUT/(mode+'.json')).write_text(json.dumps(raw))
        np.testing.assert_array_equal(parse(raw,{1:[0],2:[1,0]},8192),x)
        for n,arr in [(0,samples(mode,0,1,None)),(8192,x)]:
            for probe in VEC:
                a=analysis(arr,n,probe)
                data[f'{mode}_{probe}_{n}']={name:{k:v[0].tolist() for k,v in row.items()} for name,row in a.items()}
                if mode=='ideal' and n==0:
                    val=a['entropy']
                    assert max(abs(val['G']-.625),abs(val['B']-.5),abs(val['pred']-val['R']),abs(val['high']-val['R']))<1e-12
                    assert abs((a['spectrum_Z']['R']-a['spectrum_X']['R'])-((T-1)/2 if probe=='T' else 0))<1e-12
                    assert abs(a['D1']['R']-a['D0']['R']-((1-1/T) if probe=='T' else 2-F))<1e-12
    (OUT/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    for tag in ['ideal_T_0','ideal_F_0','ideal_T_8192','rotation_T_0']:
        print(tag,{k:round(v,6) for k,v in data[tag]['entropy'].items() if k in ['G','B','pred_lo','pred','B_only','R','delta_Choi','delta_input']})
if __name__=='__main__':main()
