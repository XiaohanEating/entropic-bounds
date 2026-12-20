"""Offline LQCloud circuit preparation and validated bit-string import. No provider."""
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
from lqcloud import QuantumCircuit
from lqcloud.backend.serialization import serialize_circuit,deserialize_circuit,serialize_circuits
from lqcloud.job.result import Result,BatchResult
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'lqcloud'))
from settings import settings,build
OUT=ROOT/'evidence'/'sdk'
OUT.mkdir(parents=True,exist_ok=True)

def spec(probe,basis,ops,**kw):
    ops=ops+[('barrier',)]
    for i,a in enumerate(basis):
        if a=='Y':ops.append(('sdg',i))
        if a!='Z':ops.append(('h',i))
    return dict(probe=probe,basis=basis,ops=ops+[('measure',j,j) for j in range(len(basis))],**kw)

def additional():
    for n in range(1,5):
        for bits in product(range(2),repeat=n):
            yield spec('readout','Z'*n,[('x',i) for i,b in enumerate(bits) if b],bits=''.join(map(str,bits)))
    for state,axis in product(['+X','-X','+Y','-Y','+Z','-Z'],'XYZ'):
        ops=[('x',0)] if state[0]=='-' else []
        if state[1]!='Z':ops.append(('h',0))
        if state[1]=='Y':ops.append(('s',0))
        yield spec('process',axis,ops,state=state)
    for (u,v,w),axis in product(product(range(2),repeat=3),'XYZ'):
        ops=[('h',0),('t',0),('barrier',)]
        for on,fault in zip((u,v,w),[[('x',1)],[('z',0),('x',1)],[('z',0),('x',2)]]):
            if on:ops+=fault
            ops.append(('barrier',))
        yield spec('collision',axis+'ZZ',ops,history=[u,v,w])
    for probe,bases in [('nativeT','XYZ'),('nativeBell',[''.join(x) for x in product('XYZ',repeat=2)])]:
        # Mapping order: target, two neighbouring ancillas, optional Bell reference.
        for b in bases:
            for order in [(1,2),(2,1)]:
                ops=[('h',0),('t',0)] if probe=='nativeT' else [('h',3),('cx',3,0)]
                for j in (*order,*order[::-1]):ops.extend([('barrier',),('cx',0,j)])
                yield spec(probe,b[0]+'ZZ'+b[1:],ops,order=order)

def compile_batches(specs,layouts=None,seed=20261229):
    rng=np.random.default_rng(seed)
    batches=[]
    for n in range(1,5):
        ids=rng.permutation([j for j,r in enumerate(specs) if len(r['basis'])==n]).tolist()
        layout=list(range(n))[::-1] if layouts is None else list(layouts[n])
        circuits=[build(specs[i],QuantumCircuit) for i in ids]
        payloads=serialize_circuits(circuits,initial_layout=layout,readout_correction=False,dynamic_decoupling=False)
        for c,p in zip(circuits,payloads,strict=True):
            assert serialize_circuit(c,initial_layout=layout,readout_correction=False,dynamic_decoupling=False)==p
            back=deserialize_circuit(json.loads(json.dumps(p)))
            replay=serialize_circuit(back,initial_layout=layout,readout_correction=False,dynamic_decoupling=False)
            assert p==replay,(p,replay)
        batches.append(dict(n=n,indices=ids,layout=layout,payloads=payloads))
    return batches

def counts_array(counts,positions,shots=None):
    """positions[i] indexes the server string character measuring logical bit i."""
    n=len(positions)
    if sorted(positions)!=list(range(n)):raise ValueError('invalid bit order')
    v=np.zeros(2**n,dtype=np.int64)
    for key,k in counts.items():
        if len(key)!=n or set(key)-set('01') or type(k)!=int or k<0:raise ValueError('invalid counts')
        v[int(''.join(key[i] for i in positions),2)]+=k
    if not v.sum() or (shots is not None and v.sum()!=shots):raise ValueError('invalid shot total')
    return v
def recover(specs,batches,raw,positions,shots):
    rows=[None]*len(specs)
    if len(batches)!=len(raw):raise ValueError('missing batch')
    for batch,records in zip(batches,raw):
        ids=batch['indices']
        if len(ids)!=len(records):raise ValueError('missing child')
        results=[]
        for j,payload in enumerate(records):
            if payload.get('circuit_index')!=j:raise ValueError('child order')
            if 'counts' in payload:counts_array(payload.get('raw_counts',payload['counts']),positions[batch['n']],shots)
            results.append(Result('offline','replay','COMPLETED',payload))
        parsed=BatchResult('offline','replay','COMPLETED',results).get_counts()
        for i,d in zip(ids,parsed,strict=True):
            if rows[i] is not None or len(specs[i]['basis'])!=batch['n']:raise ValueError('setting mismatch')
            rows[i]=counts_array(d,positions[batch['n']],shots)
    if any(q is None for q in rows):raise ValueError('incomplete block')
    return rows

if __name__=='__main__':
    specs=list(settings())+list(additional())
    batches=compile_batches(specs)
    (OUT/'settings.json').write_text(json.dumps(specs,indent=2))
    (OUT/'batches.json').write_text(json.dumps(batches,indent=2))
    print('offline circuits',len(specs),[len(x['indices']) for x in batches])
