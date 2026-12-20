"""Reconstruct MQ02 experiments from anonymized counts."""
import csv, json
from scipy.special import rel_entr
from probes import (D, np, SPECS, VEC, analysis, binomial, bell_stats, plans, counts_array, old, bellbasis)
from power import bell_radius

DEST=D/'evidence'/'mq02'
def dump(name,x):
    (DEST/name).write_text(json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False),encoding='utf8')
def load(name):return json.loads((DEST/name).read_text(encoding='utf8'))
def chernoff(k,n,tail):
    q=k/n
    def solve(q):
        l=np.zeros_like(q,dtype=float);h=q.copy()
        for _ in range(55):
            p=(l+h)/2
            large=n*(rel_entr(q,p)+rel_entr(1-q,1-p))>-np.log(tail)
            l,h=np.where(large,p,l),np.where(large,h,p)
        return l
    return 2*solve(q)-1,1-2*solve(1-q)
def decode(data):
    assert len(data)==132 and [r['index'] for r in data]==list(range(132))
    arrays={}
    orders=[]
    for block in ('before','after','early','late'):
        rows=sorted([r for r in data if r['block']==block],key=lambda r:r['setting'])
        cal=block in ('before','after')
        assert [r['setting'] for r in rows]==list(range(6 if cal else 60))
        if cal:
            modes=[max(v['counts'],key=v['counts'].get) for v in rows]
            assert modes[:2]==['0','1'] and modes[2:] in (['00','01','10','11'],['00','10','01','11'])
            orders.append([0,1] if modes[3]=='01' else [1,0])
        assert orders[0]==orders[-1]
        vals=[]
        for i,r in enumerate(rows):
            width=(1+(i>=2)) if cal else len(SPECS[i]['basis'])
            assert r['shots']==(1024 if cal else 3072) and r['layout']==[19,20][:width]
            vals.append(counts_array(r['counts'],[0] if width==1 else orders[0],r['shots']))
        if cal:arrays[block]=[np.stack(v,axis=1)/1024 for v in [vals[:2],vals[2:]]]
        else:
            x=np.zeros((1,4,15,4))
            for i,v in enumerate(vals):x[0,i//15,i%15,:len(v)]=v
            arrays[block]=x
    return arrays,orders[0]
def mitigate(x,assignment):
    y=x.copy()
    for j in range(15):
        n=2 if j<6 else 4
        y[0,:,j,:n]=np.linalg.solve(assignment[int(j>=6)],y[0,:,j,:n].T).T
    return y
def summarize(x,n,ci):
    out={}
    rad=bell_radius(x,n,ci)[0] if n else None
    for probe in VEC:
        scores=analysis(x,n,probe,interval=ci)
        sub={}
        for name,row in scores.items():
            z={k:v[0].tolist() for k,v in row.items()}
            B=2**z['E']-1
            z.update(Bdirect=B)
            if n:
                r=float(rad@plans(probe)[name].sum(0))
                z.update(Elo=float(np.log2(1+max(0.,B-r))),Ehi=float(np.log2(1+min(1.,B+r))))
                z.update(compatible=bool(max(z['Rlo'],z['pred_lo'])<=min(z['Rhi'],z['pred_hi'])+1e-12))
            else:
                for key in ('cert','Glo','Ghi','pred_hi','pred_lo','B_only_hi','Rlo','Rhi','Wlo','Whi','invalid_intervals'):
                    z.pop(key,None)
            sub[name]=z
        out[probe]=sub
    if n:
        a=out['T']
        gap=lambda i,j:a[i]['Rlo']>a[j]['Rhi']+1e-12
        out['tests']=dict(A=gap('spectrum_Z','spectrum_X'),B=gap('conflict_Z','conflict_X') and a['conflict_X']['Elo']>a['conflict_Z']['Ehi'],
                          C=a['entropy']['cert'] and a['entropy']['Rlo']>1+1e-12,
                          D=gap('D1','D0'),E=gap('E_I','E_parity'))
    return out
def compare(x):
    mats,diag,_,_,off=bell_stats(x,0)
    b=bellbasis@mats[0]@bellbasis.T
    bell=dict(real=b.real.tolist(),imag=b.imag.tolist(),off_max=abs(off[0]).max((1,2)).tolist(),
              trace_norm=np.abs(np.linalg.eigvalsh(off[0])).sum(1).tolist(),diagonal=diag[0].tolist())
    for i,probe in enumerate(VEC):
        v=x[0,0,i*3:i*3+3,:2]@old.W
        v/=max(1.,np.linalg.norm(v))
        bell[probe]=dict(bloch=v.tolist(),infidelity=float((1-v@VEC[probe])/2),
                         trace_norm=float(np.linalg.norm(v-VEC[probe])))
    return bell
def run():
    data=load('counts.json')
    arr,positions=decode(data)
    x=arr['early']+arr['late']
    results={}
    diagnostic=dict(order=positions,start=data[0]['started'],end=data[-1]['finished'],n_tasks=len(data),
                    n_shots=sum(r['shots'] for r in data),
                    execution_s=sum(r['execution_s'] for r in data))
    for block in ('early','late','pooled'):
        z,n,ci=(x,6144,chernoff) if block=='pooled' else (arr[block],3072,binomial)
        results[block]=summarize(z,n,ci)
        diagnostic[block]=compare(z/n)
        print(block,results[block]['tests'])
    average=[(a+b)/2 for a,b in zip(arr['before'],arr['after'])]
    for block,mats in [('before',arr['before']),('after',arr['after']),('average',average)]:
        diagnostic[block]=[dict(assignment=m.tolist(),error=(1-m.diagonal()).tolist(),condition=float(np.linalg.cond(m))) for m in mats]
        corrected=mitigate(x/6144,mats)
        results['inverse_'+block]=summarize(corrected,0,binomial)
        diagnostic['inverse_'+block]=compare(corrected)
    dump('diagnostics.json',diagnostic)
    dump('results.json',results)
    columns='R Rlo Rhi rawR G Glo Ghi B Bdirect E Elo Ehi B_only B_only_hi pred high pred_lo pred_hi delta_input delta_Choi Bell_off_F excess_outside widened_low widened_high compatible'.split()
    with (DEST/'comparisons.csv').open('w',newline='',encoding='utf8') as f,(DEST/'witness.csv').open('w',newline='',encoding='utf8') as g:
        c=csv.writer(f);w=csv.writer(g)
        c.writerow(['block','probe','record',*columns])
        w.writerow(['block','probe','record','flag','weight','W','rawW','lower','upper'])
        for block,by_probe in results.items():
            for probe in VEC:
                for name,d in by_probe[probe].items():
                    c.writerow([block,probe,name,*[d.get(k) for k in columns]])
                    for j,weight in enumerate(plans(probe)[name].sum(1)):
                        w.writerow([block,probe,name,j,weight,d['W'][j],d['rawW'][j],d.get('Wlo',[None]*4)[j],d.get('Whi',[None]*4)[j]])
    for name in ['spectrum_X','spectrum_Z','entropy','sameB','D0','D1','E_U','E_V','E_parity','E_I']:
        z=results['pooled']['T'][name]
        print(name,*[round(z[k],5) for k in 'R Rlo Rhi G B E pred_lo pred high pred_hi delta_input delta_Choi'.split()])
if __name__=='__main__':
    run()
