"""Extrema over the same 132-mean confidence box. Linear programs use raw signs."""
from paired import forms,CONTRASTS
from measure import np,decode,load,DEST,plans,chernoff,csv
from scipy.optimize import linprog

def lower(A,B,lo,hi):
    # inf_y max_i A_i(y) - max_j B_j(y) = min_j inf_y [max_i A_i(y)-B_j(y)].
    ca,a=A;cb,b=B
    # Repeatedly dominated forms cannot determine the maximum in this box.
    def prune(c,v):
        l=c+np.maximum(v,0)@lo+np.minimum(v,0)@hi
        h=c+np.maximum(v,0)@hi+np.minimum(v,0)@lo
        return h>=l.max()-1e-12
    ix=prune(ca,a);jx=prune(cb,b)
    a=a[ix];ca=ca[ix]
    lhs=np.column_stack([a,-np.ones(len(a))])
    bounds=[*zip(lo,hi),(None,None)]
    ans=float('inf')
    for beta,d in zip(cb[jx],b[jx]):
        fit=linprog(np.r_[-d,1.],A_ub=lhs,b_ub=-ca,bounds=bounds,method='highs')
        if not fit.success:raise RuntimeError('epigraph optimization failed')
        # A convex combination of the A_i is a global minorant. Minimize it
        # exactly on the box. This uses solver multipliers only as weights.
        weights=np.maximum(0,-fit.ineqlin.marginals)
        weights/=weights.sum()
        z=weights@a-d
        bound=weights@ca-beta+np.minimum(z*lo,z*hi).sum()
        assert abs(bound-(fit.fun-beta))<1e-7
        ans=min(ans,bound)
    return ans
def compare(raw,n,probe):
    j=0 if probe=='T' else 3
    lo,hi=chernoff(raw[0,:,j:j+3,0].reshape(-1),n,.05/264)
    maps=plans(probe)
    items=[]
    for left,right in CONTRASTS+[(f'E_I',f'E_{k}') for k in ('U','V','X','Y','Z')]:
        a,b=forms(maps[left]),forms(maps[right])
        l=lower(a,b,lo,hi);h=-lower(b,a,lo,hi)
        items.append(dict(probe=probe,positive=left,negative=right,low=l,high=h))
    return items
if __name__=='__main__':
    blocks,_=decode(load('counts.json'))
    raw=blocks['early']+blocks['late']
    results=load('results.json')['pooled']
    rows=[]
    for probe in ['T','F']:
        for row in compare(raw,6144,probe):
            a,b=results[probe][row['positive']],results[probe][row['negative']]
            assert row['low']-1e-10<=a['rawR']-b['rawR']<=row['high']+1e-10
            assert row['low']>=a['Rlo']-b['Rhi']-1e-10 and row['high']<=a['Rhi']-b['Rlo']+1e-10
            rows.append(row)
            print(probe,row['positive'],row['negative'],round(row['low'],6),round(row['high'],6))
    with (DEST/'shared.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
