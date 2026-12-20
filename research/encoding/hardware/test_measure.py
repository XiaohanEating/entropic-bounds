import numpy as np
from measure import chernoff,decode,load,summarize,plans,DEST,compare
from paired import endpoints
from probes import samples,old,analysis

def test_chernoff():
    k=np.arange(101)
    lo,hi=chernoff(k,100,.001)
    assert lo[0]==-1 and hi[-1]==1
    np.testing.assert_allclose(lo,-hi[::-1])
    assert np.all(lo<=k/50-1) and np.all(hi>=k/50-1)
    assert abs((1+lo[-1])/2-.001**.01)<1e-12

def test_pairing():
    x=samples('readout',3072,1,np.random.default_rng(17))
    v=analysis(x,3072,'T')
    for a,b in [('E_I','E_parity'),('D1','D0'),('entropy','sameB')]:
        y=(x[0,:,:3,:2]@old.W/3072).ravel()
        z,l,h=endpoints(plans('T')[a],plans('T')[b],y,3072,.005)
        assert l<=z<=h
        assert abs(z-(v[a]['rawR']-v[b]['rawR'])[0])<1e-12

def test_mq02():
    rows=load('counts.json')
    arr,order=decode(rows)
    assert order==[0,1]
    assert sum(sum(d['counts'].values()) for d in rows)==380928
    raw=arr['early']+arr['late']
    saved=load('results.json')['pooled']
    assert summarize(raw,6144,chernoff)==saved
    for probe in ['T','F']:
        for key,z in saved[probe].items():
            assert z['Rlo']<=z['rawR']+1e-12 and z['Rhi']>=z['rawR']-1e-12
            assert not z['invalid_intervals']
            assert z['bell_discrepancy']<=z['B_allowance']+1e-12
            assert z['widened_low']-1e-12<=z['R']<=z['widened_high']+1e-12
            assert abs(z['R']-1-np.maximum(z['W'],0)@plans(probe)[key].sum(1))<1e-12
    # Reconstruct the identity/complete-depolarization mixture directly from frequencies.
    r=raw[0,:,:3,:2]@old.W/6144
    np.testing.assert_allclose(saved['T']['entropy']['rawR'],.5*max(1,abs(r[0]).sum())+.5*max(1,abs(r.mean(0)).sum()))
    assert np.allclose(compare(raw/6144)['diagonal'],load('diagnostics.json')['pooled']['diagonal'])

def test_common_box_and_bell_certificate():
    from crosscheck import independent,bell_bounds
    from shared import compare as ranges
    from probes import bell_stats
    a,_=decode(load('counts.json'))
    x=a['early']+a['late']
    check=independent(x,6144)
    for probe in check:
        rows=ranges(x,6144,probe)
        assert all(row['low']>0 for row in rows if row['positive']=='E_I')
        row=next(row for row in rows if row['negative']=='E_parity')
        np.testing.assert_allclose([row['low'],row['high']],check[probe],rtol=0,atol=1e-12)
    b=bell_bounds(x,6144)
    assert b['B_U_minus_V'][0]>0 and b['identity_XY'][1]<0
    # Exhibit physical states inside the region. This also checks the axis ordering.
    v=x[0,:,6:,:]
    signs=np.stack([v[:,:,0]+v[:,:,1],v[:,:,0]+v[:,:,2],v[:,:,0]+v[:,:,3]],axis=-1)
    lo,hi=chernoff(signs,6144,.05/264)
    ops=np.stack([[np.kron(i,old.I),np.kron(old.I,j),np.kron(i,j)] for i in old.P for j in old.P])
    fitted=np.einsum('aij,pqji->apq',bell_stats(x,6144)[0][0],ops).real
    assert (lo<=fitted).all() and (fitted<=hi).all()
    lo,hi=chernoff(x[0,:,:6,0],6144,.05/264)
    v=x[0,:,:6,:2].reshape(8,3,2)@old.W/6144
    fitted=(v/np.maximum(1,np.linalg.norm(v,axis=1,keepdims=True))).reshape(4,6)
    assert (lo<=fitted).all() and (fitted<=hi).all()
