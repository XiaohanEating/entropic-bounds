from probes import *
def test_exact():
    v=samples('ideal',0,1,None)
    for probe in VEC:
        a=analysis(v,0,probe)
        for row in a.values():
            np.testing.assert_allclose(row['pred'],row['pred_lo'],atol=1e-12)
            np.testing.assert_allclose(row['B_only_hi'],row['B_only'],atol=1e-12)
            assert row['excess_outside'][0]<1e-12
            assert row['delta_input'][0]<1e-12
        for k in ('spectrum_X','spectrum_Z','conflict_X','conflict_Z','E_parity'):
            assert abs(a[k]['pred'][0]-a[k]['B_only'][0])<1e-12
        assert abs(a['entropy']['R'][0]-a['sameB']['R'][0])>.2
        assert abs(a['entropy']['B'][0]-a['sameB']['B'][0])<1e-12
        assert abs(a['D0']['B'][0]-a['D1']['B'][0])<1e-12
    assert analysis(v,0,'T')['entropy']['cert'][0]
    assert not analysis(v,0,'F')['entropy']['cert'][0]
def test_no_probe_leakage():
    x=samples('readout',2048,4,np.random.default_rng(20261240))
    a=analysis(x,2048,'T')
    x[:,:,:6,:]=0
    x[:,:,:6,0]=2048
    b=analysis(x,2048,'T')
    for name in a:
        for k in ['G','B','pred','pred_lo','high','B_only_hi']:
            np.testing.assert_array_equal(a[name][k],b[name][k])
    assert not np.array_equal(a['entropy']['R'],b['entropy']['R'])
def test_seven_and_roundtrip():
    scores=json.loads((OUT.parent/'optimal.json').read_text())['point']
    j=analysis(samples('ideal',0,1,None),0,'T')
    for name in scores:
        for k in ['G','B','R','E']:np.testing.assert_allclose(j['E_'+name][k],scores[name][k],atol=1e-12)
    x=parse(json.loads((OUT/'ideal.json').read_text()),{1:[0],2:[1,0]},8192)
    assert x.shape==(1,4,15,4)
    assert np.all(x.sum(-1)==8192)
def test_compatibility():
    d=json.loads((OUT/'results.json').read_text())
    for case in d.values():
        for v in case.values():
            assert v['widened_low']-1e-12<=v['R']<=v['widened_high']+1e-12
            assert v['bell_discrepancy']<=v['B_allowance']+1e-12

def test_physical_point_raw_bands():
    x=samples('ideal',8192,8,np.random.default_rng(20261241))
    a=analysis(x,8192,'F')['identity']
    assert (a['rawR']>F).any()
    assert np.max(a['R'])<=F+1e-12
    np.testing.assert_allclose(a['raw_components'],x[:,:,3:6,:2]@old.W/8192)
    assert np.max(np.linalg.norm(a['physical_components'],axis=2))<=1+1e-12
    lo,hi=binomial(x[:,0,3:6,0],8192,.05/264)
    np.testing.assert_allclose(a['Wlo'][:,0],np.maximum(np.maximum(lo,-hi),0).sum(1)-1)
    np.testing.assert_allclose(a['Whi'][:,0],np.maximum(abs(lo),abs(hi)).sum(1)-1)
