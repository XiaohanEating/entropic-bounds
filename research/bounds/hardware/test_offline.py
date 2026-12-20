from replay import *
from intervals import intervals
from prepare import counts_array,compile_batches
import pytest
def test_count_order():
    assert counts_array({'01':2,'10':5},[1,0],7).tolist()==[0,5,2,0]
    for data in [{'01':3.1},{'1':1},{'99':1},{'01':-1},{}]:
        with pytest.raises(ValueError):counts_array(data,[1,0])
    assert Result('offline','test','COMPLETED',dict(memory=['01','01','10'])).get_counts()=={'01':2,'10':1}
def test_serialization():
    assert json.loads(json.dumps(compile_batches(specs)))==batches
    for b in batches:
        for j,p in zip(b['indices'],b['payloads']):
            assert sorted((p['initial_layout'].index(o['qubits'][0]),o['clbits'][0]) for o in p['instructions'] if o['name']=='measure')==[(i,i) for i in range(b['n'])]
            np.testing.assert_allclose(probability(specs[j],'ideal'),probability(specs[j],'ideal',p),atol=1e-13)
def test_sharp_points():
    for x in np.linspace(0,.5,7):
        for z in np.linspace(0,.5,7):
            w=np.outer([1-x,x],[1-z,z]).ravel()
            v=np.array([probability(s,'ideal')@W for s in specs if s['probe']=='T']).reshape(4,3)
            for k,r in [('spectrum_X',T*(1-2*z)),('spectrum_Z',T*(1-x)),('spectrum_full',T),('spectrum_none',T*(1-x)*(1-2*z))]:
                m=(PLANS[k]>0)*w
                assert abs(np.maximum(m.sum(1),abs(m@v).sum(1)).sum()-max(1,r))<1e-12
def test_replay():
    obj=json.loads((OUT/'replay.json').read_text())
    for mode in ['ideal','rotation','relaxation','readout']:
        records=json.loads((OUT/(mode+'.json')).read_text())
        v=recover(specs,batches,records,POS,N)
        lim=intervals(v)
        if mode!='readout':
            for k,z in obj[mode]['exact'].items():
                assert lim[k][0]-1e-12<=z<=lim[k][1]+1e-12
        records[0].reverse()
        with pytest.raises(ValueError):recover(specs,batches,records,POS,N)
    assert abs(obj['rotation']['exact']['identity_R']-1)<1e-12
    assert abs(obj['relaxation']['exact_diagnostic']['offset']-.1)<1e-12
