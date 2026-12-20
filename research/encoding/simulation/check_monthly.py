"""Reconstruct the two endpoint laws and all reported transition summaries."""
import json
import numpy as np
import polars as pl
from monthly import DEST, DATA, KEYS, TOL, evaluate, matches, inputs
from verify import enum, st, bootstrap
from scan import GRID


def checks():
    vals = np.array([[1.2, 1.2, 1.1, 1, 1, 1, 1],
                     [1.1, 1.3, 1.3, 1, 1, 1, 1],
                     [1.0, 1.0, 1.4, 1, 1, 1, 1]])
    m, _ = evaluate(vals, [0, 0, 0], [0, 1, 2], True)
    np.testing.assert_array_equal(m[0], [False, False, True])
    np.testing.assert_allclose(m[2], [0., .1, .4])
    np.testing.assert_allclose(m[9], [0., 0., 1.])
    df = pl.read_csv(DATA)
    src, dst, cells, groups = matches(df)
    keys = df.select('chip','a','b','c').rows()
    dates = np.array(df['month'].to_list(), dtype='datetime64[M]')
    assert np.all(dates[dst]-dates[src] == np.timedelta64(1,'M'))
    assert all(keys[a] == keys[b] for a,b in zip(src,dst,strict=True))
    assert np.array_equal(pl.read_csv(DEST/'pairs.csv')[:,:2].to_numpy(), np.c_[src,dst])
    assert inputs() == json.loads((DEST/'inputs.json').read_text())
    summary = pl.read_csv(DEST/'summary.csv')
    rates = df[:,5:].to_numpy()
    t = np.tile([2**-.5,2**-.5,0.],(len(df),1))
    maxima = {}
    for law, _, _ in GRID:
        with np.load(DEST/(law+'.npz')) as data:
            cube, masks, losses = (data[name] for name in ['cube','masks','losses'])
            assert np.array_equal(cells, data['cells']) and np.array_equal(data['keys'],KEYS)
            assert np.array_equal(data['configs'],st.GRIDS)
        assert np.all(masks > 0)
        forced = (masks[:,:,src] & masks[:,:,dst]) == 0
        assert np.all(losses >= 0)
        for k in range(len(cells)):
            rows = groups == k
            np.testing.assert_allclose(forced[:,:,rows].mean(2), cube[:,:,k,0], atol=1e-13)
            np.testing.assert_allclose(losses[:,:,rows].mean(2), cube[:,:,k,2], atol=1e-13)
        for j, obj in enumerate('GBR'):
            r = summary.filter((pl.col('law')==law)&(pl.col('objective')==obj)).row(0,named=True)
            x = cube[:,j]
            avg = np.mean([x[:,[s.startswith(chip+':') for s in cells]].mean((0,1))
                           for chip in sorted(set(df['chip']))],axis=0)
            lo,hi = np.quantile(bootstrap(x,cells,8), [.025,.975], axis=0)
            for i, key in enumerate(KEYS):
                if key == 'erase_magic' and obj != 'R':
                    continue
                np.testing.assert_allclose([avg[i],lo[i],hi[i]],
                      [r[key],r[key+'_lo'],r[key+'_hi']], atol=1e-13)
        if law not in ('depol','eta_12'):
            continue
        err = 0.
        for i,cfg in enumerate(st.GRIDS):
            q = st.joint(cfg, rates, 'depol' if law=='depol' else 'phase')
            # check.enum uses complements for the three balanced partitions.
            z = enum(q,t)[:,[0,1,2,3,5,4,6],:]
            gap = z.max(axis=1,keepdims=True) - z
            chosen = gap <= TOL
            np.testing.assert_array_equal(np.packbits(chosen,axis=1,bitorder='little')[:,0,:].T,masks[i])
            alt = (chosen[src]*np.where(chosen[dst],0.,gap[dst])).sum(1)/chosen[src].sum(1)
            err = max(err,abs(alt.T-losses[i]).max())
        assert err < TOL
        maxima[law] = float(err)
    print('Verified 14 laws, 42 result rows, all monthly optima at both endpoints.',maxima)


if __name__=='__main__':
    checks()
