"""One-bit policies fitted at t-1 and evaluated at t on exactly matched circuits."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import polars as pl
import scan

ROOT = scan.D.parents[1]
DEST = scan.OUT / 'monthly'
DATA = scan.st.OUT / 'paths.csv'
KEYS = ('switch', 'lose_optimum', 'loss', 'best_loss', 'worst_loss', 'first_loss',
        'parity_loss', 'old_tie', 'switch_1e6', 'erase_magic', 'forced_loss')
TOL = scan.EPS


def matches(df):
    index = {(chip, np.datetime64(m, 'M'), *sites): j
             for j, (chip, m, *sites) in enumerate(df[:, :5].iter_rows())}
    assert len(index) == len(df)
    pairs = [(index[chip, m - 1, *sites], j, chip + ':' + str(m))
             for (chip, m, *sites), j in index.items() if (chip, m - 1, *sites) in index]
    rows, cols, labels = zip(*pairs)
    cells, groups = np.unique(labels, return_inverse=True)
    return np.array(rows), np.array(cols), cells, groups


def evaluate(values, src, dst, magic=False):
    gap = values.max(axis=1, keepdims=True) - values
    old, new = gap[src], gap[dst]
    prev, now = old <= TOL, new <= TOL
    count = prev.sum(axis=1)
    need = ~(prev & now).any(axis=1)
    loss = np.where(now, 0., new)
    reuse = (loss * prev).sum(axis=1) / count
    minimum = np.where(prev, loss, np.inf).min(axis=1)
    maximum = np.where(prev, loss, 0.).max(axis=1)
    assert np.array_equal(minimum > 0, need)
    assert np.all((minimum <= reuse + TOL) & (reuse <= maximum + TOL))
    erased = np.zeros_like(reuse)
    if magic:
        target = values[dst] > 1 + TOL
        erased = target.any(axis=1) * ((~target & prev).sum(axis=1) / count)
    result = (need, (prev & ~now).sum(axis=1) / count, reuse, minimum, maximum,
              loss[np.arange(len(src)), prev.argmax(axis=1)], loss[:, 6], count > 1,
              ~((old <= 1e-6) & (new <= 1e-6)).any(axis=1), erased, reuse * need)
    # Bit i represents column i of scan.MASK. A mask is stored once per path-month.
    masks = np.packbits(gap <= TOL, axis=1, bitorder='little').ravel()
    return result, masks


def inputs():
    files = [DATA, Path(__file__), Path(scan.__file__), Path(scan.st.__file__),
             scan.D / 'monthly-protocol.md', scan.D.parent / 'pilot/model.py']
    return {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def run():
    DEST.mkdir(exist_ok=True)
    lock = DEST / 'inputs.json'
    if lock.exists():
        assert json.loads(lock.read_text()) == inputs(), 'Inputs changed. Use a fresh output folder.'
    else:
        lock.write_text(json.dumps(inputs(), indent=2), encoding='utf8', newline='\n')
    df = pl.read_csv(DATA)
    rates = df[:, 5:].to_numpy()
    src, dst, cells, groups = matches(df)
    assert len(src) == 7995 and len(cells) == 36
    counts = np.bincount(groups)
    pl.DataFrame({'source_row': src, 'target_row': dst, 'cell': cells[groups]}).write_csv(DEST/'pairs.csv')
    powers = [scan.compile_powers(c) for c in scan.st.GRIDS]
    print('Matched transitions, cells, configurations', len(src), len(cells), len(powers), flush=True)
    output, per_month = [], []
    for name, sx, cz in scan.GRID:
        start = time.perf_counter()
        path = DEST / (name + '.npz')
        if not path.exists():
            shape = (len(powers), 3)
            cube = np.empty((*shape, len(cells), len(KEYS)))
            masks = np.empty((*shape, len(df)), dtype=np.uint8)
            losses = np.empty((*shape, len(src)))
            for i, power in enumerate(powers):
                q = scan.joint(rates, power, sx, cz)
                for j, vals in enumerate(scan.scores(q)):
                    stats, masks[i, j] = evaluate(vals, src, dst, magic=j == 2)
                    losses[i, j] = stats[2]
                    for k, values in enumerate(stats):
                        cube[i,j,:,k] = np.bincount(groups, weights=values) / counts
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, cube=cube, masks=masks, losses=losses, keys=KEYS,
                                objectives=['G','B','R'], cells=cells, configs=scan.st.GRIDS)
            tmp.replace(path)
        with np.load(path) as data:
            cube = data['cube']
            assert np.array_equal(data['cells'], cells)
        for j, obj in enumerate('GBR'):
            stat = scan.st.aggregate(cube[:,j], cells, KEYS)
            row = dict(law=name, eta_sx=sx, eta_cz=cz, objective=obj, pairs=len(src),
                       decisions=len(src)*len(powers))
            for metric in KEYS:
                if metric == 'erase_magic' and obj != 'R':
                    continue
                for key, suffix in (('mean',''), ('lo','_lo'), ('hi','_hi')):
                    row[metric+suffix] = stat[key][metric]
            row['conditional_loss'] = row['forced_loss']/row['switch'] if row['switch'] else None
            output.append(row)
            for cell, n, means in zip(cells, counts, cube[:,j].mean(axis=0), strict=True):
                chip, month = cell.split(':')
                per_month.append(dict(law=name, objective=obj, chip=chip, month=month,
                                    pairs=int(n), **dict(zip(KEYS, means))))
        print(name, round(time.perf_counter()-start,2), 's', path.stat().st_size, flush=True)
    pl.DataFrame(output, infer_schema_length=None).write_csv(DEST/'summary.csv')
    pl.DataFrame(per_month).write_csv(DEST/'device_months.csv')


if __name__ == '__main__':
    run()
