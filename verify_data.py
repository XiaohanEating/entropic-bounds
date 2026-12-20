"""Validate data-v1, rebuild monthly layouts, optionally unpack the saved simulations."""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path
import polars as pl
from polars.testing import assert_frame_equal

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'research'/folder) for folder in ('pilot','bounds/simulation','encoding/simulation')]
import archive, channels, inventory

def main(folder,extract):
    expected={}
    for manifest in ['DATA.sha256','three-qubit.sha256']:
        for line in (ROOT/manifest).read_text().splitlines():
            sha,name=line.split()
            expected[name]=sha
    for name,sha in expected.items():
        path=folder/name
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as z:
                if name=='three-qubit.zip':
                    allowed={f'research/{stage}/evidence/{noise}/{i:03}.parquet' for stage in ('pilot','entropy')
                             for noise in ('depol','phase') for i in range(144)}
                else:
                    allowed={f'research/bounds/evidence/{path.stem}/{i:03}.npz' for i in range(192)}
                assert set(z.namelist())==allowed and len(z.namelist())==len(allowed)
                if extract:z.extractall(ROOT)
    archive.DATA=folder/'calibrations.parquet'
    paths,_,states=archive.manifest()
    assert_frame_equal(paths,pl.read_csv(archive.OUT/'paths.csv'))
    assert_frame_equal(states.sort('chip','month','a','b'),
                       pl.read_parquet(archive.OUT/'states.parquet').sort('chip','month','a','b'))
    for kind in ('path','star'):
        graphs,total=channels.graphs(kind)
        assert_frame_equal(graphs,pl.read_parquet(channels.OUT/(kind+'.parquet')))
    original=inventory.TABLE.read_bytes()
    inventory.inventory(archive.DATA)
    assert inventory.TABLE.read_bytes()==original
    print('Verified six data files, monthly states, paths, chains, stars and coverage.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,help='Location of the six data-v1 files')
    parser.add_argument('--extract',action='store_true',help='Unpack all 1,344 simulation files in this copy')
    args=parser.parse_args()
    main(args.folder,args.extract)
