"""Offline replication from de-identified data, without any provider connection."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, re
R=Path(__file__).resolve().parents[3]
D=R/'research/encoding'
os.environ.update(PYTHONUTF8='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',POLARS_MAX_THREADS='4')
def run(*args):
    result=subprocess.run([sys.executable,'-B',*args],cwd=R,capture_output=True,encoding='utf8',errors='replace')
    print(args[-1],result.returncode,flush=True)
    if result.returncode:
        print(result.stdout[-1800:],result.stderr[-1200:])
        result.check_returncode()
    if '-m' in args:print(result.stdout[-190:])
def main():
    manifest=R/'SHA256.json'
    if manifest.exists():
        h=json.loads(manifest.read_text(encoding='utf8'))
        bad=[n for n,v in h.items() if not (R/n).is_file() or hashlib.sha256((R/n).read_bytes()).hexdigest()!=v]
        assert not bad,bad
        print('Verified files:',len(h))
    targets=['optimal.json','audit/audit.json','verification.json','mq02/results.json','mq02/diagnostics.json','mq02/crosscheck.json','mq02/paired.csv','mq02/shared.csv','mq02/robustness.json']
    expected={k:(D/'evidence'/k).read_bytes() for k in targets}
    for script in ['theory/check.py','theory/independent_audit.py','hardware/measure.py','hardware/nonpauli_confidence.py','hardware/paired.py','hardware/shared.py','hardware/crosscheck.py','simulation/check_monthly.py','simulation/verify.py']:
        run('research/encoding/'+script)
    run('-m','pytest','-q','--disable-warnings','-p','no:cacheprovider','research/encoding/hardware','research/bounds/hardware')
    for k,v in expected.items():
        actual=(D/'evidence'/k).read_bytes()
        if k.endswith('.json'):assert json.loads(v)==json.loads(actual),k
        else:assert actual==v,k
    print('Nine reference outputs reproduced.')
if __name__=='__main__':main()
