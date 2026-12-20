"""Independent LP checks for sharp entropy-only bounds on flagged single-qubit Pauli noise."""
import json
import numpy as np
from study import I, X, Y, Z, R0, EPS, RESULT, lp, scores, local

def evaluate(dist):
    T = np.array([1.,np.exp(1j*np.pi/4)])/R0
    bell = np.array([1.,0.,0.,1.])/R0
    m = np.zeros((4,4),complex)
    ch = np.zeros((8,8),complex)
    for i,op in enumerate(local):
        for j in (0,1):
            t = np.kron(op@T,np.eye(2)[j])
            b = np.kron(np.kron(I,op)@bell,np.eye(2)[j])
            m += dist[i,j]*np.outer(t,t.conj())
            ch += dist[i,j]*np.outer(b,b.conj())
    rv,primal,dual = lp(m)
    e = np.log2(np.linalg.norm(ch.reshape(2,4,2,4).transpose(2,1,0,3).reshape(8,8),ord='nuc'))
    info = scores(dist[None,:,:])
    return rv,primal,dual,e,info['Hinf'][0],info['rom'][0]


def check():
    g0 = (1+1/R0)/2
    points = []
    for g in np.sort(np.r_[np.linspace(.25,1,61),g0]):
        w = (4*g-1)/3
        low = np.array([g,0.,0.,1-g]) if g>=.5 else np.r_[g,np.full(3,(1-g)/3)]
        high = np.stack(([w,0.,0.,0.],np.full(4,(1-w)/4)),axis=1)
        for k,dist in [("low",np.outer(low,[w,1-w])),("high",high)]:
            v,res,dual,en,h,rom = evaluate(dist)
            ref = max(1.,R0*(2*g-1)) if k=="low" else 1+(R0-1)*w
            ref_n = max(0.,2*g-1) if k=="low" else w
            assert max(abs(ref-v),res,dual)<1e-9
            assert max(abs(ref-rom),abs(en-np.log2(1+ref_n)),abs(np.exp2(-h)-g))<EPS
            points.append(dict(g=g,kind=k,h=h,rom=v,err=abs(ref-v),e=en,res=res,dual=dual))
    print(len(points),max(p['err'] for p in points),[p for p in points if p['g']==g0])
    (RESULT/"bounds.json").write_text(json.dumps(points,indent=2,allow_nan=False),encoding="utf-8")

if __name__=="__main__":
    check()
