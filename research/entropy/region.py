"""Independent LP tests of both endpoints at fixed conditional min-entropy and Bell negativity."""
import numpy as np
import polars as pl
from itertools import product
from sharp import evaluate
from study import RESULT, R0, EPS


def region(g, b):
    return 1+np.maximum(0,(2+R0)*b-4*g+1), 1+(R0-1)*b


def endpoints(g,b):
    # First flag carries all the Bell negativity.
    p = max(0.,4*g-1-2*b)
    low = np.full((4,2),(1-p)/4)
    low[:,0] = [(p+b)/2,0.,0.,(p-b)/2]
    upper = np.zeros((4,2))
    upper[0] = [b,g-b]
    upper[1:,1] = (1-g)/3
    return np.maximum(low,0.),np.maximum(upper,0.)


def verify():
    rows = []
    for b,f in product(np.linspace(0,1,13).tolist()+[1/R0],np.linspace(0,1,9)):
        g = (1+3*b+f*(1-b))/4
        for kind,prob,target in zip(["lower","upper"],endpoints(g,b),region(g,b)):
            v,primal,dual,e,h,rom = evaluate(prob)
            assert max(abs(2**e-1-b),abs(2**(-h)-g),abs(rom-target),abs(prob.sum()-1))<EPS
            assert max(abs(v-target),primal,dual)<1e-9
            rows.append(dict(beta=b,g=g,side=kind,h=h,en=e,rom=v,target=target,err=abs(v-target),primal=primal,dual=dual))
    print("extreme distributions",len(rows),max(r["err"] for r in rows))
    pl.DataFrame(rows).write_csv(RESULT/"region.csv")
    rng = np.random.default_rng(20261230)
    for count,alpha in product((1,2,4,8),(.05,1.,10.)):
        q = rng.dirichlet(np.full(4*count,alpha),10000).reshape(-1,4,count)
        p = q.sum(1)
        g = q.max(1).sum(1)
        b = np.maximum(0,2*q.max(1)-p).sum(1)
        x = q[:,0]+q[:,1]-q[:,2]-q[:,3]
        y = q[:,0]-q[:,1]+q[:,2]-q[:,3]
        r = np.maximum(p,(abs(x)+abs(y))/R0).sum(1)
        lo,hi = region(g,b)
        assert np.min([g-(1+3*b)/4,(1+b)/2-g,r-lo,hi-r])>=-EPS
    print("interior distributions checked",12*10000)


if __name__=="__main__":
    verify()
