"""Exploratory shared-count contrasts. No optimization of settings or model fitting."""
from itertools import product
from measure import load,decode,dump,DEST,np,plans,old
import csv

# A linear form for each of the eight octahedron facets plus the trace floor.
FACES=np.array([(0,0,0),*product((-1,1),repeat=3)])
def forms(m):
    choices=np.array(list(product(range(9),repeat=len(m))))
    v=np.einsum('kl,pka->pla',m,FACES[choices])
    return (choices==0)@m.sum(1),v.reshape(len(v),-1)
def endpoints(m,n,y,shots,alpha):
    ca,a=forms(m);cb,b=forms(n)
    offset=ca[:,None]-cb
    coeff=a[:,None,:]-b[None,:,:]
    mean=offset+coeff@y
    # For each pair a fixed linear contrast in the raw +/-1 signs.
    # The sum of squared ranges is 4||coeff||^2/shots.
    radius=np.linalg.norm(coeff,axis=2)*np.sqrt(2*np.log(2*mean.size/alpha)/shots)
    return [float(mean.min(1).max()),float((mean-radius).min(1).max()),float((mean+radius).max(0).min())]
CONTRASTS=[('spectrum_Z','spectrum_X'),('conflict_Z','conflict_X'),('entropy','sameB'),('D1','D0'),('E_I','E_parity')]
def main():
    arr,_=decode(load('counts.json'))
    rows=[]
    for block in ['early','late','pooled']:
        x=arr['early']+arr['late'] if block=='pooled' else arr[block]
        shots=x[0,0,0].sum()
        for probe,j in [('T',0),('F',3)]:
            y=(x[0,:,j:j+3,:2]@old.W/shots).ravel()
            for first,second in CONTRASTS:
                w=plans(probe)
                est,l,u=endpoints(w[first],w[second],y,shots,.05/10)
                rows.append(dict(block=block,probe=probe,positive=first,negative=second,raw_gap=est,low=l,high=u))
                if block=='pooled':print(probe,first,round(est,5),round(l,5),round(u,5))
    with (DEST/'paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
