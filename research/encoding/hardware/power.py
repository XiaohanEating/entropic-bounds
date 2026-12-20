"""Independent T, F and Bell probes at fixed sample sizes, with simultaneous raw-count intervals."""
from probes import *
from scipy.stats import beta
def bell_radius(x,n,interval=binomial):
    v=x[:,:,6:,:]
    k=np.stack([v[:,:,:,0]+v[:,:,:,1],v[:,:,:,0]+v[:,:,:,2],v[:,:,:,0]+v[:,:,:,3]],axis=-1)
    bl,bh=interval(k,n,.05/264)
    def pack(x):
        a=x.reshape(-1,4,3,3,3)
        return np.concatenate([a[:,:,:,:,0].mean(3),a[:,:,:,:,1].mean(2),a[:,:,:,:,2].reshape(-1,4,9)],axis=2)
    z=pack(k*2/n-1)
    return np.linalg.norm(np.maximum(abs(pack(bh)-z),abs(pack(bl)-z)),axis=2)
def run():
    rng=np.random.default_rng(20261239)
    npairs=256
    out={}
    for mode in ['ideal','readout','rotation','relaxation']:
        out[mode]={}
        for n in [2048,3072,8192,16384,32768]:
            x=samples(mode,n,npairs,rng)
            a=analysis(x,n,'T',False);f=analysis(x,n,'F',False)
            # 132 means cover T and F with the same Bell sample.
            mats=bell_stats(x,n)[0]
            radius=bell_radius(x,n)
            def B(name,sign):
                m=plans('T')[name]
                return 2**bell_en(m,mats)+sign*(radius@m.sum(0))
            bell=B('conflict_X',-1)>B('conflict_Z',1)
            gap=lambda v,k,l:v[k]['Rlo']>v[l]['Rhi']+1e-12
            c=a['entropy']
            flags=dict(A=gap(a,'spectrum_Z','spectrum_X'),B=gap(a,'conflict_Z','conflict_X')&bell,
                       C_Bell=c['cert'],C=c['cert']&(c['Rlo']>1+1e-12),
                       C_separation=gap(a,'entropy','sameB'),F_tighter=f['entropy']['pred_lo']>f['entropy']['B_only_hi'],
                       D=gap(a,'D1','D0'),D_F=gap(f,'D1','D0'),
                       E=gap(a,'E_I','E_parity'),
                       F_positive=gap(f,'spectrum_Z','spectrum_X')|gap(f,'spectrum_X','spectrum_Z'))
            flags['ACD']=flags['A']&flags['C']&flags['D']
            flags['ABCD']=flags['ACD']&flags['B']
            def stat(z):
                k=int(z.sum());N=len(z)
                return [k,k/N,0 if not k else beta.ppf(.025,k,N-k+1),1 if k==N else beta.isf(.025,k+1,N-k)]
            out[mode][n]={key:stat(val) for key,val in flags.items()}
            np.savez_compressed(OUT/f'blocks_{mode}_{n}.npz',**flags,lower=c['pred_lo'],direct=c['Rlo'])
            print(mode,n,[v[0] for v in out[mode][n].values()],flush=True)
    (OUT/'power.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
