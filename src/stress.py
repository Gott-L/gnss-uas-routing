from sim import *
from routes import selected
from scipy.spatial.distance import cdist
from multiprocessing import Pool
def case(j):
    rng=np.random.default_rng(90201+j)
    f=pd.read_csv('results/sweep.csv')
    f=f[f.case.isin(['default','inflate'])&(f.method=='entry')&f.path.notna()]
    z={k:dict(np.load(p)) for k,p in [('default','results/pathsFT25.npz'),('inflate','results/inflate.npz')]}
    g=Grid('FT',25,full=False)
    xy=g.xy;out=[];N=2048
    for i,_,_,st in selected('FT')[j::6]:
        sub=f[f.od==i]
        if sub.empty:continue
        jobs=[]
        for r in sub.itertuples():
            p=z[r.case][r.path]
            L=np.linalg.norm(np.diff(xy[p],axis=0),axis=1)
            s,extra=samples(L,g.s[p],3)
            if extra:s=np.r_[s,g.s[p[-1]]]
            jobs.append((r,p,L,s))
        T=max(len(s) for _,_,_,s in jobs)
        x,y=[gaussian(N,T,rng) for _ in range(2)]
        rad=np.hypot(x,y)
        fast=np.hypot(*[gaussian(N,T,rng,1.,3.) for _ in range(2)])
        slow=np.hypot(*[gaussian(N,T,rng,12.,32.) for _ in range(2)])
        t4=np.hypot(*[gaussian(N,T,rng,tail=True) for _ in range(2)])
        mix=(np.where(rng.random((N,(T+49)//50))<.03,3.,1.)/np.sqrt(1.24)).repeat(50,axis=1)[:,:T]*rad
        an=np.hypot(x*np.sqrt(1.6),y*np.sqrt(.4))
        fte=gaussian(N,T,rng,1.,2.);ftn=gaussian(N,T,rng,1.,2.)
        for r,p,L,s in jobs:
            m=len(s);u=x[:,:m]*s;v=y[:,:m]*s
            def emit(name,y,w=25):
                h=(y>w).any(axis=1)
                out.append(dict(od=i,stratum=st,policy=r.case,path=r.path,scenario=name,k=h.sum(),n=N,rate=h.mean(),W=w,detour=r.detour))
            for name,a in zip(['nominal','plus15','plus30','fast','slow','t4','mixture','axes'],[rad,1.15*rad,1.3*rad,fast,slow,t4,mix,an]):emit(name,a[:,:m]*s)
            emit('bias',np.hypot(u+6,v))
            emit('total',np.hypot(u+1.5*fte[:,:m]+1,v+1.5*ftn[:,:m]),30)
            z0=np.linalg.cholesky(np.exp(-cdist(xy[p],xy[p])/300)+np.eye(len(p))*1e-12)
            nodes=rng.normal(size=(N,len(p)))@z0.T
            t=np.r_[0,np.cumsum(L)]
            j1=np.searchsorted(t,np.minimum(3*np.arange(m),t[-1])).clip(1,len(t)-1)
            c=np.minimum(1.,(3*np.arange(m)-t[j1-1])/L[j1-1])
            err=nodes[:,j1-1]*(1-c)+nodes[:,j1]*c
            emit('spatial',rad[:,:m]*s*np.exp(.25*err-.25**2/2))
    return out
if __name__=='__main__':
    with Pool(6) as pool:
        df=pd.DataFrame(sum(pool.map(case,range(6)),[]));df.to_csv('results/stress.csv',index=False)
