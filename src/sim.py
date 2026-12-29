import numpy as np,pandas as pd,ctypes as ct,scipy.signal as sig
from scipy.stats import binom, beta
from routes import Grid,S,samples,a
import planner
from pathlib import Path
def paths():
    for f in sorted(Path('results').glob('routes*.csv')):
        df=pd.read_csv(f)
        city=df.city[0];w=int(df.W[0])
        g=Grid(city,w,full=False)
        p=np.load(str(f).replace('routes','paths').replace('csv','npz'))
        if w==25:
            cs=pd.read_csv("results/census"+city+".csv");cs=cs[(cs.W==25)&cs.entry.notna()]
            p=dict(p)
            for r in cs.itertuples():
                if r.path not in p:p[r.path]=g.solve(r.x,r.y)
            cs["rice"]=np.nan;df=pd.concat([df,cs])
        for r in df.dropna(subset=['path']).drop_duplicates('path').itertuples():
            ix=p[r.path];L=np.linalg.norm(np.diff(g.xy[ix],axis=0),axis=1)
            s=g.s[ix]
            z,rem=samples(L,s,3.)
            b=w/(np.r_[z,s[-1]] if rem else z)
            yield dict(city=city,W=w,path=r.path,R=r.entry,pt=r.point,rice=r.rice),b,L,s
def replay():
    df=pd.read_csv('data/private.csv')
    groups={}
    for ch in ('GGAB','SPPB'):
        ds=[]
        for city,f in df[df.ch==ch].groupby('area'):
            t=f.t.to_numpy()
            good=np.isfinite(f.r)&(f.dist<=10)
            ids=np.flatnonzero((np.diff(t,n=1)==1))
            j=np.flatnonzero((np.convolve(good,np.ones(10),'valid')==10)&(t[9:]-t[:-9]==9))
            ix=j[:,None]+np.arange(10)
            ds.extend(zip(np.median(f.B.to_numpy()[ix],axis=1),f.r.to_numpy()[ix]))
        x,e=zip(*ds);x=np.array(x);e=np.array(e)
        edges=np.quantile(x,[1/3,2/3]);bins=np.digitize(x,edges)
        print(ch,len(x),edges,np.bincount(bins),flush=True)
        for W in (25,35,50):
            h=(np.maximum.accumulate(e,axis=1)>W)
            groups[ch,W]=np.array([h[bins==i].mean(axis=0) for i in range(3)])
    return groups
def replayrisk(d,L,s,groups,cut):
    z,rem=samples(L,s,15.)
    if rem:z=np.r_[z,s[-1]]
    k=(-len(z))%10
    idx=np.digitize(np.nanmedian(np.pad(z,(0,k),constant_values=np.nan).reshape(-1,10),axis=1),cut,right=True)
    col=np.full(len(idx),9);col[-1]-=k
    for ch in ['GGAB','SPPB']:
        d[ch]=1-np.prod(1-groups[ch,d['W']][idx,col])
def gaussian(N,T,rng,tv=3,tp=8,tail=False):
    av,ap=np.exp(-.2/np.array([tv,tp]))
    # AR(2) Y_t=(a+b)Y_{t-1}-abY_{t-2}+innovation. Unit variance from Yule-Walker.
    c=av+ap;p=av*ap;r=c/(1+p);sd=np.sqrt(1-c*r+p*(c*r-p))
    if tail:
        e=sd*rng.standard_t(4,(N,T+800))/np.sqrt(2)
        return sig.lfilter([1],[1,-c,p],e,axis=1)[:,800:]
    z=rng.normal(size=(N,T))
    z[:,1]=r*z[:,0]+np.sqrt(1-r*r)*z[:,1]
    z[:,2:]*=sd
    z[:,1]-=c*z[:,0]
    return sig.lfilter([1],[1,-c,p],z,axis=1)
def direct():
    items=list(paths());T=max(len(b) for _,b,_,_ in items)
    N=20000;rng=np.random.default_rng(4051)
    print('T',T,'paths',len(items),flush=True)
    dat=np.empty((T,N))
    for j in range(0,N,500):
        dat[:,j:j+500]=np.hypot(gaussian(500,T,rng),gaussian(500,T,rng)).T
    lib=ct.CDLL('./mc.so');lib.setup(ct.c_void_p(a(dat)),T,N)
    groups=replay();rows=[]
    for city in ['FT','HK']:
        g=Grid(city,25,full=False)
        cut=np.quantile(g.s[g.usable],[1/3,2/3])
        for d,b,L,s in items:
            if d['city']!=city:continue
            k=lib.count(ct.c_void_p(a(b)),len(b))
            d.update(k=k,n=N,mc=k/N,p=binom.sf(k-1,N,d['R']))
            replayrisk(d,L,s,groups,cut);rows.append(d)
    df=pd.DataFrame(rows).sort_values('p')
    df['holm']=np.minimum(1,np.maximum.accumulate(df.p.to_numpy()*np.arange(len(df),0,-1)))
    df["lo"]=np.where(df.k>0,beta.ppf(.025,df.k.clip(lower=1),N-df.k+1),0)
    df["hi"]=np.where(df.k<N,beta.ppf(.975,df.k+1,(N-df.k).clip(lower=1)),1)
    df.to_csv('results/mc.csv',index=False)
    print(df.iloc[0],flush=True)
if __name__=='__main__':direct()
