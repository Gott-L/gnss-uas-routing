import numpy as np,pandas as pd,ctypes as ct,time,hashlib,sys,os
from scipy.special import ndtr
from maps import graph,field
from pathlib import Path
from functools import lru_cache
from multiprocessing import Pool
C=ct.CDLL('./search.so')
ptr=ct.c_void_p;I=ct.c_int;D=ct.c_double
C.shortest.argtypes=[I,I,D,ptr,ptr,ptr,ptr,I,I,D,ptr]
def a(x):return x.ctypes.data
def digest(p):return hashlib.sha256(p.astype('<i4').tobytes()).hexdigest()[:20]
@lru_cache(None)
def table(dt):return np.load(f'data/T{dt}.npy')
def q(b,c,dt=.2):
    T=table(dt)
    def f(x,y):
        i=np.clip(np.ceil((x-.3)/.02).astype(int),0,410)
        j=np.clip(np.floor((y-.3)/.02).astype(int),0,410)
        return T[i,j]+(x>8.5)*np.exp(-8.5**2/2)
    return np.where(np.minimum(b,c)<.3,1.,.5*(f(b,c)+f(c,b)))
def S(b):return np.exp(-.5*b*b)
def bound(b,dt=.2,tail=0):
    return min(1.,float(.5*(S(b[0])+S(b[-1]))+q(b[:-1],b[1:],dt).sum()+tail))
def samples(L,sig,h):
    x=np.r_[0,np.cumsum(L)]
    pos=np.arange(0,x[-1]+1.e-8,h)
    return np.interp(pos,x,sig),x[-1]-pos[-1]>1.e-8
def rice(u,v,L,W,speed):
    # continuous surrogate with a differentiable unit-variance cascade.
    # symmetrized flux + endpoint potentials. Composite Gaussian quadrature.
    k=1/np.sqrt(24);out=np.zeros_like(L,dtype=float)
    nodes,weights=gauss()
    for x,w in zip(nodes,weights):
        s=u+(v-u)*x;b=W/s;d=-W*(v-u)/s**2*speed/L
        out+=w*b*S(b)*(k/np.sqrt(2*np.pi)*np.exp(-.5*(d/k)**2)+d*(ndtr(d/k)-.5))
    return out*L/speed
@lru_cache(None)
def gauss():
    x,w=np.polynomial.legendre.leggauss(24)
    return (x+1)*.5,w*.5
class Grid:
    def __init__(self,city,W,alt=40,V=15,dt=.2,buffer=5,imp=50,model='B',change=None,res=100,full=True):
        self.city=city;self.W=W;self.V=V;self.dt=dt;self.pitch=res;self.h=V*dt
        z=dict(np.load(f'data/{city}-{alt}-{imp}-{res}.npz'));self.z=z
        self.s=field(z[model],**(change or {}))
        self.xy=z['xy'];self.n=len(self.s);self.c=int(z['shape'][1])
        self.m=W+buffer;ok,self.lab=graph(z,self.m)
        self.usable=z['D']>self.m
        u,v,L=[z[k][ok] for k in ('u','v','L')]
        src=np.r_[u,v];ii=np.argsort(src,kind='stable')
        self.row=np.r_[0,np.bincount(src,minlength=self.n).cumsum()].astype('i')
        self.col=np.r_[v,u][ii].astype('i')
        self.cost=np.r_[L,L][ii]
        self.weights={'pen':np.r_[L,L][ii]*(self.s[src[ii]]+self.s[self.col])*.5}
        self.zero=np.zeros_like(self.cost)
        self.tmp=np.empty(self.n,'i')
        if not full:return
        lo=self.s[u];hi=self.s[v]
        ri=rice(lo,hi,L,W,V)
        re=np.empty_like(L);pt=np.empty_like(L)
        for l in np.unique(L):
            g=np.where(L==l)[0];x=np.linspace(0,1,int(np.ceil(l/self.h))+1)
            b=W/(lo[g,None]+(hi-lo)[g,None]*x)
            re[g]=q(b[:,:-1],b[:,1:],dt).sum(axis=1)
            pt[g]=.5*(S(b[:,:-1])+S(b[:,1:])).sum(axis=1)
        for name,cost in [('entry',re),('point',pt),('rice',ri)]:self.weights[name]=np.r_[cost,cost][ii]
        self.rlookup={(int(x),int(y)):r for x,y,r in zip(u,v,ri)}
    def valid(self,x,y):return self.usable[x] and self.usable[y] and self.lab[x]==self.lab[y]
    def solve(self,x,y,kind='pen',price=0.):
        assert self.valid(x,y)
        m=C.shortest(self.n,self.c,self.pitch,a(self.row),a(self.col),a(self.cost),a(self.weights[kind]),int(x),int(y),price,a(self.tmp))
        assert m>0
        return self.tmp[:m].copy()
    def eval(self,p):
        u,v=p[:-1],p[1:];L=np.linalg.norm(self.xy[u]-self.xy[v],axis=1)
        s,extra=samples(L,self.s[p],self.h)
        b=self.W/s;tail=S(self.W/self.s[p[-1]]) if extra else 0.
        R=bound(b,self.dt,tail)
        pt=min(1.,S(b).sum()+tail)
        ri=min(1.,sum(self.rlookup[min(i,j),max(i,j)] for i,j in zip(u.tolist(),v.tolist()))+.5*S(self.W/self.s[p[[0,-1]]]).sum()) if hasattr(self,'rlookup') else np.nan
        return dict(path=digest(p),length=L.sum(),entry=R,point=pt,rice=ri)
def poolods(G,N=2000):
    cand=np.where(G.usable&(G.s<6))[0]
    rng=np.random.default_rng(2061428);seen=set();items=[]
    for i in range(500000):
        x,y=rng.choice(cand,2)
        if (x,y) in seen or np.linalg.norm(G.xy[x]-G.xy[y])<3500:continue
        seen.add((x,y));items.append((x,y))
        if len(items)==N:break
    if len(items)<N:raise ValueError('pool')
    return items
def census(city):
    rows=[];ods=None
    for W in [25,35,50]:
        G=Grid(city,W,full=False)
        if ods is None:ods=poolods(G)
        for i,(x,y) in enumerate(ods):
            r=dict(od=i,x=x,y=y,W=W,city=city)
            if G.valid(x,y):r.update(G.eval(G.solve(x,y)))
            rows.append(r)
    f=pd.DataFrame(rows);f.to_csv('results/census'+city+'.csv',index=False)
    print(city,f.groupby('W').entry.agg(['count','mean','max']),flush=True)
def selected(city):
    df=pd.read_csv('results/census'+city+'.csv');d=df[(df.W==25)&df.entry.notna()]
    hot=d.nlargest(100,'entry');bg=d.drop(hot.index).sample(n=100,random_state=730)
    return [(int(r.od),int(r.x),int(r.y),st) for st,g in [('upper',hot),('random',bg)] for r in g.itertuples()]
EPS=(.05,.02,.01,.005)
def run(G,jobs,short=False):
    rows=[];paths={}
    for idx,x,y,st in jobs:
        cache={};solutions={}
        def probe(method,beta):
            key=(method,beta) if beta else ('short',0)
            if key not in solutions:
                p=G.solve(x,y,method,beta)
                pid=digest(p)
                if pid not in cache:cache[pid]=G.eval(p);paths[pid]=p
                solutions[key]=cache[pid]
            return solutions[key]
        ok=G.valid(x,y)
        if ok:sh=probe('pen',0)
        for eps in EPS if not short else [.01]:
            for m in (['short','entry','pen.2'] if short else ['short','uniform','pen.05','pen.1','pen.2','adapt','point','rice','entry']):
                d=dict(city=G.city,od=idx,x=x,y=y,stratum=st,W=G.W,eps=eps,method=m)
                if not ok:rows.append(dict(d,status='geometry'));continue
                begin=time.perf_counter();r=sh;calls=1;bad=0;checked=set()
                if m.startswith('pen'):r=probe('pen',float(m[3:]))
                elif m in ('adapt','entry','point','rice'):
                    def passes(z):
                        key='entry' if m=='adapt' else m
                        return z[key]<=eps and z['entry']<=eps
                    if not passes(sh):
                        r=None;bad=1;lo=0.;hi=1e11
                        for k in range(24):
                            if m=='adapt':
                                price=10**(-3+5*k/23)
                                c=probe('pen',price)
                            else:
                                price=hi if k==0 else (np.sqrt(hi*lo) if lo>0 else hi*.5)
                                c=probe(m,price)
                            calls+=1
                            if passes(c):
                                if r is None or c['length']<r['length']:r=c
                                hi=price
                            else:lo=price;bad+=1
                            if m!='adapt' and k>0 and lo>0 and hi/lo<1.05 and r is not None:break
                            if m!='adapt' and k==0 and r is None:break
                d.update(calls=calls,rejected=bad)
                if r is not None:
                    d.update(r,status='returned',detour=100*(r['length']/sh['length']-1))
                    if m in ['adapt','point','rice','entry']:assert r['entry']<=eps
                else:d['status']='not_found'
                rows.append(d)
    return pd.DataFrame(rows),paths
def main(k):
    city,W=k;tic=time.perf_counter();G=Grid(city,W);prep=time.perf_counter()-tic
    f,paths=run(G,selected(city))
    key=city+str(W);f.to_csv('results/routes'+key+'.csv',index=False);np.savez_compressed('results/paths'+key+'.npz',**paths)
    print(key,round(prep,2),round(time.perf_counter()-tic,2),len(paths),f.groupby('method').path.count().to_dict(),flush=True)
if __name__=='__main__':
    with Pool(6) as pool:
        pool.map(census,['FT','HK'])
        pool.map(main,[(city,w) for city in ['FT','HK'] for w in [25,35,50]])

