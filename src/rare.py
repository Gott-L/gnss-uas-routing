"""Union importance sampling by conditional Gaussian replacement, with independent seeds by path."""
from sim import *
from multiprocessing import Pool
def aloe(item):
    j,b=item;T=len(b);R=np.random.default_rng(30266+j)
    a,c=np.exp(-.2/np.array([3,8]))
    r=(a+c)/(1+a*c);v=(r-c)/(a-c)
    corr=v*a**np.arange(T)+(1-v)*c**np.arange(T)
    w=S(b);h=w.sum();out=[]
    for _ in range(16):
        N=128
        k=R.choice(T,N,p=w/h)
        phase=R.uniform(0,2*np.pi,N)
        radius=np.sqrt(b[k]**2+2*R.exponential(size=N))
        coef=corr[abs(np.arange(T)-k[:,None])]
        def conditional(y):
            x=gaussian(N,T,R)
            return x+coef*(y-x[np.arange(N),k])[:,None]
        n=((conditional(radius*np.sin(phase))**2+conditional(radius*np.cos(phase))**2)>b**2).sum(axis=1)
        assert n.min()>0
        out.extend(h/n)
    return np.mean(out),np.std(out,ddof=1)/np.sqrt(len(out)),len(out)
if __name__=='__main__':
    df=pd.read_csv('results/mc.csv',float_precision='round_trip')
    df['band']=np.floor(np.log10(df.R)).astype(int)
    x=df.sort_values('path').groupby('band').sample(n=1,random_state=302)
    f=pd.concat([g.sample(min(10,len(g)),random_state=302) for _,g in df.sort_values('path').groupby('band')])
    keys=list(zip(f.city,f.W,f.path))
    need=set(keys)
    def key(d):return (d["city"],d["W"],d["path"])
    m={key(d):b for d,b,_,_ in paths() if key(d) in need}
    assert len(need)==len(keys)==len(m)
    for k,pt in zip(keys,f.pt):np.testing.assert_allclose(min(1.,S(m[k]).sum()),pt,rtol=1e-10)
    with Pool(5) as pool:
        f[["estimate","se","draws"]]=pool.map(aloe,enumerate([m[k] for k in keys]))
    f["ratio"]=f.estimate/f.R
    f.to_csv('results/rare.csv',index=False)
    print(f.groupby('band').ratio.agg(['size','median','max']))
