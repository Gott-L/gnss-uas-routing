"""Additional checks and uncertainty summaries. Run after report and zurich."""
from report import *
from scipy.stats import beta
def stress_counts():
    out=[]
    for (pol,s),f in read('stress').groupby(['policy','scenario']):
        lo=np.where(f.k>0,beta.ppf(.025,f.k.clip(lower=1),f.n-f.k+1),0)
        hi=np.where(f.k<f.n,beta.ppf(.975,f.k+1,(f.n-f.k).clip(lower=1)),1)
        out.append(dict(policy=pol,scenario=s,n=len(f),lower_above=sum(lo>.01),point_above=sum(f.rate>.01),upper_above=sum(hi>.01)))
    save('stress_counts',pd.DataFrame(out))
def blocks():
    g=np.loadtxt('data/GroundTruthAGL.csv',delimiter=',',skiprows=1,usecols=range(10))
    e=np.linalg.norm(g[:,1:3]-g[:,7:9],axis=1)
    out=[]
    for off in range(60):
        v=e[off:][:((len(e)-off)//60)*60].reshape(-1,60)
        for w in [5,10,15,20,25]:
            out.append(dict(offset=off,W=w,n=len(v),hits=(v.max(axis=1)>w).sum()))
    save('zurich_origin',pd.DataFrame(out))
    print(read('zurich_origin').groupby('W').hits.agg(['min','max']))
def check_aloe():
    r=read('rare');m=read('mc')
    assert (m.R>m.pt).sum()==393 and m.R[m.R>m.pt].max()<1.253e-12
    # Resolve the actual path independently from the composite key. Use the saved
    # path AND the end points for census cases without a path file.
    keys=['city','W','path']
    assert not r.duplicated(keys).any()
    assert len(r.merge(m,on=keys,validate='1:1'))==len(r)
    ok=abs(r.estimate-r.mc)<=1.96*np.sqrt(r.se**2+r.estimate*(1-r.estimate)/r.n)
    assert sum(ok&(r.estimate>.001))==37 and (r.estimate>.001).sum()==39
    for (city,w),v in r.groupby(['city','W']):
        g=Grid(city,w);p=np.load(f'results/paths{city}{w}.npz')
        census=read('census'+city).query('W==@w').set_index('path')
        for a in v.itertuples():
            if a.path in p.files:ii=p[a.path]
            else:
                q=census.loc[a.path];ii=g.solve(int(q.x),int(q.y))
            d=g.eval(ii)
            assert a.path==d['path']
            np.testing.assert_allclose([d['entry'],d['point']],[a.R,a.pt],rtol=2e-11)
if __name__=='__main__':stress_counts();blocks();check_aloe()
