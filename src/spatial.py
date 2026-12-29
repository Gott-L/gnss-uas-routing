from report import *
from scipy.spatial import cKDTree
from scipy.optimize import nnls
def fit():
    f=pd.read_csv('data/private.csv').dropna();rows=[]
    for (key,ch),g in f.groupby(['area','ch']):
        xy=g[['x','y']].values;en=g[['E','N']].values
        a,b=cKDTree(xy).query_pairs(600,output_type='ndarray').T
        dt=g.t.values[b]-g.t.values[a]
        d=np.linalg.norm(xy[b]-xy[a],axis=1);u=((en[b]-en[a])**2).sum(axis=1)/4
        for lag in [60,180]:
            v=[]
            for lo,hi in zip([0,10,30,60,100,200,400],[10,30,60,100,200,400,600]):
                sel=(dt>=lag)&(d>=lo)&(d<hi)
                if sel.sum()>=50:v.append([np.mean(d[sel]),np.mean(u[sel])])
            if len(v)<4:continue
            x,y=np.array(v).T
            grid=np.geomspace(10,2000,401);candidates=[]
            for h in grid:
                (z,s),err=nnls(np.stack([np.ones(len(x)),1-np.exp(-x/h)],1),y)
                candidates.append((err,h,z,s))
            err,h,z,s=min(candidates)
            rows.append(dict(area=key,ch=ch,lag=lag,bins=len(v),nugget=z,sill=s,scale=(h if s>1e-6 else np.nan),edge=h in [10.,2000.],resid=err))
    save('spatial',pd.DataFrame(rows))
if __name__=='__main__':fit()
