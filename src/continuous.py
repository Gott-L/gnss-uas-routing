"""Full-duration contiguous trace transfer and influence diagnostic."""
from report import *
from scipy.ndimage import maximum_filter1d
def study():
    logs=pd.read_csv('data/private.csv')
    chunks={}
    for (site,ch),d in logs.groupby(['area','ch']):
        y=d.set_index('t').r
        chunks[site,ch]=y.reindex(np.arange(y.index[0],y.index[-1]+1))
    from functools import lru_cache
    @lru_cache(None)
    def windows(site,ch,n,w):
        a=chunks[site,ch].rolling(n,min_periods=n).max()
        return np.array([max(0,len(a)-n+1),a.notna().sum(),(a>w).sum()])
    out=[]
    for r in read('all').query('W==25 and eps==.01').dropna(subset=['path']).drop_duplicates(['city','path']).itertuples():
        n=1+int(np.ceil(r.length/15-1e-10))
        for ch in ('GGAA','GGAB','SPPA','SPPB'):
            b=np.array([windows(s,ch,n,25) for s in ['TST','WH','MK']])
            for i,exclude in [(-1,'none'),(0,'TST'),(1,'WH'),(2,'MK')]:
                t,v,h=b[np.arange(3)!=i].sum(axis=0)
                out.append(dict(city=r.city,path=r.path,seconds=n-1,ch=ch,excluded=exclude,possible=t,complete=v,hits=h,rate=h/v if v else np.nan))
    f=pd.DataFrame(out);save('continuous',f)
    d=read('all').query('W==25 and eps==.01').merge(f,on=['city','path'])
    s=d.groupby(['city','method','ch','excluded']).agg(paths=('rate','count'),av=('rate','mean'),above=('rate',lambda x:sum(x>.01)),duration=('seconds','mean')).reset_index()
    save('transfer',s);print(s.query("method=='entry' and ch=='GGAB'"))
    g=logs.query("area=='MK' and ch=='SPPB'").dropna()
    print('MK-SPPB above 100',len(g[g.r>100]),'p95 below 100',g.r[g.r<=100].quantile(.95))
    a=read('fit').query("site=='MK' and ch=='SPPB' and kind=='fitted'").iloc[0]
    r=g.query('r<=100 and dist<=10');v=np.maximum(.25,a.a+a.b*(r.B/.4)**3)
    print('NLL, subset',np.mean(np.log(2*np.pi*v)+r.r**2/(2*v)))
if __name__=='__main__':study()
