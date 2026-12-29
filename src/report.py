from sim import *
def read(k):return pd.read_csv('results/'+k+'.csv',float_precision='round_trip')
def save(n,df):df.to_csv('results/'+n+'.csv',index=False)
def report():
    mc=read('mc');k=['city','W','path']
    assert not mc.duplicated(k).any()
    df=pd.concat([pd.read_csv(f) for f in sorted(Path('results').glob('routes*.csv'))])
    df=df.merge(mc[k+['mc','lo','hi','GGAB','SPPB']],on=k,how='left',validate='m:1')
    assert df.mc.notna().equals(df.path.notna())
    df['method']=df.method.replace({'uniform':'constant_cost'})
    for y in ['entry','mc','lo','hi','GGAB','SPPB']:df[y+'miss']=(df[y]>df.eps)
    save('all',df)
    for split in [[],['stratum']]:
        keys=['city','W','eps','method']+split
        s=df.groupby(keys).agg(n=('od','size'),returned=('path','count'),geom=('status',lambda x:sum(x=='geometry')),unresolved=('status',lambda x:sum(x=='not_found')),q1=('detour',lambda x:x.quantile(.25)),median=('detour','median'),q3=('detour',lambda x:x.quantile(.75)),mean=('detour','mean'),above=('entrymiss','sum'),mcmiss=('mcmiss','sum'),certain=('lomiss','sum'),possible=('himiss','sum'),avMC=('mc','mean'),gga=('GGABmiss','sum'),spp=('SPPBmiss','sum'),avG=('GGAB','mean'),avS=('SPPB','mean'),calls=('calls','mean'),rejs=('rejected','sum')).reset_index()
        save('strata' if split else 'summary',s)
    c=pd.concat([read('census'+x) for x in ['FT','HK']]);c=c[c.W==25].merge(mc[k+['mc','lo','hi']],on=k,how='left')
    for y in ['entry','mc','lo','hi']:c[y+'miss']=c[y]>.01
    save('prevalence',c)
    print(c.groupby('city').agg(n=('mc','count'),R=('entrymiss','sum'),MC=('mcmiss','sum'),lo=('lomiss','sum'),hi=('himiss','sum')))
    f=df[(df.eps==.01)&(df.W==25)];rng=np.random.default_rng(2212);rows=[]
    for (city,st),h in f.groupby(['city','stratum']):
        for meth in ['adapt','pen.2','rice','point','short']:
            g=h[h.method=='entry'].merge(h[h.method==meth],on='od',suffixes=('','B')).dropna(subset=['path','pathB'])
            if len(g)==0:continue
            x=(g.detour-g.detourB).to_numpy();q=np.quantile(rng.choice(x,(10000,len(g)),replace=True).mean(axis=1),[.025,.975])
            rows.append(dict(city=city,st=st,method=meth,n=len(x),match=sum(g.path==g.pathB),mean=x.mean(),lo=q[0],hi=q[1]))
    save('paired',pd.DataFrame(rows))
    f=read('sweep')
    s=f.groupby(['case','method']).agg(n=('entry','count'),med=('detour','median'),mean=('detour','mean'),above=('entry',lambda x:sum(x>.01)),p95=('p95sigma','first')).reset_index()
    save('sensitivity',s)
    print(read('summary').query('W==25 and eps==.01')[['city','method','returned','median','mean','above','mcmiss','avMC','gga','spp','avG','avS']].round(4).to_string(index=False))
    print(read('fit').groupby(['ch','kind'])[['nll','cov95']].mean().round(3))
    print(read('windows').query("T==60 and W==25 and kind=='fitted'")[['site','ch','attempts','complete','events','accepted','misses']].to_string(index=False))
if __name__=='__main__':report()
