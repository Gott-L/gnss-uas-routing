from routes import *
import maps,shapely as sh
def cases():
    yield 'default',{}
    for key,vs in dict(alt=[20,60],V=[8,22],dt=[1.],buffer=[0,2,10],imp=[25,75],model=['b6','b24','centres']).items():
        for v in vs:yield key+str(v),{key:v}
    for key,vs in dict(base=[2,4],scale=[8,16],ref=[.3,.5],power=[1.,2.],cap=[10,15],).items():
        for v in vs:yield key+str(v),{'change':{key:v}}
    yield 'inflate',dict(change={'base':3.45,'scale':13.8})
def sensitivity(case):
    k,kw=case
    G=Grid('FT',25,**kw);jobs=selected('FT');f,p=run(G,jobs,short=True)
    f['case']=k;f['p95sigma']=np.quantile(G.s[G.usable],.95)
    if k=='inflate':np.savez_compressed('results/inflate.npz',**p)
    return f
def geometry():
    out=[]
    for city in ('FT','HK'):
        p,s,h,_=maps.buildings(city)
        idx=sh.STRtree(p[h>=40])
        for w in [25,35,50]:
            g=Grid(city,w,full=False);paths=np.load('results/paths'+city+str(w)+'.npz')
            edges=set()
            for k,route in paths.items():
                assert k==digest(route)
                edges.update((min(a,b),max(a,b)) for a,b in zip(route,route[1:]))
            ij=np.array(sorted(edges));xy=g.xy[ij]
            bad=idx.query(sh.linestrings(xy),predicate='dwithin',distance=w+5)
            assert bad.size==0
            assert np.max(abs(xy[:,0]-xy[:,1]))==100
            for j in (0,1):
                corner=sh.points(np.stack([xy[:,j,0],xy[:,1-j,1]],1))
                assert idx.query(corner,predicate='dwithin',distance=w+5).size==0
            out.append(dict(city=city,W=w,n=len(paths.files),edges=len(edges),fail=bad.shape[1]))
    pd.DataFrame(out).to_csv('results/geometry.csv',index=False)
if __name__=='__main__':
    with Pool(7) as pool:df=pd.concat(pool.map(sensitivity,list(cases())))
    df.to_csv('results/sweep.csv',index=False)
    geometry()
