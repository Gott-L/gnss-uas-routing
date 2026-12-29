"""Closed OSM way experiment. Metres in UTM 50N. No terrain or relation reconstruction."""
import numpy as np, shapely as sh, json,gzip,re
from pathlib import Path
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from functools import lru_cache
t=Transformer.from_crs(4326,32650,always_xy=True)
bounds={'FT':(191300,2500200,92,126),'HK':(206500,2473200,52,60)}
@lru_cache(None)
def load():
    with gzip.open('data/buildings.json.gz') as f: data=json.load(f)
    def num(v):
        try: return float(str(v).replace('m','').strip())
        except ValueError:return np.nan
    n=np.array([len(x[-1]) for x in data])
    xy=np.concatenate([x[-1] for x in data])
    p=sh.polygons(sh.linearrings(np.column_stack(t.transform(*xy.T)),indices=np.repeat(np.arange(len(n)),n)))
    s=sh.get_coordinates(sh.centroid(p))
    h=np.array([num(x[1]) for x in data]);floors=np.array([num(x[2]) for x in data])
    h=np.where((h>0)&(h<900),h,np.where((floors>0)&(floors<250),floors*3,np.nan))
    return p,s,h
def buildings(city,imp=50):
    x,y,r,c=bounds[city]
    p,s,h=load()
    take=(s[:,0]>x-550)&(s[:,0]<x+100*c+550)&(s[:,1]<y+550)&(s[:,1]>y-100*r-550)&sh.is_valid(p)&(sh.area(p)>0)
    h=h[take];rep=np.nanpercentile(h,imp)
    return p[take],s[take],np.where(np.isnan(h),rep,h),[len(h),np.isfinite(h).sum(),rep]
def sky(xy,p,s,h,alt,sectors=12,centres=False,full=False):
    active=h>alt
    if centres:a=s[active];hh=h[active]-alt
    else:
        a,ix=sh.get_coordinates(sh.segmentize(sh.boundary(p[active]),20),return_index=True)
        hh=h[active][ix]-alt
    tree=cKDTree(a);out=[]
    for start in range(0,len(xy),400):
        q=xy[start:start+400]
        hit=tree.query_ball_point(q,400)
        i=np.repeat(np.arange(len(q)),[len(x) for x in hit])
        j=np.concatenate(hit).astype(int)
        d=a[j]-q[i];rad=np.hypot(*d.T)
        az=np.floor((np.arctan2(d[:,1],d[:,0])%(2*np.pi))*sectors/(2*np.pi)).astype(int)%sectors
        u=np.zeros((len(q),sectors));np.maximum.at(u,(i,az),np.arctan2(hh[j],rad)/(np.pi/2))
        out.append(u if full else u.mean(axis=1))
    return np.concatenate(out)
def make(city,alt=40,imp=50,res=100):
    p,s,h,info=buildings(city,imp)
    x,y,r,c=bounds[city];r=int(r*100/res);c=int(c*100/res)
    ix=np.arange(r*c).reshape(r,c)
    xy=np.stack([x+(ix.ravel()%c+.5)*res,y-(ix.ravel()//c+.5)*res],1)
    u=[];v=[];a=[];b=[]
    for dr,dc in [(0,1),(1,0),(1,1),(1,-1)]:
        ii=ix[:r-dr,max(0,-dc):c-max(0,dc)].ravel()
        u.extend(ii);v.extend(ii+dr*c+dc);a.extend(ii+dr*c);b.extend(ii+dc)
    u,v,a,b=[np.array(z) for z in (u,v,a,b)]
    L=np.linalg.norm(xy[u]-xy[v],axis=1)
    tree=sh.STRtree(p[h>=alt])
    def dist(g):
        idx,z=tree.query_nearest(g,max_distance=85,return_distance=True,all_matches=False)
        out=np.full(len(g),1000.);out[idx[0]]=z
        return out
    D=dist(sh.points(xy)); E=dist(sh.linestrings(np.stack([xy[u],xy[v]],1)))
    B=sky(xy,p,s,h,alt)
    spec={}
    if alt==40 and imp==50 and res==100:
        for sec in (6,24):spec['b'+str(sec)]=sky(xy,p,s,h,alt,sec)
        spec['centres']=sky(xy,p,s,h,alt,centres=True)
    np.savez_compressed(f'data/{city}-{alt}-{imp}-{res}.npz',xy=xy,info=info,shape=(r,c),u=u,v=v,L=L,D=D,E=E,a=a,b=b,B=B,**spec)
    print(city,alt,imp,res,info,'B',B.max(),flush=True)
def graph(z,margin):
    u,v,a,b,D,E=[z[k] for k in ('u','v','a','b','D','E')]
    ok=D>margin
    keep=ok[u]&ok[v]&ok[a]&ok[b]&(E>margin)
    ij=np.stack([u[keep],v[keep]],0)
    g=csr_matrix((z['L'][keep],ij),shape=(len(D),len(D)))
    _,lab=connected_components(g,directed=False)
    return keep,lab
def field(B,base=3,scale=12,ref=.4,power=1.5,cap=1000):
    return np.minimum(cap,base+scale*(B/ref)**power)
if __name__=='__main__':
    for k in ('FT','HK'):
        make(k)
        z=dict(np.load(f'data/{k}-40-50-100.npz'));S=field(z['B'])
        for m in (0,25,30,40,55):
            keep,lab=graph(z,m);print(k,m,sum(keep),max(np.bincount(lab)),np.quantile(S[z['D']>m],[.5,.95,.99,1]),flush=True)
    for k in ('FT','HK'):
        for alt in (20,60):make(k,alt)
        for imp in (25,75):make(k,40,imp)

