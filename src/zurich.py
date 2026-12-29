"""Out-of-city test. No scale parameters are estimated on the Zurich pairs."""
import numpy as np, pandas as pd, rasterio, hashlib, urllib.request, csv
from pathlib import Path
from scipy.optimize import nnls
from scipy.stats import spearmanr
from pyproj import Transformer
from routes import S,bound
from maps import field
def acquire():
    for r in csv.DictReader(open('data/swiss.csv')):
        file=Path('data')/r['name']
        if not file.exists():
            tmp=file.with_suffix('.download')
            with urllib.request.urlopen(r['url'],timeout=150) as f:tmp.write_bytes(f.read())
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Changed file '+file.name)
            tmp.replace(file)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==r['sha256']
def raster(kind):
    if kind=='dtm':cols=[2683];prefix='swissalti3d_2020'
    else:cols=[2682,2683,2684];prefix='swisssurface3d-raster_2018'
    rows=[]
    for row in [1249,1248]:
        blocks=[]
        for c in cols:
            with rasterio.open(f'data/{prefix}_{c}-{row}_0.5_2056_5728.tif') as ds:
                assert ds.crs.to_epsg()==2056 and ds.res==(.5,.5) and ds.shape==(2000,2000)
                assert ds.bounds.left==1000*c and ds.bounds.bottom==1000*row
                arr=ds.read(1);assert np.isfinite(arr).all() and arr.min()>200
                blocks.append(arr)
        rows.append(np.hstack(blocks))
    return np.vstack(rows)
def sky(xy,z,n=360):
    # Azimuthal mean of sector maxima. Compare three design heights and a vertical sensitivity.
    surf=raster('dsm');ground=raster('dtm')
    terrain=ground[((1250000-xy[:,1])*2).astype(int),((xy[:,0]-2683000)*2).astype(int)].astype(float)
    heights=np.stack([terrain+5,terrain+10,terrain+15,z])
    r=np.arange(1,401,1.)
    ang=np.arange(n)*2*np.pi/n
    dx=np.cos(ang)[:,None]*r
    dy=np.sin(ang)[:,None]*r
    out=np.zeros((len(heights),len(xy)))
    for i,(x,y) in enumerate(xy):
        j=((x-2682000+dx)*2).astype('i')
        k=((1250000-y-dy)*2).astype('i')
        assert j.min()>=0 and j.max()<surf.shape[1] and k.min()>=0 and k.max()<surf.shape[0]
        v=surf[k,j]
        for j,a in enumerate(heights[:,i]):
            slopes=((v-a)/r).reshape(12,-1).max(axis=1)
            out[j,i]=np.arctan(slopes.clip(min=0)).mean()/(np.pi/2)
    return terrain,out
def gt():
    g=np.loadtxt('data/GroundTruthAGL.csv',delimiter=',',skiprows=1,usecols=range(10))
    f=np.loadtxt('data/OnboardGPS.csv',delimiter=',',skiprows=1,usecols=range(14))
    assert len(g)==2708 and len(f)==81169
    assert (np.diff(g[:,0])==30).all() and np.all(np.diff(f[:,1])==1)
    xy=g[:,1:3];tags=g[:,7:9]
    err=np.linalg.norm(tags-xy,axis=1)
    rmse=np.mean((tags-xy)**2,axis=0)**.5
    np.testing.assert_allclose(rmse,[2.22,3.76],atol=.005)
    p=np.stack(Transformer.from_crs(4326,32632,always_xy=True).transform(f[:,3],f[:,2]),axis=1)
    rows=[]
    def summary(label,dx,diff):
        e=np.linalg.norm(dx,axis=1)
        rows.append(dict(source=label,n=len(e),rmseX=np.sqrt(np.mean(dx[:,0]**2)),rmseY=np.sqrt(np.mean(dx[:,1]**2)),median=np.median(e),p95=np.quantile(e,.95),peak=e.max(),tag_p95=np.quantile(diff,.95),**{'gt'+str(w):sum(e>w) for w in [5,10,15,20,25,35,50]}))
    summary('AGL',tags-xy,[0])
    for lag in [0,-30,30]:
        j=g[:,0].astype(int)+lag-1;ok=(j>=0)&(j<len(f))
        obs=p[j[ok]]
        summary('GPS'+str(lag),obs-xy[ok],np.linalg.norm(obs-tags[ok],axis=1))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv('results/zurich_flight.csv',index=False)
    p=np.stack(Transformer.from_crs(32632,2056,always_xy=True).transform(*xy.T),axis=1)
    return p,g[:,3],err
def model():
    df=pd.read_csv('data/private.csv')
    params={}
    for name in ['GGAA','GGAB']:
        tr=df[(df.ch==name)&df.r.notna()&(df.dist<=10)]
        a,b=nnls(np.stack([np.ones(len(tr)),(tr.B/.4)**3],axis=1),tr.r**2/2)[0]
        params[name]=[(tr.r**2).mean()/2,a,b]
    return params
def run():
    acquire()
    xy,z,e=gt()
    t,B=sky(xy,z)
    print('vertical check',np.quantile(z-t,[0,.5,1]))
    m=model();out=[];wins=[];rows=[]
    n=len(e)//60;ix=np.arange(60*n).reshape(n,60)
    for label,x in zip(['5m','10m','15m','vertical'],B):
        for name in ['A','B','design']:
            param=m['GGA'+name] if name!='design' else [np.nan]*3
            variants=[('design',field(x))] if name=='design' else [('flat',np.full(len(e),np.sqrt(param[0]))),('mask',np.sqrt(np.maximum(.25,param[1]+param[2]*(x/.4)**3)))]
            for kind,s in variants:
                d=dict(height=label,training=name,method=kind)
                a=e**2/(2*s**2)
                out.append(dict(d,n=len(x),constant=param[0],intercept=param[1],slope=param[2],B50=np.median(x),rho=spearmanr(e,x).statistic,medsig=np.median(s),nll=np.mean(np.log(2*np.pi*s**2)+a),coverage=np.mean(a<=-np.log(.05)),gt10=sum(e>10),pred10=S(10/s).sum()))
                for w in (5,10,15,20,25,35,50):
                    hit=e[ix].max(1)>w
                    R=np.array([bound(w/s[j],1.) for j in ix])
                    wins.append(dict(d,W=w,complete=n,hits=hit.sum(),accepted=(R<=.01).sum(),misses=sum((R<=.01)&hit),upper=R.sum()))
        for j,b in enumerate(ix):
            rows.append(dict(height=label,window=j+1,meanB=x[b].mean(),median=np.median(e[b]),max=e[b].max(),over10=sum(e[b]>10),over25=sum(e[b]>25)))
    for name,data in [('zurich_model',out),('zurich_windows',wins),('zurich_blocks',rows)]:pd.DataFrame(data).to_csv('results/'+name+'.csv',index=False)
    print(pd.DataFrame(out)[['height','training','method','rho','medsig','nll','coverage']].round(3).to_string(index=False))
if __name__=='__main__':run()
