"""Reference discrepancies and blocked cross-district prediction. Run from archive root."""
import numpy as np,pandas as pd,zipfile,sys
from scipy.stats import spearmanr
from scipy.optimize import nnls,least_squares
from scipy.spatial import cKDTree
from pyproj import Transformer
import maps
from routes import bound
sys.path.insert(0,'data')
from urban_pilot import fixes,scales,read_mask
norm=lambda x:np.linalg.norm(x,axis=-1)
tr=Transformer.from_crs(4979,4978,always_xy=True)
def en(ll,obs):
    def xyz(a):return np.array(tr.transform(a[:,1],a[:,0],np.zeros(len(a))))
    x,y,z=xyz(obs)-xyz(ll)
    a,b=np.deg2rad(ll.T)
    return np.stack([-np.sin(b)*x+np.cos(b)*y,np.cos(a)*z-np.sin(a)*(x*np.cos(b)+y*np.sin(b))],1)
def csv(n,x):
    f=pd.DataFrame(x);f.to_csv('results/'+n+'.csv',index=False);return f
def drone():
    z=zipfile.ZipFile('data/outdoor_1_sensors.zip')
    def a(f,k=0):
        g=np.loadtxt(z.open('outdoor_1_sensors/'+f+'.csv'),delimiter=',',skiprows=k,usecols=(0,1,2,3))
        assert np.all(np.diff(g[:,0])>0)
        return g
    u=a('px4_gps',1);rs=[a('ground_truth/rtk_gps%d_data_revised'%i) for i in [1,2]]
    rows=[]
    for dt in [0.,-.2,.2]:
        t=u[:,0]+dt;ok=np.ones(len(t),bool);ys=[]
        for r in rs:
            j=np.clip(np.searchsorted(r[:,0],t),1,len(r)-1)
            ok&=(r[j,0]-r[j-1,0]<=.51)&(t>=r[0,0])&(t<=r[-1,0])
            ys.append(np.array([np.interp(t,r[:,0],x) for x in r[:,1:].T]).T)
        mid=np.mean(ys,axis=0);alt=mid[:,2]-np.median(mid[ok,2][:25])
        for flag,ix in [('all',ok),('over3m',ok&(alt>3))]:
            for ch,r in zip(['mid','L','R'],[mid,*ys]):
                e=norm(en(r[ix,:2],u[ix,1:3]))
                rows.append(dict(n_total=len(t),period=np.median(np.diff(t)),n=len(e),segment=flag,ref=ch,lag=dt,altmax=alt[ok].max(),median=np.median(e),p95=np.quantile(e,.95),max=e.max(),over5=sum(e>5),over10=sum(e>10),over25=sum(e>25),separation=np.median(norm(en(ys[0][ix,:2],ys[1][ix,:2])))))
    print(csv('flight',rows).iloc[:6].round(3).to_string(index=False))
def load(i):
    gt=np.loadtxt(f'data/{i}GroundTruth.data',skiprows=2)
    assert np.allclose(gt[:,0],315964800+gt[:,1]*604800+gt[:,2]-18,rtol=0,atol=.001)
    ll=gt[:,[3,6]]+gt[:,[4,7]]/60+gt[:,[5,8]]/3600
    dst,m=read_mask(i,ll,scales(ll[:,0].mean()))
    xy=np.stack(maps.t.transform(ll[:,1],ll[:,0]),1)
    p,s,h=maps.load()
    use=maps.sh.is_valid(p)&(maps.sh.area(p)>0)
    h=np.where(np.isfinite(h),h,27.)
    Bs=[maps.sky(xy,p[use],s[use],h[use],5,centres=c) for c in (False,True)]
    for ch in 'AB':
        z=zipfile.ZipFile(f'data/{i}GNSS.data')
        nm,=[k for k in z.namelist() if k.endswith('ublox.f9p.'+('splitter.' if ch=='A' else '')+'nmea')]
        raw,bad=fixes(z.read(nm))
        a=np.loadtxt(f'data/{i}{ch}.pos',comments='%')
        pos={315964800+w*604800+t-18:(lat,lon,q) for w,t,lat,lon,_,q,*_ in a}
        assert len(pos)==len(a)
        for sol,obs in [('GGA',raw),('SPP',pos)]:
            v=np.array([obs.get(t,[np.nan]*3) for t in gt[:,0]])
            e= en(ll,v[:,:2]);ang=np.radians(gt[:,18])
            d=.86*np.stack([np.sin(ang),np.cos(ang)],1)
            r=norm(e)
            yield pd.DataFrame(dict(area=['TST','WH','MK'][i],ch=sol+ch,t=gt[:,0].astype(int),Q=gt[:,19],code=v[:,2],x=xy[:,0],y=xy[:,1],E=e[:,0],N=e[:,1],r=r,plus=norm(e+d),minus=norm(e-d),early=norm(en(np.roll(ll,1,axis=0),v[:,:2])),late=norm(en(np.roll(ll,-1,axis=0),v[:,:2])),B=m[:,1],dist=dst,osm=Bs[0],centre=Bs[1],bad=bad))
def stats(k,g):
    f=g.dropna();e=f[['E','N']].values;r=f.r.to_numpy()
    z=dict(area=k[0],ch=k[1],total=len(g),n=len(r),bad=g.bad.iloc[0],med=np.median(r),p95=np.quantile(r,.95),peak=max(r),gt25=sum(r>25),gt35=sum(r>35),gt50=sum(r>50),runs25=sum((r>25)&np.r_[True,(r[:-1]<=25)|(np.diff(f.t)>1)]),east=e[:,0].mean(),north=e[:,1].mean(),sdRatio=np.sqrt(np.linalg.cond(np.cov(e.T))),q2n=sum(f.Q<=2),q2p95=f.r[f.Q<=2].quantile(.95),plus=f.plus.quantile(.95),minus=f.minus.quantile(.95),early=g.early.iloc[1:].quantile(.95),late=g.late.iloc[:-1].quantile(.95),mask10=sum(f.dist<=10))
    for m in ['B','osm','centre']:
        t=f[f.dist<=10];z['rho'+m]=spearmanr(t.r,t[m]).statistic
    rng=np.random.default_rng(735)
    ix=(f.t-g.t.min())//60;blocks=np.unique(ix)
    for name in ['E','N']:
        a=f.set_index('t')[name]
        def lag(t):
            h=pd.concat([a,a.rename(index=lambda j:j-t)],axis=1).dropna()
            return h.corr().iloc[0,1]
        for t in (1,5,10,30):z[name+str(t)]=lag(t)
        v=a.to_numpy();ids=[np.where(ix==b)[0] for b in blocks]
        samples=[v[np.concatenate([ids[j] for j in row])].mean() for row in rng.integers(len(ids),size=(999,len(ids)))]
        z[name+'lo'],z[name+'hi']=np.quantile(samples,[.025,.975])
    tau=np.arange(1,31)
    ac=np.array([np.mean([f.set_index('t')[c].corr(f.set_index('t')[c].rename(index=lambda j:j-t)) for c in ['E','N']]) for t in tau])
    if np.isfinite(ac).all():
        z['tauExp']=least_squares(lambda x:np.exp(-tau/x[0])-ac,[6],bounds=(.05,300)).x[0]
    a,b=cKDTree(f[['x','y']]).query_pairs(100,output_type='ndarray').T
    dt=f.t.to_numpy()[b]-f.t.to_numpy()[a];d=norm(f[['x','y']].values[b]-f[['x','y']].values[a])
    for lo,hi in [(0,10),(10,30),(30,100)]:
        sel=(dt>=60)&(d>=lo)&(d<hi);z['pairs'+str(lo)]=sum(sel)
        if sel.any():z['gamma'+str(lo)]=np.mean(norm(e[a[sel]]-e[b[sel]])**2)/4
    return z

def study():
    df=pd.concat([f for i in range(3) for f in load(i)],ignore_index=True)
    df.to_csv("data/new.tmp",index=False);__import__("os").replace("data/new.tmp","data/private.csv")
    print(csv('real',[stats(k,g) for k,g in df.groupby(['area','ch'])])[['area','ch','total','n','med','p95','gt25','gt35','gt50','rhoB','rhoosm','tauExp']].round(3).to_string(index=False))
    out=[];win=[];spectra=[]
    for (site,ch),g in df.groupby(['area','ch']):
        tr=df[(df.area!=site)&(df.ch==ch)&(df.dist<=10)].dropna()
        df2=g[g.dist<=10].dropna()
        for kind in ('constant','proxy','fitted','osmfit'):
            def design(f):
                x=np.array(f['osm' if kind=='osmfit' else 'B'])
                return np.stack([np.ones(len(x)),(x/.4)**3],1)
            a,b=nnls(design(tr),tr.r**2/2)[0]
            if kind=='constant':a,b=(tr.r**2).mean()/2,0.
            s=np.sqrt(np.maximum(.25,design(df2)@[a,b])) if kind!='proxy' else maps.field(df2.B.values)
            r=df2.r.values;err=r**2/2/s**2
            d=dict(site=site,ch=ch,kind=kind)
            out.append(dict(d,n=len(s),train=len(tr),a=a if kind!='proxy' else None,b=b if kind!='proxy' else None,medsig=np.median(s),nll=np.mean(np.log(2*np.pi*s**2)+err),cov95=np.mean(err<=-np.log(.05)),gt25=sum(r>25),expected25=np.exp(-.5*(25/s)**2).sum()))
            t=df2.t.to_numpy()-g.t.min()
            if kind=='osmfit':continue
            for T in (30,60,120):
                n=int((g.t.max()-g.t.min()+1)//T)
                ids=[np.flatnonzero(t//T==j) for j in range(n)]
                ix=[j for j in ids if len(j)==T]
                for W in (5,10,15,25,35,50):
                    R=np.array([bound(W/s[j],1.) for j in ix])
                    hit=np.array([np.max(r[j])>W for j in ix],bool)
                    win.append(dict(d,T=T,W=W,attempts=n,complete=len(ix),events=hit.sum(),expectedUpper=R.sum(),accepted=sum(R<=.01),misses=sum(hit&(R<=.01))))
    csv('fit',out);csv('windows',win)
if __name__=='__main__':study();drone()
