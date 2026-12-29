"""Reproducible, descriptive UrbanNav input audit. No flight or model validation claim."""
from pathlib import Path
from datetime import datetime,timezone
import numpy as np, csv, hashlib, json, zipfile, re, functools, operator, sys
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
HERE=Path(__file__).resolve().parent
def digest(f):
    h=hashlib.sha256()
    with open(f,'rb') as g:
        for chunk in iter(lambda:g.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def dm(v):
    x=float(v);return x//100+x%100/60
def utc(s,midnight):
    return midnight+3600*int(s[:2])+60*int(s[2:4])+float(s[4:])
def fixes(raw):
    rows=[];dates=set(); bad=0
    for line in raw.splitlines():
        if not line.startswith(b'$') or not (line[3:6] in (b'GGA',b'RMC')):continue
        msg,_,cs=line[1:].partition(b'*')
        if not re.match(b'^[0-9A-Fa-f]{2}',cs) or int(cs[:2],16)!=functools.reduce(operator.xor,msg,0):
            bad+=1;continue
        v=msg.decode('ascii').split(',')
        if v[0].endswith('RMC') and v[9]:dates.add(v[9])
        if v[0].endswith('GGA') and v[6] in ('1','2','4','5') and v[3]=='N' and v[5]=='E':
            rows.append((v[1],dm(v[2]),dm(v[4]),int(v[6])))
    assert len(dates)==1,dates
    md=datetime.strptime(dates.pop(),'%d%m%y').replace(tzinfo=timezone.utc).timestamp()
    a={utc(t,md):(lat,lon,q) for t,lat,lon,q in rows}
    assert len(a)==len(rows),'Duplicate epochs'
    return a,bad
def scales(lat):
    f=np.radians(lat);c=1-0.00669437999014*np.sin(f)**2
    return np.array([6335439.3273/c**1.5,6378137*np.cos(f)/np.sqrt(c)])*np.pi/180
def read_mask(idx,xy,scale):
    f=HERE/f'{idx}Skymask.data'
    assert f.stat().st_size==[256671559,343531967,298723900][idx], 'Check mask size'
    c=HERE/f'mask{idx}.npy'
    if not c.exists():
        rows=[]
        with f.open() as g:
            next(g)
            for line in g:
                if not line.strip():continue
                a=np.fromstring(line,sep=',')
                if len(a)!=364:raise ValueError(str(a[:4]))
                if a[2]!=5:continue
                b=a[3:363]
                if np.isfinite(b).all() and b.min()>=0 and b.max()<=90:
                    rows.append([a[0],a[1],b.mean()/90,b.reshape(12,30).max(axis=1).mean()/90])
        np.save(c,rows)
    a=np.load(c)
    a=a[np.isfinite(a).all(axis=1) & (a[:,0]>22) & (a[:,0]<23) & (a[:,1]>114) & (a[:,1]<115)]
    dist,ids=cKDTree(a[:,:2]*scale).query(xy*scale)
    return dist,a[ids,2:]
def check(idx,sky):
    gt=np.loadtxt(HERE/f'{idx}GroundTruth.data',skiprows=2)
    assert len(set(gt[:,0]))==len(gt)
    assert np.max(abs(gt[:,0]-(315964800+gt[:,1]*604800+gt[:,2]-18)))<0.001
    ll=gt[:,[3,6]]+gt[:,[4,7]]/60+gt[:,[5,8]]/3600
    scale=scales(ll[:,0].mean())
    if sky:dist,m=read_mask(idx,ll,scale)
    z=zipfile.ZipFile(HERE/f'{idx}GNSS.data')
    for suffix in ['ublox.f9p.splitter.nmea','ublox.f9p.nmea']:
        nm,=[k for k in z.namelist() if k.endswith(suffix)]
        obs,bad=fixes(z.read(nm))
        ix=np.array([i for i,t in enumerate(gt[:,0]) if t in obs])
        a=np.array([obs[t] for t in gt[ix,0]])
        en=((a[:,:2]-ll[ix])*scale)[:,::-1]
        e=np.linalg.norm(en,axis=1)
        pairs=np.diff(gt[ix,0])==1
        rho=[np.corrcoef(u[:-1][pairs],u[1:][pairs])[0,1] for u in en.T]
        row=dict(area=['TST','Whampoa','MongKok'][idx],receiver=suffix,reference_epochs=len(gt),valid_GGA=len(obs),bad_checksum=bad,matched=len(ix),quality_codes=str(np.unique(a[:,2].astype(int)).tolist()),median_m=np.median(e),p95_m=np.quantile(e,.95),above25=int(sum(e>25)),above35=int(sum(e>35)),above50=int(sum(e>50)),lag1_E=rho[0],lag1_N=rho[1])
        if sky:
            good=dist[ix]<=10
            mask=m[ix][good];rad=e[good]
            row.update(mask_within10m=int(good.sum()),mask_dist_median=np.median(dist[ix]),spearman_mean=spearmanr(rad,mask[:,0]).statistic,spearman_sector=spearmanr(rad,mask[:,1]).statistic)
        yield {k:round(float(v),5) if isinstance(v,(float,np.floating)) else v for k,v in row.items()}
if __name__=='__main__':
    sky='--sky' in sys.argv
    out=[]
    for i in range(3):
        for x in check(i,sky):
            print(x,flush=True);out.append(x)
    with open(HERE/('pilot_sky.csv' if sky else 'pilot.csv'),'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)

