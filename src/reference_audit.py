"""Checks on raw INSANE antenna states and paired UrbanNav epochs.
Run from the directory containing data/ and results/ after urban.py.
Writes aggregate results only. Status 1 is a numerical filter, no unverified
meaning for the field is assumed. All time shifts are sensitivity tests.
"""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from pyproj import Geod

def write(name,rows):
    pd.DataFrame(rows).to_csv('results/'+name+'.csv',index=False)

def compare():
    geo=Geod(ellps='WGS84')
    z=ZipFile('data/outdoor_1_sensors.zip')
    def read(n,k):
        return np.loadtxt(z.open('outdoor_1_sensors/'+n+'.csv'),delimiter=',',skiprows=k)
    u=read('px4_gps',1)
    t=u[:,0]
    states=[];points=[];delta=[];rows=[];gaps=[];valid=[]
    for i in [1,2]:
        rr=read(f'ground_truth/rtk_gps{i}_data_revised',0)
        raw=read(f'rtk_gps{i}',1)[:len(rr)]
        assert np.max(abs(rr[:,1:4]-raw[:,2:5]))<1e-9
        delta.append(np.median(raw[:,0]-rr[:,0]))
        assert np.max(abs(raw[:,0]-rr[:,0]-delta[-1]))<1e-6
        j=np.searchsorted(rr[:,0],t).clip(1,len(rr)-1)
        valid.append((t>=rr[0,0])&(t<=rr[-1,0]))
        gaps.append(rr[j,0]-rr[j-1,0])
        states.append((raw[j,-1]==1)&(raw[j-1,-1]==1))
        points.append(np.array([np.interp(t,rr[:,0],rr[:,k]) for k in (1,2,3)]).T)
    print('Raw minus revised clock offset',delta)
    mid=np.mean(points,axis=0)
    ok=np.all(valid,axis=0)&(np.max(gaps,axis=0)<=.51)
    alt=mid[:,2]-np.median(mid[ok,2][:25])
    h=geo.inv(u[:,2],u[:,1],mid[:,1],mid[:,0])[2]
    baseline=geo.inv(points[0][:,1],points[0][:,0],points[1][:,1],points[1][:,0])[2]
    for name,flag in [('all_aligned',ok),('over_3m',ok&(alt>3)),('status_1_at_all_brackets',ok&(alt>3)&np.all(states,axis=0)),('brackets_within_260ms',ok&(alt>3)&(np.max(gaps,axis=0)<=.26)),('tight_baseline_1.10_1.30m',ok&(alt>3)&(abs(baseline-1.2)<=.1))]:
        r=h[flag]
        rows.append(dict(condition=name,n=len(r),median=np.median(r),p95=np.quantile(r,.95),maximum=max(r),gt5=sum(r>5),gt25=sum(r>25)))
    write('flight_audit',rows)

def pair():
    f=pd.read_csv('data/private.csv')
    rows=[];windows=[]
    for (site,ch),g in f[f.ch.str.startswith('GGA')].groupby(['area','ch']):
        a=ch[-1]; y=f[(f.area==site)&(f.ch=='SPP'+a)]
        pairs=g.merge(y,on='t',validate='one_to_one').dropna(subset=['r_x','r_y'])
        assert (np.diff(g.t)==1).all()
        rows.append(dict(site=site,receiver=a,paired=len(pairs),native_p95=np.quantile(pairs.r_x,.95),spp_p95=np.quantile(pairs.r_y,.95),native_gt25=sum(pairs.r_x>25),spp_gt25=sum(pairs.r_y>25)))
        k=(g.t-g.t.min())//60
        for mode in ['r','plus','minus','early','late','Qle2']:
            h=g.r.copy() if mode=='Qle2' else g[mode].copy()
            if mode=='early':h.iloc[0]=np.nan
            if mode=='late':h.iloc[-1]=np.nan
            if mode=='Qle2':h[g.Q>2]=np.nan
            v=h.groupby(k).count()==60;hit=h.groupby(k).max()>25
            windows.append(dict(site=site,receiver=a,scenario=mode,available=h.notna().sum(),gt25=sum(h>25),peak=h.max(),complete=sum(v),events=sum(v&hit)))
    write('paired_gnss',rows)
    write('reference_audit',windows)

if __name__=='__main__':
    compare();pair()
