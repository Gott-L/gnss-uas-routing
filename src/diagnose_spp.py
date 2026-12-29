"""Repeat SPP with RTKLIB diagnostics enabled. Requires original SPP, RINEX and urban.py outputs.
Usage: python src/diagnose_spp.py. Input traces live in a temporary directory.
"""
import subprocess,os,datetime,re,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
def run(k,root,rerun=True):
    i,ch=k
    record=f'{i}{ch}'
    traces=Path(root)/(record+'_diag.pos')
    if rerun:
        subprocess.run([os.environ.get('RTK','rnx2rtkp'),'-p','0','-m','10','-sys','G,R,E,C','-x','2','-o',str(traces),f'data/{record}.obs',f'data/{i}.nav'],check=True,stderr=subprocess.DEVNULL)
    gt=np.loadtxt(f'data/{i}GroundTruth.data',skiprows=2)
    secs=set(gt[:,2].astype(int)%86400)
    a=np.loadtxt(traces,comments='%')
    assert np.array_equal(a,np.loadtxt('data/'+record+'.pos',comments='%'))
    t=(a[:,1]%86400)
    used=np.isin(t,list(secs));near=np.isin(np.round(t),list(secs))
    chi=set();few=set();other=set()
    for line in Path(str(traces)+'.trace').read_text().splitlines():
        m=re.search(r'(\d\d):(\d\d):(\d\d)\.(\d+): point pos error',line)
        if not m:continue
        hh,mm,ss=map(int,m.groups()[:3]);sec=3600*hh+60*mm+ss
        if sec not in secs:continue
        if 'chi-square error' in line:chi.add(sec)
        elif 'lack of valid sats' in line:few.add(sec)
        else:other.add(sec)
    alltimes=set(np.round(t[near]).astype(int))
    assert len(alltimes.union(chi,few,other))==len(alltimes)+len(chi)+len(few)+len(other)
    rest=len(secs-alltimes-chi-few-other)
    a=a[used];sd=np.hypot(a[:,7],a[:,8]);quality=sd<=10
    site=['TST','WH','MK'][i]
    df=pd.read_csv('data/private.csv')
    r=df[(df.area==site)&(df.ch=='SPP'+ch)].dropna(subset=['r'])
    assert np.max(np.abs(r.t.values-(315964800+604800*a[:,0]+a[:,1]-18)))<.0001
    sel=r.r.values[quality]
    return dict(site=site,receiver=ch,n_reference=len(secs),n_matched=used.sum(),n_ms_unmatched=(near&~used).sum(),n_chisq_reject=len(chi),n_too_few=len(few),n_other=len(other),n_no_output_or_reject_record=rest,sd10_kept=len(sel),sd10_gt25=sum(sel>25),sd10_p95=np.quantile(sel,.95),sd10_peak=max(sel),sd_at_peak=sd[r.r.values.argmax()],sv_at_peak=a[r.r.values.argmax(),6])
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        out=[run((i,j),d) for i in range(3) for j in 'AB']
        pd.DataFrame(out).to_csv('results/diagnostic_spp.csv',index=False)
