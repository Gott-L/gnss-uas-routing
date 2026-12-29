"""Non-overlapping measured windows with 60 alternative origins.
Origins share raw samples and cannot be pooled as independent trials.
"""
import numpy as np,pandas as pd
def phase_check():
    g=pd.read_csv('data/private.csv')
    f=g[g.ch=='GGAB']
    rows=[]
    for j in range(60):
        n=m=good=both=0
        for area,d in f.groupby('area'):
            assert (np.diff(d.t)==1).all()
            h=d.iloc[j:]
            ix=(h.t-h.t.min())//60
            valid=h.r.groupby(ix).count()==60
            q=h.Q.groupby(ix).max()<=2
            hit=h.r.groupby(ix).max()>25
            n+=sum(valid)
            m+=sum(valid&hit)
            good+=sum(valid&q)
            both+=sum(valid&q&hit)
        rows.append(dict(offset=j,complete=n,events=m,complete_qle2=good,events_qle2=both))
    a=pd.DataFrame(rows)
    a.to_csv('results/window_origins.csv',index=False)
    print(a.describe().round(2))
if __name__=='__main__':phase_check()
