"""Independent audit of the target-side tie convention in empirical rank transfer.

Rows condition on the archived planning results. Only target-node boundary
ties are changed, keeping donor ranks, route selection and clock fixed.
"""
import numpy as np
import pandas as pd
from routes import Grid,samples
from sim import replay


def audit():
    df=pd.read_csv('results/all.csv')
    df=df.query('W==25 and eps==0.01 and status=="returned"')
    donors=replay()
    out=[]
    for city in ('FT','HK'):
        g=Grid(city,25,full=False)
        paths=np.load(f'results/paths{city}25.npz')
        nodes=g.s[g.usable]
        cut=np.quantile(nodes,[1/3,2/3])
        for right in [False,True]:
            node_counts=np.bincount(np.digitize(nodes,cut,right=right),minlength=3)
            for method,sel in df[df.city==city].groupby('method'):
                values=[]
                for row in sel.itertuples():
                    path=paths[row.path]
                    L=np.linalg.norm(np.diff(g.xy[path],axis=0),axis=1)
                    s=g.s[path]
                    z,rem=samples(L,s,15.)
                    if rem:z=np.r_[z,s[-1]]
                    k=(-len(z))%10
                    block_scale=np.nanmedian(np.pad(z,(0,k),constant_values=np.nan).reshape(-1,10),axis=1)
                    bins=np.digitize(block_scale,cut,right=right)
                    col=np.full(len(bins),9);col[-1]-=k
                    rates=[1-np.prod(1-donors[ch,25][bins,col]) for ch in ('GGAB','SPPB')]
                    if right:np.testing.assert_allclose(rates,[row.GGAB,row.SPPB],atol=1e-12)
                    values.append([*rates,np.isin(block_scale,cut).mean()])
                m=np.mean(values,axis=0)
                out.append(dict(city=city,policy=method,W=25,eps=.01,n=len(values),
                                target_tie='lower' if right else 'upper',
                                cut1=cut[0],cut2=cut[1],nodes1=node_counts[0],
                                nodes2=node_counts[1],nodes3=node_counts[2],
                                GGAB=m[0],SPPB=m[1],mean_fraction_tied=m[2]))
    return pd.DataFrame(out)


if __name__=='__main__':
    a=audit()
    a.to_csv('results/rank_ties.csv',index=False)
    print(a[a.policy=='entry'].to_string(index=False))

