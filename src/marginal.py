"""Independent necessary condition for model feasibility on the default grids.

For any internal vertex of a path, at least one regular tick lies within h/2
of it along that path, since there is at least a complete edge on both sides.
With linear interpolation and scale floor s0, that tick's scale is at least
s0 + (1-h/(2*Lmin))*(scale_at_vertex - s0).  If the radial tail at this
lower scale exceeds the budget, every path visiting this vertex fails.
Endpoints are tested directly. This check ignores the search price.
"""
from routes import Grid, S, graph, EPS
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np
import pandas as pd


def run():
    rows=[]
    for city in ('FT','HK'):
        for w in [25,35,50]:
            g=Grid(city,w,full=False)
            ok,_=graph(g.z,g.m)
            u,v,L=(g.z[key][ok] for key in ('u','v','L'))
            df=pd.read_csv(f'results/routes{city}{w}.csv')
            assert g.s.min()>=3 and g.h==3 and L.min()==100
            lower_scale=3+(1-g.h/(2*L.min()))*(g.s-3)
            marginal=S(w/lower_scale)
            for eps in EPS:
                # Omit ambiguous cases close to floating-point equality.
                excluded=marginal>eps+1e-10
                keep=~(excluded[u]|excluded[v])
                mat=csr_matrix((L[keep],(u[keep],v[keep])),shape=(g.n,g.n))
                _,labels=connected_components(mat,directed=False)
                sel=df[(df.method=='entry')&(df.eps==eps)&(df.status!='geometry')]
                assert np.all(S(w/g.s[sel.x])<eps) and np.all(S(w/g.s[sel.y])<eps)
                unreachable=labels[sel.x]!=labels[sel.y]
                assert not np.any(unreachable & (sel.status=='returned').values)
                rows.append(dict(city=city,W=w,eps=eps,connected=len(sel),
                                 removed=sum(g.usable&excluded),
                                 no_return=sum(sel.status=='not_found'),
                                 excluded_by_marginal=int(unreachable.sum()),
                                 unresolved=sum((sel.status=='not_found').values&~unreachable)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    checks=run()
    print(checks.to_string(index=False))
    checks.to_csv('results/marginal.csv',index=False)

