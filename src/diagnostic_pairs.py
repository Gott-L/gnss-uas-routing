"""Spot checks of the complete lookup including clipping. Not interval proofs."""
from routes import q,bound,S,samples
from scipy.integrate import quad
from scipy.stats import ncx2
import numpy as np,pandas as pd
def check():
    out=[]
    for dt in (.2,1.):
        a,c=np.exp(-dt/np.array([3.,8.]))
        rho=(a+c)/(1+a*c);v=1-rho**2
        def entry(x,y):
            def integrand(r):return r*np.exp(-r*r/2)*ncx2.sf(y*y/v,2,r*r*rho*rho/v)
            h=np.sqrt(v)/rho
            pts=np.asarray([y/rho+i*h for i in [-12,-5,-1,0,1,5,12]])
            return quad(integrand,0,x,epsabs=1e-34,epsrel=5e-11,points=pts[(pts>0)&(pts<x)],limit=200)[0]
        for x in [.3,1.,3.,5.,8.5,9.]:
            for y in [.3,1.,3.,5.,8.5,9.]:
                ref=.5*(entry(x,y)+entry(y,x))
                upper=float(q(np.array([x]),np.array([y]),dt)[0])
                assert upper>=ref*(1-1e-10)
                out.append(dict(dt=dt,x=x,y=y,ref=ref,lookup=upper,ratio=upper/ref))
    f=pd.DataFrame(out)
    f.to_csv('results/paircheck.csv',index=False)
    print('min lookup / quadrature',f.ratio.min())
    for s in ([3,5],[5,3]):
        h,extra=samples([100],s,3)
        print('100 m',s,bound(25/h,.2,S(25/s[-1]) if extra else 0))
if __name__=='__main__':check()
