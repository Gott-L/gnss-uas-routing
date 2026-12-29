"""Diagnostic, not a route validation. Repeat Sec. 4 ramps over exactly 66 steps."""
import numpy as np
from scipy.integrate import quad
from scipy.stats import ncx2
from scipy.special import ndtr
rho=0.999167365340139
s2=1-rho*rho
v=15.
dt=.2
T=66*dt
kappa=1/np.sqrt(3*8)
k0=np.sqrt(2*(1-rho))/dt
for W,lo,hi in [(50.,4.,16.),(35.,4.,14.)]:
    slope=(hi-lo)*v/200
    def b(t): return W/(lo+t*slope)
    def bdot(t):return -W*slope/(lo+t*slope)**2
    def rate(t,k,dynamic):
        d=bdot(t) if dynamic else 0.
        return b(t)*np.exp(-b(t)**2/2)*(k/np.sqrt(2*np.pi)*np.exp(-.5*(d/k)**2)-d*ndtr(-d/k))
    def q2(a,c):return quad(lambda r: r*np.exp(-r*r/2)*ncx2.sf(c*c/s2,2,(rho*r)**2/s2),0,a,epsabs=1e-15,epsrel=1e-11,limit=400)[0]
    ts=np.arange(66)*dt
    forward=sum(q2(b(t),b(t+dt)) for t in ts)
    original=sum(rate(t,k0,False)*dt for t in ts)
    stationary=quad(lambda t:rate(t,kappa,False),0,T)[0]
    moving=quad(lambda t:rate(t,kappa,True),0,T)[0]
    print('W,forward discrete,local original,stationary integral,moving integral,relative % vs discrete:',W,forward,original,stationary,moving,(moving/forward-1)*100)
