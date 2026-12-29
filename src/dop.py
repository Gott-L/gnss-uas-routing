"""GPS-only visibility sensitivity. Static GPS geometry, approximate, no signal simulation."""
import numpy as np,pandas as pd
from pyproj import Transformer
import maps
from routes import Grid,selected
from numpy import sin,cos
def orbit(t):
    lines=open('data/0.nav').readlines();pool={}
    for i,line in enumerate(lines):
        if line.startswith('G') and line[1].isdigit():
            a=[float(l[j:j+19]) for l in lines[i+1:i+7] for j in range(4,80,19)]
            if a[21]==0 and abs(a[8]-t)<=7200:pool.setdefault(line[:3],[]).append(a)
    xyz=[]
    for sat,x in sorted(pool.items()):
        _,rs,dn,m0,uc,e,us,sa,toe,ic,o,iss,i0,rc,w,od,idot,*_=min(x,key=lambda a:abs(a[8]-t))
        dt=t-toe;a=sa*sa;om=7.2921151467e-5
        M=m0+dt*((3.986005e14/a**3)**.5+dn)
        E=M
        for j in range(10):E=M+e*sin(E)
        phi=w+np.arctan2(np.sqrt(1-e*e)*sin(E),cos(E)-e)
        c=cos(2*phi);s=sin(2*phi)
        u=phi+uc*c+us*s;r=a*(1-e*cos(E))+rc*c+rs*s
        inc=i0+idot*dt+ic*c+iss*s;O=o+(od-om)*dt-om*toe
        x=r*cos(u);y=r*sin(u)
        xyz.append([x*cos(O)-y*cos(inc)*sin(O),x*sin(O)+y*cos(inc)*cos(O),y*sin(inc)])
    assert len(xyz)>=25
    return np.array(xyz)
def angles(c,t):
    x,y,r,k=maps.bounds[c]
    lon,lat=maps.t.transform(x+k*50,y-r*50,direction='INVERSE')
    d=orbit(t)-Transformer.from_crs(4979,4978,always_xy=True).transform(lon,lat,40)
    a,b=np.deg2rad([lon,lat])
    enu=d@np.array([[-sin(a),cos(a),0],[-cos(a)*sin(b),-sin(a)*sin(b),cos(b)],[cos(a)*cos(b),sin(a)*cos(b),sin(b)]]).T
    u=enu/np.linalg.norm(enu,axis=1,keepdims=True)
    # UTM grid convergence, project a small due-east displacement.
    east=np.subtract(maps.t.transform(lon+.00001,lat),maps.t.transform(lon,lat))
    az=(np.arctan2(u[:,1],u[:,0])+np.arctan2(east[1],east[0]))%(2*np.pi)
    el=np.arcsin(u[:,2])/(np.pi/2)
    return np.column_stack((u,np.ones(len(u)))),(az*12/(2*np.pi)).astype(int),el
def main():
    out=[];rows=[]
    for city in ['FT','HK']:
        p,s,h,_=maps.buildings(city)
        for alt in [20,40,60]:
            g=Grid(city,25,alt=alt,full=False)
            sky=maps.sky(g.xy,p,s,h,alt,full=True)
            assert np.max(abs(sky.mean(axis=1)-g.z['B']))<1e-12
            for t in [95593,102793,109993]:
                A,az,el=angles(city,t)
                vis=(el>1/9)&(el>sky[:,az])
                masks,inv=np.unique(vis,axis=0,return_inverse=True)
                def dop(m):
                    v=A[m]
                    if len(v)<4:return np.inf
                    return np.sqrt(np.trace(np.linalg.inv(v.T@v)[:2,:2]))
                d=np.array(list(map(dop,masks)))[inv];ix=g.usable
                out.append(dict(city=city,alt=alt,t=t,n=ix.sum(),open=sum(el>1/9),mean_visible=vis[ix].sum(axis=1).mean(),loss=np.mean(~np.isfinite(d[ix])),median=np.median(d[ix&np.isfinite(d)])))
                if alt==40:
                    model=np.minimum(d,20);u=np.repeat(np.arange(g.n),np.diff(g.row))
                    g.weights['hdop']=g.cost*(model[u]+model[g.col])*.5
                    for od,x,y,st in selected(city):
                        a=g.solve(x,y,'hdop',.2);row=g.eval(a)
                        row.update(t=t,od=od,city=city,st=st,detour=row['length']/g.eval(g.solve(x,y))['length']-1,loss=np.mean(~np.isfinite(d[a])))
                        rows.append(row)
    pd.DataFrame(out).to_csv('results/visibility.csv',index=False)
    pd.DataFrame(rows).to_csv('results/dop.csv',index=False)
if __name__=='__main__':main()
