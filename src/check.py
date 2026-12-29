from routes import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import planner,heapq
def legacy():
    f=pd.read_csv('data/prevalence.csv')
    s,r,c=planner.load_sigma();blocked=planner.load_blocked()
    u,v,L=planner._grid_graph(r,c,blocked)
    rows=[]
    for rec in f.itertuples():
        p=planner._shortest(r*c,u,v,L,rec.src,rec.dst)
        for W in (25,35,50):
            l,x=planner.route_certificate(p,s.ravel(),W,c)
            rows.append(dict(od=rec.od,W=W,risk=x,delta=x-getattr(rec,'cert_w'+str(W))))
    pd.DataFrame(rows).to_csv('results/legacy.csv',index=False)
    old=pd.read_csv('data/rcsp.csv')
    for k in ['exact','lagr']:
        def cuts(path):
            a,b=np.divmod(np.fromstring(path,sep=',',dtype=int),c)
            return np.count_nonzero(blocked[a[1:],b[:-1]]|blocked[a[:-1],b[1:]])
        old[k+'_cuts']=old['path_'+k].map(cuts)
    print(old[['exact_cuts','lagr_cuts']].gt(0).sum(),flush=True)
    old.drop(columns=['path_exact','path_lagr']).to_csv('results/legacyRC.csv',index=False)
def exact(g,x,y,eps):
    # Pareto search on the local proxy, no claim for the canonical risk
    allowance=eps-.5*S(g.W/g.s[[x,y]]).sum()
    def d(w):
        return dijkstra(csr_matrix((w,g.col,g.row),shape=(g.n,g.n)),indices=y)
    h=d(g.cost);risk=g.weights['entry'];low=d(risk)
    todo=[(h[x],0.,0.,x,None)];seen=[[] for _ in range(g.n)]
    n=0
    while todo:
        _,l,r,i,parent=heapq.heappop(todo)
        if r+low[i]>allowance+1e-14:continue
        if any(a<=l+1e-8 and b<=r+1e-14 for a,b in seen[i]):continue
        seen[i].append((l,r));n+=1
        pred=(i,parent)
        if n>300000:return 'cap',n,None
        if i==y:
            v=[]
            while pred is not None:
                i,pred=pred;v.append(i)
            return 'done',n,np.array(v[::-1])
        for j in range(g.row[i],g.row[i+1]):
            a=int(g.col[j]);ll=l+g.cost[j];rr=r+risk[j]
            if rr+low[a]<=allowance+1e-14:heapq.heappush(todo,(ll+h[a],ll,rr,a,pred))
    return 'infeasibleProxy',n,None
def proxy(g):
    src=np.repeat(np.arange(g.n),np.diff(g.row))
    w=csr_matrix((g.weights['entry'],g.col,g.row),shape=(g.n,g.n))
    def f(p):
        return min(1.,float(w[p[:-1],p[1:]].sum())+.5*S(g.W/g.s[p[[0,-1]]]).sum())
    return f
def audit(city):
    g=Grid(city,25);f=proxy(g)
    data=pd.read_csv('results/routes'+city+'25.csv')
    rows=[];exactrows=[]
    for j,(od,x,y,st) in enumerate(selected(city)):
        d=data[(data.od==od)&(data.method=='entry')]
        for r in d.itertuples():
            eps=r.eps;lo=0;hi=1e11
            for k in range(-1,24):
                price=0 if k<0 else hi if k==0 else np.sqrt(hi*lo) if lo else hi*.5
                p=g.solve(x,y,'entry',price);pr=f(p);R=g.eval(p)['entry']
                rows.append(dict(city=city,od=od,eps=eps,k=k,path=digest(p),price=price,proxy=pr,R=R))
                if R<=eps:
                    if k<0:break
                    hi=price
                else:lo=price
                if k==0 and R>eps:break
                if k>0 and lo and hi/lo<1.05:break
            assert k+2==r.calls
            if city=='FT' and j<20 and eps in (.05,.01):
                t=time.perf_counter()
                reason,n,p=exact(g,x,y,eps)
                a=dict(od=od,eps=eps,n=n,status=reason,sec=time.perf_counter()-t,heur=r.length)
                if p is not None:a.update(g.eval(p),proxy=f(p))
                exactrows.append(a)
    if exactrows:pd.DataFrame(exactrows).to_csv('results/pareto.csv',index=False)
    pd.DataFrame(rows).to_csv('results/audit'+city+'.csv',index=False)
def tests():
    for dt in [.2,1.]:
        planner.DT=dt;print('rho',dt,planner.rho_lag1(),flush=True)
        for u,v in [(3,5),(3,3),(10,4)]:
            b=np.linspace(u,v,101)
            assert abs(bound(b,dt)-bound(b[::-1],dt))<1e-13
    for L in (99,100):
        s,r=samples([L],[3,5],3)
        assert r==(L==100)
        assert len(s)==34 and ((s[-1]==5)==(L==99))
    g=Grid('FT',25);x,y=selected('FT')[0][1:3]
    for price in [0,10,1e4,1e11]:
        w=g.cost+price*g.weights['entry']
        v=csr_matrix((w,g.col,g.row),shape=(g.n,g.n))
        p=g.solve(x,y,'entry',price)
        np.testing.assert_allclose(v[p[:-1],p[1:]].sum(),dijkstra(v,indices=x)[y],rtol=1e-12)
if __name__=='__main__':
    legacy();tests()
    with Pool(2) as pool:pool.map(audit,['FT','HK'])
