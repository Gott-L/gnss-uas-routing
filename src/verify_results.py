"""Offline assertions for the delivered tables, graph search and event counting."""
from report import *
from check import tests
from routes import run,selected,digest
def audit():
    tests()
    from check_transfer import check_aloe
    check_aloe()
    assert len(read('paircheck'))==72 and read('paircheck').ratio.min()>1.
    marg=read('marginal')
    assert marg.excluded_by_marginal.sum()==380 and marg.unresolved.sum()==224
    assert (marg.excluded_by_marginal+marg.unresolved==marg.no_return).all()
    b=read('rank_ties').query('city=="FT" and policy=="entry"').set_index('target_tie')
    np.testing.assert_allclose([b.loc['lower'].GGAB,b.loc['upper'].GGAB],[.185681,.323722],atol=1e-6)
    assert (read('continuous').possible>=read('continuous').complete).all()
    s=read('diagnostic_spp')
    assert (s.n_reference==s.n_matched+s.n_ms_unmatched+s.n_chisq_reject+s.n_other+s.n_too_few+s.n_no_output_or_reject_record).all()
    assert read('paired_gnss').query("site=='MK' and receiver=='B'").iloc[0].native_gt25==2
    assert read('window_origins').events.sum()==66
    assert read('flight_audit').query('condition=="over_3m"').iloc[0].n==675
    z=read('zurich_flight').iloc[0]
    assert (z.n,z.gt10,z.gt25)==(2708,59,0)
    np.testing.assert_allclose([z.rmseX,z.rmseY],[2.22,3.76],atol=.005)
    b=read('zurich_model').query("training=='B' and method=='mask' and height=='10m'").iloc[0]
    np.testing.assert_allclose([b.coverage,b.pred10],[.771,6.075],atol=.0001)
    r=read('zurich_windows').query("training=='B' and method=='mask' and height=='10m' and W==10").iloc[0]
    assert (r.complete,r.accepted,r.hits,r.misses)==(45,40,4,3)
    assert len(read('summary'))==216 and read('summary').n.sum()==43200
    assert read('stress_counts').query('scenario=="mixture"').lower_above.sum()==400

    f=read('all');m=read('mc');r=read('rare')
    assert len(f)==43200 and len(m)==6255 and len(r)==140
    assert not f.duplicated(['city','od','method','W','eps']).any()
    t=f[f.method=='entry']
    assert t.status.value_counts().to_dict()=={'returned':3256,'not_found':604,'geometry':940}
    assert t.rejected.sum()==2607 and t.entrymiss.sum()==0 and t.mcmiss.sum()==0
    assert (m.k/m.n-m.mc).abs().max()<1e-12
    assert len(m[m.k==0])==1620 and m.holm.min()==1.
    np.testing.assert_allclose(binom.sf(m.k-1,m.n,m.R),m.p,rtol=1e-11)
    assert (r.R<1e-4).sum()==90 and read('geometry').fail.sum()==0
    w=read('windows').query("T==60 and W==25 and ch=='GGAB' and kind=='fitted'")
    assert w.complete.sum()==73 and w.misses.sum()==1
    assert read('real').n.sum()==12419
    for city in ('FT','HK'):
        df=read('routes'+city+'25')
        jobs=selected(city)[:3]+selected(city)[100:103]
        q,_=run(Grid(city,25),jobs)
        z=df[df.od.isin([j[0] for j in jobs])]
        assert q.path.fillna('-').to_list()==z.path.fillna('-').to_list()
        assert q.status.to_list()==z.status.to_list()
    lib=ct.CDLL('./mc.so')
    rng=np.random.default_rng(908)
    v=np.abs(rng.normal(size=(175,255)))*2
    lib.setup(ct.c_void_p(a(v)),175,255)
    for k in [2.,6.,7.,8.,9.]:
        b=np.full(175,k)
        assert lib.count(ct.c_void_p(a(b)),len(b))==sum((v>b[:,None]).any(axis=0))
    print('PASS: tables, event counts, clock, search, binomial tests and measured-window totals.')
if __name__=='__main__':audit()
