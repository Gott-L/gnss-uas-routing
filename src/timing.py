from routes import *
import inspect
def timeit():
    # Strip reuse across price probes and across policies for timing.
    src=inspect.getsource(run)
    src=src.replace("if key not in solutions:","if True:").replace("if pid not in cache:","if True:")
    src=src.replace("d.update(calls=calls,rejected=bad)","d.update(calls=calls,rejected=bad,ms=1000*(time.perf_counter()-begin))")
    src=src.replace("begin=time.perf_counter();r=sh","begin=time.perf_counter();r=sh if m.startswith('pen') else probe('pen',0)")
    src=src.replace('else EPS','else EPS').replace('in EPS if not short else [.01]','in [.01]')
    src=src.replace("if m!='adapt' and k==0", "if limit and (time.perf_counter()-begin)*1e3>=limit:break\n                            if m!='adapt' and k==0")
    ctx=dict(globals());exec(src,ctx);out=[]
    for city in ['FT','HK']:
        jobs=selected(city);tic=time.perf_counter();g=Grid(city,25);prep=(time.perf_counter()-tic)*1000
        for limit in (0,10):
            ctx['limit']=limit
            f,_=ctx['run'](g,jobs)
            f['prep']=prep;f['limit']=limit;out.append(f)
    pd.concat(out).to_csv('results/timing.csv',index=False)
if __name__=='__main__':timeit()
