import time,planner as p,numpy as np,sys
import crosscheck_q2 as c
from pathlib import Path
for dt in [.2,1.]:
    p.DT=dt;p._RHO=None
    t=time.perf_counter();b,T=p._build_q2u()
    print('table',dt,T.shape,time.perf_counter()-t,flush=True)
    f=Path(f'data/T{dt}.npy')
    if f.exists():np.testing.assert_allclose(np.load(f),T,rtol=1e-11,atol=1e-250)
    np.save(f,T)
    c.main()
    Path('results/crosscheck_q2.csv').replace('results/check'+('1' if dt==1 else '02')+'.csv')
