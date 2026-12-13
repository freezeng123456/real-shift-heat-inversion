import numpy as np
from scipy.special import expit
from time import perf_counter, process_time
import hashlib
from rule import design

for d,n in [(1e-3,11), (1e-5,20), (1e-6,25), (1e-7,31), (1e-8,37)]:
    t=perf_counter(); c=process_time()
    a=design(d,n)
    t=perf_counter()-t; c=process_time()-c
    s,w=a["s"],a["w"]
    assert len(s)==len(w)==a["counts"]["readings"]<=n and len(s)>0
    assert np.all(np.diff(s)>0) and s[0]>0 and np.isfinite(w).all()
    x=np.r_[0.,np.exp(np.linspace(-40.,40.,100001)),np.inf]
    h=np.max(np.abs(np.exp(-x)-a["a"]-(s/(s+x[:,None]))@w))
    j=hashlib.sha256(np.r_[a['a'],s,w].tobytes()).hexdigest()[:16]
    print('%.2g %2d %2d %.12g %.4g %.2f %.2f %s'%(d,n,len(s),h+d*sum(abs(w)),h,t,c,j),a['counts'],flush=True)
    if d in (1e-3,1e-8):
        b=design(d,n)
        assert np.array_equal(s,b['s']) and np.array_equal(w,b['w']) and a['a']==b['a'] and a['counts']==b['counts']
        print('determinism check passed',flush=True)
