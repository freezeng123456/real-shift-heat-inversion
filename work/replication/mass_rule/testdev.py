from design import design
from verify import verify
from time import perf_counter
import json
results=[]
for d in [1e-3,1e-5,1e-8]:
    start=perf_counter()
    q=design(d)
    mid=perf_counter()
    cert=verify(q,d)
    end=perf_counter()
    print('d,cap,count,LB,UB,gap,design,cert',d,q['n'],len(q['s']),cert['lower'],cert['risk_hi'],cert['risk_hi']/cert['lower']-1,mid-start,end-mid,flush=True)
    results.append(dict(rule=q,cert=cert))
    json.dump(results,open('pretest.json','w'),allow_nan=False,default=lambda x:x.tolist())
