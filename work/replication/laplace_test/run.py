import random,sys,secrets,hashlib,os,json,time,subprocess,statistics,traceback,math
from pathlib import Path
from mpmath import mp
mp.dps=45
base=Path(__file__).resolve().parent
os.chdir(base)
for row in Path('FROZEN.sha256').read_text().splitlines():
    h,p=row.split()
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
Path('raw').mkdir()
def save(name,data):
    Path('raw/'+name+'.json').write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.tolist()))
seed=secrets.randbits(63)
save('seed',dict(seed=seed,python=sys.version))
sys.path[:0]=[str(base.parent/'order_impl'),str(base.parent/'laplace_cases')]
from kernel import Ball
from cases import cases
cs=cases(seed)
save('cases',cs)
B=Ball()
B.ctx.prec=132
A=B.arb
def up(x):return math.nextafter(float(x.upper()),math.inf)
ref=[]
for i,C in enumerate(cs):
    p,c=time.perf_counter(),time.process_time()
    t,s=C['t'],C['s']
    a=float(C['a'])
    m=list(zip(map(float,C['rates']),map(float,C['masses'])))
    readings=[sum(A(w)*q/(q+A(r)) for r,w in m) for q in (A(float(x))**A(a) for x in s)]
    y=[float(z+A(float(e))) for z,e in zip(readings,C['noise'])]
    eps=max(up(abs(v-A(w))) for v,w in zip(readings,y))
    ss,ys=zip(*sorted(zip(s,y)))
    assert len(ss)==2*C['k']+1
    task=dict(t=t,s=ss,k=C['k'],y=ys)
    prep=dict(wall=time.perf_counter()-p,cpu=time.process_time()-c,readings=len(ss),terms=len(m)*len(ss))
    truth=[sum(A(w)*v for (r,w),v in zip(m,col)) for col in zip(*(B.values(a,r,t) for r,w in m))]
    mp_a=mp.mpf(a)
    def lap(z):
        x=z**mp_a
        return sum(w*x/(x+r) for r,w in m)/z
    flags=[]
    for j in [0,len(t)-1]:
        v=mp.invertlaplace(lap,mp.mpf(float(t[j])),method='dehoog')
        flags.append(dict(contained=truth[j].contains(A(mp.nstr(v,43))),diff=float(truth[j]-A(mp.nstr(v,43))),value=mp.nstr(v,43)))
    save('reference_'+str(i),dict(task=task,prep=prep,readings=[str(v) for v in readings],values=[str(v) for v in truth],eps=eps,checks=flags,reference_s=time.perf_counter()-p))
    ref.append((task,truth,eps,all(f['contained'] or abs(f['diff'])<1e-27 for f in flags)))
tasks=[(i,arm) for i in range(len(cs)) for arm in ['pick','margin','grid']]
random.Random(seed).shuffle(tasks)
report=[]
for i,arm in tasks:
    task,truth,eps,ok=ref[i]
    key=str(i)+'_'+arm
    p=time.perf_counter()
    try:
        with open(f'raw/{key}.jsonl','x') as f,open(f'raw/{key}.log','x') as e:
            subprocess.run([sys.executable,'worker.py',arm],input=json.dumps(task),stdout=f,stderr=e,text=True,check=True,timeout=300)
        elapsed=time.perf_counter()-p
        data=[json.loads(s) for s in open(f'raw/{key}.jsonl')]
        assert len(data)==8
        d=data[1]
        def error(d):
            raw=d['fit']['value']
            assert len(raw)==len(truth)
            return [A(float(v))-z for v,z in zip(raw,truth)]
        errs=[max(up(abs(v)) for v in error(r)) for r in data[1:7]]
        med=lambda a:statistics.median(v[a] for v in data[2:7])
        fit=d['fit']
        res=dict(id=key,name=cs[i]['name'],method=arm,error=errs[0],delta=[float(v) for v in error(d)],eps=eps,checked=ok,
            order=fit['a'],branch=fit.get('branch'),diag=fit.get('diagnostics'),variation=max(errs)-min(errs),
            counts=fit['counts'],wall=med('wall'),cpu=med('cpu'),rss=max(v['rss'] for v in data[1:7]),cold=d['wall'],
            imports=data[0],allocation=data[-1]['python_peak'],process_s=elapsed)
    except Exception as exc:res=dict(id=key,fail=str(exc),trace=traceback.format_exc())
    report.append(res)
    save('summary',report)
    print(key,res.get('fail'),res.get('checked'),res.get('error'),flush=True)
