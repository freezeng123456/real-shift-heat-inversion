from pathlib import Path
import sys,json,random,subprocess,time,statistics,secrets,math,traceback,hashlib,os
base=Path(__file__).resolve().parent
os.chdir(base)
for row in Path('FROZEN.sha256').read_text().splitlines():
    h,p=row.split()
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
raw=base/'raw'
raw.mkdir()
def save(k,v):
    (raw/(k+'.json')).write_text(json.dumps(v,indent=2,default=lambda x:x.tolist(),allow_nan=False))
seed=secrets.randbits(58)
save('seed',dict(seed=seed,python=sys.version))
sys.path.insert(0,str(base.parent/'mass_unseen'))
from cases import cases
payload=dict(seed=seed,cases=cases(seed))
save('fields',payload)
tasks=[(i,d,a) for i,d in enumerate([.00075,.000003,.00000002]) for a in ('product','independent','classical')]
random.Random(seed).shuffle(tasks)
rows=[]
for i,d,a in tasks:
    L=math.log(1/d)
    n=math.ceil(2*L*(2*math.log(L)+4)/math.pi**2)-1
    st=time.perf_counter()
    tag=f'{i}_{a}'
    result=dict(id=tag,d=d,method=a,cap=n)
    try:
        with (raw/(tag+'.jsonl')).open('x') as out,(raw/(tag+'.log')).open('x') as err:
            subprocess.run([sys.executable,'worker.py',a,str(d),str(n)],input=json.dumps(payload,default=lambda x:x.tolist()),
                            text=True,stdout=out,stderr=err,check=True,timeout=240)
        trials=[json.loads(v) for v in (raw/(tag+'.jsonl')).read_text().splitlines()]
        pick=lambda k:[v for v in trials if v['stage']==k]
        t=pick('setup')
        e=pick('prediction')
        assert len(t)==6 and len(e)==len(payload['cases'])
        r=t[0]
        q=r['report']
        med=statistics.median
        result.update(reads=len(r['rule']['s']),price=q['price'],upper=q['risk_hi'],lower_rule=q['risk_lo'],
                      max_shift=max(r['rule']['s']),min_shift=min(r['rule']['s']),checked=q['bias']['tolerance_met'],
                      same=all(k['rule']==r['rule'] for k in t),first=r['design'],first_cert=r['check'],imports=pick('imports')[0],
                      memory=pick('memory')[0],counts=r['counts'],rss=max(z['rss'] for z in trials if 'rss' in z),
                      setup={k:{u:med(v[k][u] for v in t[1:]) for u in ('cpu','wall')} for k in ('design','check')},
                      errors={v['name']:v['error'] for v in e},dot=max(v['dot_error'] for v in e),
                      prediction={k:med(tm[k] for v in e for tm in v['times1000'])/1000 for k in ('wall','cpu')},
                      lower=pick('lower')[0]['data']['lower'] if a=='product' else None)
    except Exception as ex:
        result.update(fail=str(ex),trace=traceback.format_exc())
    result['elapsed']=time.perf_counter()-st
    rows.append(result)
    save('summary',rows)
    print(tag,result.get('reads'),result.get('upper'),result.get('lower'),result.get('fail'),flush=True)
