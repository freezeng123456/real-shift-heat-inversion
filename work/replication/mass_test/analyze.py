import sys,json,math,statistics
sys.path.insert(0,'..')
from product_audit import attained
data=sorted(json.load(open('raw/summary.json')),key=lambda r:r['id'])
checks=[]
for row in data:
 d=row['d'];tag=row['id']
 assert 'fail' not in row
 a=[json.loads(l) for l in open('raw/'+tag+'.jsonl')]
 s=[r for r in a if r['stage']=='setup'][0]
 assert len(set(s['rule']['s']))==row['reads'] and row['same'] and row['checked']
 lower=next(r['lower'] for r in data if r['d']==d and r['method']=='product')
 if row['method']=='product':
    checks.append(attained(s['extra']['z'],d,lower))
 x=row['setup']
 print(tag, row['reads'], 'cap',row['cap'],'risk %.10g LB %.10g gap %.7g price %.7g'%(row['upper'],lower,row['upper']/lower-1,row['price']))
 print('start design+coldcert, warm wall/cpu,cert wall/cpu,pred us wall/cpu, MiB rss + KiB py',*[round(v,4) for v in (row['first']['wall']+row['first_cert']['wall'],x['design']['wall'],x['design']['cpu'],x['check']['wall'],x['check']['cpu'],1e6*row['prediction']['wall'],1e6*row['prediction']['cpu'],row['rss']/2**20,row['memory']['python_peak']/1024)])
 print('errors', *['%.4g'%v for v in row['errors'].values()], 'dot %.3g'%row['dot'], 'shifts %.4g %.4g'% (row['min_shift'],row['max_shift']))
 print(row['counts'] if row['method']!='classical' else '')
json.dump(checks,open('finite_lower.json','w'),indent=1)
print('imports',min(r['imports']['wall'] for r in data),max(r['imports']['wall'] for r in data))
