import math
from safe import prepare,predict,enclose,lower_bound
assert .303632<enclose(0,[1.],iter([1.]),.1)['lo']<.303633
q=enclose(0,[1.,1.],[1.,-1.],.1)
assert q['lo']<=1<=q['hi']<1+1e-9 and q['noise']==0
for bad in [[],[1.,1.],[1.,math.inf],[1.,math.nan]]:
    try:lower_bound(bad,1e-4)
    except ValueError:pass
    else:raise AssertionError
recipe=prepare(1e-5)
for r in [0.,1e-8,1.,5.,1000.]:
    values=[s/(s+r) for s in recipe['rule']['s']]
    out=predict(recipe,values)
    assert out['lo']<=math.exp(-r)<=out['hi']
print('ok',recipe['lower'],recipe['certificate']['hi'])
