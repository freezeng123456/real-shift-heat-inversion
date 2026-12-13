from testkkt import *
def domain(d,n,L,R,rounds=14):
 U=np.linspace(L,R,int((R-L)/.266)+1)
 V=np.r_[-np.inf,np.linspace(L-3,R+3,int((R-L+6)/.127)+1),np.inf]
 scale=max(1,min(100,1.e-5/d))
 best=np.inf
 t=perf_counter()
 for it in range(rounds):
  sol=lp(d,U,V,scale)
  if sol is None: break
  u,w,v,z,a,e=sol
  (vp,yp),(up,xp)=extrema(u,w,a,v,z,[L,R])
  E=np.max(abs(yp)); D=np.max(abs(xp))
  W=np.sum(abs(w));obj=E+d*W
  if len(u)<=n and best>obj: best=obj
  um,wm=dedup(u,w);vm,zm=dedup(v,z)
  if it>=3:
   s1=(um,wm,vm,zm,a,e)
   ok,s,N=polish(s1,d)
   choices=[]
   if ok:
    obj,ratio,dratio=assess(s,d)
    if ratio <1.000001 and obj<best and len(um)<=n: best=obj
    choices.append((len(um),round(ratio,3),obj))
   if it>=6 and len(um)>=n:
    for m in range(n,n-2,-1):
     ss=trim(s1,m,d,0,0.)
     if ss is not None:
      obj,ratio,dratio=assess(ss,d)
      if ratio<1.000001 and obj<best: best=obj
      choices.append((m,round(ratio,3),obj))
   print(it,len(um),len(vm),choices)
  V=np.unique(np.r_[vp,v])
  U=np.unique(np.r_[np.round(up,8),np.round(u,8)])
 print('domain',L,R,'time',round(perf_counter()-t,2),'best',best)
if __name__=='__main__':
 for L,R in [(-10,13),(-10.5,13),(-10.35,13.65),(-10,14)]:
  domain(1e-8,37,L,R)
