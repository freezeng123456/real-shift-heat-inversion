from investigate import *

def lp(d,U,V,k=1,dbg=False):
 t=perf_counter()
 F=np.exp(-np.exp(V))
 A=sf.expit(U[None,:]-V[:,None])
 X=np.c_[np.ones(len(V)),A,-A]
 c=np.r_[0,d*np.ones(len(U)*2),1]
 B=np.c_[np.r_[X,-X],-np.ones(len(V)*2)]
 sol=so.linprog(c*k, A_ub=B,b_ub=np.r_[F,-F],bounds=[(None,None)]+[(0,None)]*(len(c)-1),method='highs-ds', options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'ipm_optimality_tolerance':1e-11,'time_limit':1})
 tt=perf_counter()-t
 if not sol.success:
  print('time',tt,sol.message,sol.nit)
  return
 a=sol.x[0];w=sol.x[1:len(U)+1]-sol.x[len(U)+1:-1]
 zz=sol.ineqlin.marginals/k
 z=zz[:len(V)]-zz[len(V):]
 iw=np.flatnonzero(abs(w)>1e-11);iz=np.flatnonzero(abs(z)>1e-11)
 return U[iw],w[iw],V[iz],z[iz],a,sol.x[-1]

def extrema(U,w,a,V,z,T):
 # Return true Primal maxima and dual maxima on T
 t=np.linspace(T[0]-10,T[-1]+10,3001)
 t=np.unique(np.r_[t,T,-np.inf,np.inf])
 p0=np.exp(-np.exp(t))-a-sf.expit(U[None,:]-t[:,None])@w
 q0=sf.expit(np.nan_to_num(t[:,None])-V[None,:])@z
 def maxi(t,p,dual=False):
  ii=np.where((np.abs(p[1:-1])>=np.abs(p[:-2])) & (np.abs(p[1:-1])>=np.abs(p[2:])))[0]+1
  if dual: ii=ii[(t[ii]>T[0])&(t[ii]<T[1])]
  h=t[ii].copy()
  for j in range(5):
   if dual:
    E=sf.expit(h[:,None]-V[None,:])
    Ep=E*(1-E)
    g=Ep@z
    gp=(Ep*(1-2*E))@z
   else:
    E=sf.expit(U[None,:]-h[:,None])
    Ep=E*(1-E)
    g=Ep@w-np.exp(h-np.exp(h))
    gp=-(Ep*(1-2*E))@w-np.exp(h-np.exp(h))*(1-np.exp(h))
   h-=np.clip(g/np.where(gp==0,1,gp),-.05,.05)
  if dual:
   h=np.unique(np.clip(np.r_[T[0],h,T[1]],T[0],T[1]))
   return h,sf.expit(h[:,None]-V[None,:])@z
  else:
   h=np.unique(np.r_[-np.inf,h,np.inf])
   return h,np.exp(-np.exp(h))-a-sf.expit(U[None,:]-h[:,None])@w
 return maxi(t,p0),maxi(t,q0,True)

def merge(U,w,dist=.33):
 idx=np.flatnonzero((np.sign(w[1:])!=np.sign(w[:-1])) | (np.diff(U)>dist))+1
 b=np.split(np.arange(len(U)),idx)
 U=np.array([np.average(U[x],weights=w[x]) if len(x)>1 else U[x[0]] for x in b])
 return U,np.array([np.sum(w[x]) for x in b])
def exchange(d,n,L=-9,R=12,rounds=12,dbg=1):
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
  um,wm=merge(u,w)
  if dbg: print('iter',it,len(U),len(V),'kkt',len(u),len(v),len(um),'lb',e+d*W,'ub',obj,'p',E/e,'q',D/d,'time',round(perf_counter()-t,3))
  if dbg>1:
   print('u',np.round(u,5),'v',np.round(v,5))
  V=np.unique(np.r_[vp,v])
  U=np.unique(np.r_[np.round(up,8),np.round(u,8)])
 return (u,w,v,z,a,e),best
if __name__=='__main__':
 for d,n in [(1e-3,11),(1e-5,20),(1e-8,37)]:
  sol,b=exchange(d,n)
  print('best',b,'u',np.round(sol[0],6),'v',np.round(sol[2],6))
