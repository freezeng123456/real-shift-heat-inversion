from exchange import *
def polish(sol,d,dbg=False):
 u,w,v,z,a,e=sol
 u,w=merge(u,w)
 v,z=merge(v,z)
 sig=np.sign(z)
 tau=np.sign(w)
 m,l=len(u),len(v)
 j=np.isfinite(v)
 r=np.flatnonzero(j)
 ur=np.arange(m)
 state=np.r_[w,a,e,z,u,v[r]]
 def jac(y):
  w=y[:m];a,e=y[m:m+2];z=y[m+2:m+2+l];u=y[m+2+l:m+2+l+m];v[r]=y[m+2+l+m:]
  A=sf.expit(u[None,:]-v[:,None])
  Ap=A*(1-A)
  App=Ap*(1-2*A)
  g=np.exp(-np.exp(v))
  gp=-np.exp(v[r])*g[r]
  gpp=gp*(1-np.exp(v[r]))
  Q=np.c_[A,np.ones(l),sig]
  p=g-Q@y[:m+2]; q=Q.T@z-np.r_[tau*d,0,1]
  pp=gp+Ap[r]@w; qp=Ap.T@z
  J=np.zeros((len(y),len(y)))
  b=np.cumsum([0,l,len(r),m+2,m])
  c=np.cumsum([0,m+2,l,m,len(r)])
  J[:l,:m+2]=-Q
  J[:l,c[2]:c[3]]=-Ap*w
  J[r,c[3]+np.arange(len(r))]=pp
  J[b[1]:b[2],:m]=Ap[r]
  J[b[1]:b[2],c[2]:c[3]]=App[r]*w
  J[b[1]:b[2],c[3]:]=np.diag(gpp-App[r]@w)
  J[b[2]:b[3],c[1]:c[2]]=Q.T
  J[b[2]+ur,c[2]+ur]=qp
  J[b[2]:b[2]+m,c[3]:]=-Ap[r].T*z[r]
  J[b[3]:,c[1]:c[2]]=Ap.T
  J[b[3]:,c[2]:c[3]]=np.diag(App.T@z)
  J[b[3]:,c[3]:]=-App[r].T*z[r]
  res=np.r_[p,pp,q,qp]
  N=max(np.abs(res[:b[2]]).max()/abs(e),np.abs(res[b[2]:]).max()/d)
  return res,J,N,(u,w,v.copy(),z,a,e)
 best=1e100
 sy=None
 for i in range(25):
  res,J,N,s=jac(state)
  if dbg: print('pol',i,N,np.sum(np.sign(s[1])!=tau),np.sum(np.sign(s[3])!=sig))
  if best>N and N<1e-3:
   sy=s
   best=N
  if N<1e-8: break
  try: x=np.linalg.solve(J,res)
  except: break
  h=np.max(abs(x[m+2+l:]))
  if h>5: break
  state=state-x*min(1,.3/max(h,1e-9))
 if sy is None: return False,None,best
 return np.all(np.sign(sy[1])==tau) and np.all(np.sign(sy[3])==sig),sy,best

def trial(d,n,L,R,rounds=10):
 sol,b=exchange(d,n,L,R,rounds,dbg=0)
 ok,s,N=polish(sol,d)
 u,w,v,z,a,e=sol
 um=merge(u,w)[0];vm=merge(v,z)[0]
 if s is not None:
  u,w,v,z,a,e=s
  (vp,yp),(up,xp)=extrema(u,w,a,v,z,[-30,30])
  ratio=np.max(np.abs(yp))/e
  dratio=np.max(np.abs(xp))/d
  obj=np.max(np.abs(yp))+d*np.sum(np.abs(w))
 else: obj=ratio=dratio=np.nan
 print('d',d,n,'size',len(um),len(vm),'endpoints',np.isinf(vm[0]),np.isinf(vm[-1]),'ok',ok,'res',round(N,10),'p',round(ratio,8),'q',round(dratio,4),'risk',round(obj,14),'old',round(b,13))
 return sol,s
if __name__=='__main__':
 for d,n in [(1e-3,11),(1e-4,15),(1e-5,20),(1e-6,25),(1e-7,31),(1e-8,37)]:
  for L,R in [(-9,12),(-11,14)]:
   trial(d,n,L,R,9)
