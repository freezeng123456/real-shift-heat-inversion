from polish import *
def dedup(U,w):
 idx=np.flatnonzero((np.sign(w[1:])!=np.sign(w[:-1])))+1
 b=np.split(np.arange(len(U)),idx)
 U=np.array([np.average(np.where(np.isfinite(U[x]),U[x],np.sign(U[x])*30),weights=w[x]) if len(x)>1 else U[x[0]] for x in b])
 return U,np.array([np.sum(w[x]) for x in b])

def assess(s,d):
 if s is None: return np.nan,np.nan,np.nan
 u,w,v,z,a,e=s
 (vp,yp),(up,xp)=extrema(u,w,a,v,z,[-30,30])
 ratio=np.max(np.abs(yp))/e
 dratio=np.max(np.abs(xp))/d
 obj=np.max(np.abs(yp))+d*np.sum(np.abs(w))
 return obj,ratio,dratio

def trim(sol,n,d,parity=0,tweak=.0,dbg=False):
 u,w,v,z,a,e=sol
 u,w=dedup(u,w)
 v,z=dedup(v,z)
 if n>len(u): return None
 i=np.argmax(np.convolve(abs(w), np.ones(n),mode='valid'))+parity
 if i<0 or i+n>len(u): return None
 u,w=u[i:i+n],w[i:i+n]
 j=np.argmin(np.abs(v-u[0])+20*(np.sign(w[0])!=np.sign(z)))
 j=min(j,len(v)-n-1)
 if j<0: return None
 v,z=v[j:j+n+1],z[j:j+n+1]
 if np.sign(z[0])!=np.sign(w[0]): return None
 if not np.all(np.isfinite(v)): return None
 for ix in [0,-1]:
  shift=u[ix]-v[ix]
  v[ix]=v[ix]+np.sign(ix+.5)*(-tweak)
  u[ix]=u[ix]+np.sign(ix+.5)*(.1*tweak)
 v=np.r_[-np.inf,v,np.inf];z=np.r_[-z[0]/5,z,-z[-1]/5]
 sol2=u,w,v,z,a,e
 ok,s,N=polish(sol2,d,dbg)
 if not ok: return None
 return s
if __name__=='__main__':
 for d,n in [(1e-5,17),(1e-6,25),(1e-7,31),(1e-8,37)]:
  r=min(-np.log(d)+1,16)
  t=perf_counter()
  sol,b=exchange(d,n,-r,r+3,rounds=7,dbg=0)
  print('time',round(perf_counter()-t,2))
  u,w,v,z,a,e=sol
  u,w=dedup(u,w);v,z=dedup(v,z)
  print(d,'size',len(u),len(v),np.round(u[[0,1,-2,-1]],3),np.round(v[[0,1,-2,-1]],3))
  for m in range(n,n-4,-1):
   stat=[]
   for p in [0,-1,1]:
    for tw in [0,1,1.5]:
     s=trim(sol,m,d,p,tw)
     if s is not None:
      obj,ratio,dratio=assess(s,d)
      stat.append((p,tw,obj,ratio))
      break
   print('trim',m,stat)
