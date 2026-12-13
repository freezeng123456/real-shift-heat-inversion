import numpy as np, scipy.optimize as so,scipy.special as sf
from time import perf_counter

def gridlp(d, U=np.arange(-13,12,.1), V=np.r_[-np.inf,np.arange(-17,18,.05),np.inf],k=1):
 t=perf_counter()
 F=np.exp(-np.exp(V))
 A=sf.expit(U[None,:]-V[:,None])
 X=np.c_[np.ones(len(V)),A,-A]
 c=np.r_[0,d*np.ones(len(U)*2),1]
 B=np.c_[np.r_[X,-X],-np.ones(len(V)*2)]
 sol=so.linprog(c*k, A_ub=B,b_ub=np.r_[F,-F],bounds=[(None,None)]+[(0,None)]*(len(c)-1),method='highs-ds', options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10,'ipm_optimality_tolerance':1e-11,'time_limit':7})
 tt=perf_counter()-t
 print('time',tt,sol.message,sol.nit)
 if not sol.success: return
 a=sol.x[0];w=sol.x[1:len(U)+1]-sol.x[len(U)+1:-1]
 nz=np.flatnonzero(abs(w)>1e-8)
 print(d,sol.fun/k,a,sol.x[-1],len(nz),np.abs(w).sum())
 print(list(zip(np.round(U[nz],3),np.round(w[nz],6))))
 zz=-sol.ineqlin.marginals/k
 z=zz[:len(V)]-zz[len(V):]
 nz=np.flatnonzero(abs(z)>1e-8)
 print(list(zip(np.round(V[nz],3),np.round(z[nz],7))))
 return sol,U,V
if __name__=='__main__':
 for d in (1e-3,1e-5,1e-7,1e-8):
  gridlp(d,k=100)
