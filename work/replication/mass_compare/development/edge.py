from rule import *
from time import perf_counter
import sys
for dd,n in zip(np.arange(6.,8.001,float(sys.argv[1])),np.rint(np.interp(np.arange(6.,8.001,float(sys.argv[1])),[3,4,5,6,7,8],[11,15,20,25,31,37]))):
 d=10**(-dd)
 t=perf_counter(); sol=design(d,int(n)); t=perf_counter()-t
 u=np.log(sol['s']);w=sol['w'];a=sol['a']
 v=np.r_[-np.inf,np.linspace(-37,37,200001),np.inf]
 err=np.exp(-np.exp(v))-a-expit(u[None,:]-v[:,None])@w
 h=np.max(abs(err))
 E=h+d*np.sum(abs(w))
 print('%5.2f %2d %2d %.11g %.4g %.2f'%(dd,n,len(u),E,h,t),*[sol['counts'][k] for k in ['lp_solves','lp_failures','newton_attempts','newton_iterations']])
