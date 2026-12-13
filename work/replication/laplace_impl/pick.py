"""Real-shift inverse Laplace via increasing Pick cones, prototype.
Finite arithmetic indicators are diagnostics, not rigorous error bars.
"""
import math,sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
import mpmath as mp
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
import clarabel
from refine import order_polynomial

def _proj(C,h,counts):
    n=len(h)
    j,i=np.tril_indices(n)
    rows=np.arange(i.size)
    L=np.zeros((i.size,n))
    factor=np.where(i==j,1.,math.sqrt(2))
    L[rows,i]=factor*C[i,j]
    L[rows,j]+=factor*C[j,i]
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    settings.max_iter=120
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-12
    settings.tol_ktratio=1e-10
    qp=clarabel.DefaultSolver(sparse.eye(n,format='csc'),-h,sparse.csc_matrix(-L),np.zeros(i.size),[clarabel.PSDTriangleConeT(n)],settings)
    sol=qp.solve()
    counts['qp']+=1
    counts['qp_steps']+=int(sol.iterations)
    if str(sol.status) not in ('Solved','AlmostSolved','InsufficientProgress'):raise ArithmeticError(str(sol.status))
    p=np.array(sol.x)
    Z=np.zeros((n,n)); Z[i,j]=sol.z/factor; Z[j,i]=Z[i,j]
    # Refine the cone KKT equations by symmetric complementarity.
    basis=np.zeros((len(i),n,n))
    basis[rows,i,j]=basis[rows,j,i]=1./factor
    def state(z):
        u=h+2*(C*z).sum(axis=1)
        M=_mat(C,u)
        F=M@z+z@M
        return u,M,F
    u,M,F=state(Z)
    err=np.linalg.norm(F)
    for _ in range(8):
        counts['kkt']+=1
        du=2*(C*basis).sum(axis=2)
        R=C*du[:,:,None]; dM=R+R.transpose(0,2,1)
        J=dM@Z+M@basis
        J+=J.transpose(0,2,1).copy()
        step=np.linalg.lstsq((J[:,i,j]*factor).T,-F[i,j]*factor,rcond=1e-13)[0]
        trial=Z+(step[:,None,None]*basis).sum(axis=0)
        V,G,D=state(trial)
        if np.linalg.norm(D)>=err:break
        Z,u,M,F,err=trial,V,G,D,np.linalg.norm(D)
        counts['eigh']+=2
        if min(np.linalg.eigvalsh(M)[0],np.linalg.eigvalsh(Z)[0])>=-5e-12:p=u
        if err<1e-16:break
    return p,str(sol.status)

def _mp_positive(z,h):
    n=len(h)
    L=[]
    for i in range(n):
        row=[]
        for j in range(i):
            s=(h[i]*z[j]+h[j]*z[i])/(z[i]+z[j])
            s-=sum(row[k]*L[j][k] for k in range(j))
            row.append(s/L[j][j])
        d=h[i]-sum(x*x for x in row)
        if d<=0:return False
        L.append(row+[mp.sqrt(d)])
    return True

def _flag_mp(s,h):
    with mp.workdps(54):
        return _mp_positive([mp.sqrt(float(v)) for v in s],list(map(mp.mpf,h)))

def _coords(logs,a):
    return (1-np.tanh(a*logs))/2

def _mat(C,h):
    X=C*h[:,None]
    return X+X.T

def _response(w,z,h,U):
    # Analytic continuation from a real null space, at w=s**(a/2).
    R=1/(w[:,None]+z)
    D=(R*z)@U
    N=(R*h)@U
    norm=np.sum(np.abs(D)**2,axis=1)
    ratio=-w*np.sum(D.conj()*N,axis=1)/norm
    scale=np.linalg.norm(abs(R)*z,axis=1)/np.sqrt(norm)
    return ratio,scale

def _invert(a,s,h,t,U,counts):
    # Parabolic contour for H(z)/z. h=1/12, J=78 as in the scalar tests.
    v=1+1j*np.arange(79)/12
    W=np.exp(v*v)/(12*np.pi*v)
    W[1:]*=2
    z=np.exp(a*np.log(s)/2)
    w=np.exp(a*(np.log(v)[None,:]-np.log(t)[:,None]/2))
    H,cond=_response(w.ravel(),z,h,U)
    y=(H.reshape(len(t),-1)@W).real
    counts['nodes']+=w.size
    recon,sc=_response(z,z,h,U)
    counts['checks']+=len(z)
    return y,float(np.max(cond.reshape(len(t),-1)[:,:49])),float(np.max(abs(recon-h)))

def _poly_invert(a,s,t,coefs,counts):
    v=1+1j*np.arange(79)/12
    W=np.exp(v*v)/(12*np.pi*v)
    W[1:]*=2
    w=np.exp(a*(np.log(v)[None,:]-np.log(t)[:,None]/2))
    def calc(w):
        P,Q=coefs
        return w*np.polynomial.polynomial.polyval(w,P)/np.polynomial.polynomial.polyval(w,Q)
    counts['nodes']+=w.size
    counts['checks']+=len(s)
    return (calc(w)@W).real,calc(s**(a/2))

def predict(y,s,t,k):
    before=perf_counter()
    y,s,t=map(lambda x:np.asarray(x,dtype=float),(y,s,t))
    n=len(y)
    if n!=2*k+1 or y.shape!=s.shape or min(s)<=0 or min(t)<=0 or not np.all(np.diff(s)>0):raise ValueError
    counts=dict(qp=0,qp_steps=0,eigh=0,bisections=0,mp=0,mp_ldl=0,mp_solve=0,kkt=0,nodes=0,checks=0)
    scale=max(abs(y))
    if scale==0 or np.ptp(y)==0:
        return dict(value=np.full(t.shape,max(0.,y[0])),a=None,counts=counts,branch='constant')
    h=y/scale
    diff=(np.log(s)[:,None]-np.log(s)[None,:])*.25
    C=_coords(diff,1.)
    G=_mat(C,h)
    init=perf_counter()-before
    clock=perf_counter()
    E=np.linalg.eigvalsh(G)
    counts['eigh']+=1
    bound=48*np.finfo(float).eps*n
    inside=E[0]>0
    if abs(E[0])<bound:
        counts['mp_ldl']+=1
        inside=_flag_mp(s,y)
    qp='none'
    if inside:
        p=h
        branch='interior'
    elif E[0]>=-bound:
        p=h
        branch='boundary'
    else:
        p,qp=_proj(C,h,counts)
        branch='projected'
        # A slack projection may still be strictly inside the cone.
        # In this case invert the actual projected readings, at their own order.
        counts['eigh']+=1
        if np.linalg.eigvalsh(_mat(C,p))[0]>bound:
            inside=True
            y=scale*p
            branch='projected_interior'
    projection=perf_counter()-clock
    clock=perf_counter()
    if inside:
        lo,hi=0.,1.
        for j in range(48):
            a=(lo+hi)/2
            C=_coords(diff,a)
            T=_mat(C,p)
            e=np.linalg.eigvalsh(T)
            counts['eigh']+=1
            counts['bisections']+=1
            if e[0]>=0:hi=a
            else:lo=a
        a=hi
        C=_coords(diff,a)
    else:
        a=1.
    E,V=np.linalg.eigh(_mat(C,p))
    counts['eigh']+=1
    U=V[:,:1]
    if inside:
        dC=-2*diff*C*(1-C)
        slope=float(U[:,0]@_mat(dC,p)@U[:,0])
        if slope<1e-7 or E[1]<1e-9 or min(a,1.-a)<1e-9:
            branch='refined'
    else:
        # Include unresolved null directions for the projected boundary.
        U=V[:,E<=max(5e-13,E[0]*20)]
        if U.shape[1]==0:U=V[:,:1]
    locate=perf_counter()-clock
    clock=perf_counter()
    val,condition,repro=_invert(a,s,p,t,U,counts)
    if branch=='refined' or (inside and (condition>5e5 or repro>1.e-10)):
        a,coefs=order_polynomial(s,y,counts)
        val0,recon=_poly_invert(a,s,t,coefs,counts)
        val=val0/scale
        repro=float(np.max(abs(y-recon)))/scale
        branch='refined'
    if qp!='none' and branch=='refined':branch='projected_refined'
    if not np.isfinite(val).all():raise ArithmeticError('nonfinite inversion')
    return dict(value=scale*val,a=a,branch=branch,counts=counts,diagnostics=dict(
        setup_s=init,projection_s=projection,locate_s=locate,inversion_s=perf_counter()-clock,
        projection_error=scale*np.linalg.norm(h-p),projected=scale*p,qp=qp,
        condition=condition,reproduction=scale*repro,nullity=U.shape[1],
        min_eig=E[0],gap=E[1]-E[0]))
