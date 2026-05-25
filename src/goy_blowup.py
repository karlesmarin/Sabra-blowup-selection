"""GOY shell model inviscid blowup — test the dichotomy on a 3rd system (real-pulse class -> expect order=N-1)."""
import numpy as np
from scipy.integrate import solve_ivp
LAM=2.0; EPS=0.5   # 3D GOY
def kk(N): return LAM**np.arange(N)
def _sL(a,k): return np.concatenate([a[k:], np.zeros(k,dtype=a.dtype)])
def _sR(a,k): return np.concatenate([np.zeros(k,dtype=a.dtype), a[:-k]])
def rhs(t,y,N,kn):
    u=y.view(np.complex128)
    t1=np.conj(_sL(u,1))*np.conj(_sL(u,2))                 # u*_{n+1} u*_{n+2}
    t2=(EPS/LAM)*np.conj(_sR(u,1))*np.conj(_sL(u,1))       # u*_{n-1} u*_{n+1}
    t3=((1-EPS)/LAM**2)*np.conj(_sR(u,1))*np.conj(_sR(u,2))# u*_{n-1} u*_{n-2}
    return (1j*kn*(t1-t2-t3)).view(np.float64)
def run(N=40,seed=1,t_end=0.5,blow=1e12,npts=4000):
    kn=kk(N); rng=np.random.RandomState(seed)
    prof=np.exp(-(np.arange(N)-2.0)**2/2.0)
    u0=(prof*np.exp(1j*2*np.pi*rng.rand(N))).astype(np.complex128)
    E0=np.sum(np.abs(u0)**2); sgn=(-1.0)**np.arange(N); H0=np.sum(sgn*kn*np.abs(u0)**2)
    def ev(t,y): return blow-np.sum(kn**2*np.abs(y.view(np.complex128))**2)
    ev.terminal=True; ev.direction=-1
    sol=solve_ivp(lambda t,y:rhs(t,y,N,kn),[0,t_end],u0.view(np.float64).copy(),method="LSODA",
                  rtol=1e-10,atol=1e-13,events=ev,t_eval=np.linspace(0,t_end,npts))
    U=sol.y.T.copy().view(np.complex128); t=sol.t
    Om=np.sum(kn**2*np.abs(U)**2,axis=1); Es=np.sum(np.abs(U)**2,axis=1); Hs=np.sum(sgn*kn*np.abs(U)**2,axis=1)
    ens=kn**2*np.abs(U)**2; cent=(ens@np.arange(N))/(ens.sum(axis=1)+1e-300)
    blew=len(sol.t_events[0])>0
    dE=np.max(np.abs(Es-E0))/abs(E0); dH=np.max(np.abs(Hs-H0))/(abs(H0)+1e-30)
    late=Om>1e-2*Om.max(); tl=t[late]; Oml=Om[late]; centl=cent[late]
    (m,b),*_=np.linalg.lstsq(np.vstack([tl,np.ones(len(tl))]).T,Oml**-0.5,rcond=None); tstar=-b/m
    dt_=tstar-tl; w=dt_>0; w&=dt_<0.5*dt_[w].max()
    X=-np.log(dt_[w]); (s1,_),*_=np.linalg.lstsq(np.vstack([X,np.ones(w.sum())]).T,centl[w],rcond=None)
    x=1.0-1.0/(s1*np.log(LAM))
    print("  seed=%d blew=%s t*=%.5f x(front)=%.4f | dE/E=%.1e dH/H=%.1e"%(seed,blew,tstar,x,dE,dH))
    return x,blew
print("=== GOY inviscid blowup (eps=1/2, lam=2) — dichotomy test ===")
xs=[run(seed=s)[0] for s in (1,2,3)]
print("  x(GOY) ~ %.4f  [Sabra x_1=0.281; same real-pulse class predicted]"%np.nanmedian(xs))
