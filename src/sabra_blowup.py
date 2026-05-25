"""
sabra_blowup.py -- STEP 1: reproduce the inviscid Sabra self-similar blowup exponent x ~ 0.281.

Target: Campolina-Simonnet-Thalabard (arXiv:2501.07377, J.Phys.A 2025). The inviscid Sabra shell
model blows up in finite time; the attracting (minimal-exponent) self-similar profile has x ~ 0.281.

Sabra model (lambda=2, g=1 -> c=-lambda^{-1}=-0.5, k_n=lambda^n):
  du_n/dt = i k_n [ lambda u_{n+2} u*_{n+1} - (1+c) u_{n+1} u*_{n-1} - c lambda^{-1} u_{n-1} u_{n-2} ]
Inviscid invariants: E = sum |u_n|^2 ; helicity H = sum (-1)^n k_n |u_n|^2  (anchors).

Blowup lives in the ENSTROPHY Omega = sum k_n^2 |u_n|^2 -> infinity (velocity stays bounded; the
active front moves to n -> infinity). Self-similar ansatz:
  u_n(t) = (t*-t)^{x/(1-x)} U(eta_n),  eta_n = (t*-t)^{1/(1-x)} k_n.
=> Omega ~ (t*-t)^{-2}  (so t* from Omega^{-1/2} linear in t),
   front shell n*(t) ~ [1/((1-x) ln lambda)] * ln(1/(t*-t))  (slope gives x).
"""
import numpy as np
from scipy.integrate import solve_ivp

LAM = 2.0
C = -1.0 / LAM            # c = -lambda^{-g}, g=1


def kk(N): return LAM ** np.arange(N)


def _sL(a, k):  # a[n+k], zero pad at top
    return np.concatenate([a[k:], np.zeros(k, dtype=a.dtype)])
def _sR(a, k):  # a[n-k], zero pad at bottom
    return np.concatenate([np.zeros(k, dtype=a.dtype), a[:-k]])


def rhs(t, y, N, kn, nu):
    u = y.view(np.complex128)
    t1 = LAM * _sL(u, 2) * np.conj(_sL(u, 1))            # u_{n+2} u*_{n+1}
    t2 = (1.0 + C) * _sL(u, 1) * np.conj(_sR(u, 1))      # u_{n+1} u*_{n-1}
    t3 = (C / LAM) * _sR(u, 1) * _sR(u, 2)               # u_{n-1} u_{n-2}
    du = 1j * kn * (t1 - t2 - t3) - nu * kn ** 2 * u
    return du.view(np.float64)


def energy(u): return np.sum(np.abs(u) ** 2)
def helicity(u, kn): return np.sum(((-1.0) ** np.arange(len(u))) * kn * np.abs(u) ** 2)
def enstrophy(u, kn): return np.sum(kn ** 2 * np.abs(u) ** 2)


def make_ic(N, amp=1.0, seed=1):
    rng = np.random.RandomState(seed)
    prof = np.exp(-(np.arange(N) - 2.0) ** 2 / 2.0) * amp
    return (prof * np.exp(1j * 2 * np.pi * rng.rand(N))).astype(np.complex128)


def run(N=36, nu=0.0, amp=1.0, seed=1, t_end=0.5, blow=1e14, rtol=1e-11, atol=1e-14, npts=6000):
    kn = kk(N)
    u0 = make_ic(N, amp, seed)
    y0 = u0.view(np.float64).copy()
    E0, H0 = energy(u0), helicity(u0, kn)

    def ev(t, y):
        u = y.view(np.complex128)
        return blow - enstrophy(u, kn)
    ev.terminal = True; ev.direction = -1
    sol = solve_ivp(lambda t, y: rhs(t, y, N, kn, nu), [0, t_end], y0, method="LSODA",
                    rtol=rtol, atol=atol, events=ev, dense_output=False,
                    t_eval=np.linspace(0, t_end, npts))
    blew = len(sol.t_events[0]) > 0
    nt = sol.y.shape[1]
    U = sol.y.T.copy().view(np.complex128)              # (nt, N)
    t = sol.t
    Om = np.sum(kn ** 2 * np.abs(U) ** 2, axis=1)
    Es = np.sum(np.abs(U) ** 2, axis=1)
    sgn = (-1.0) ** np.arange(N)
    Hs = np.sum(sgn * kn * np.abs(U) ** 2, axis=1)
    ens = kn ** 2 * np.abs(U) ** 2                       # (nt,N) enstrophy spectrum
    cent = (ens @ np.arange(N)) / (ens.sum(axis=1) + 1e-300)   # smooth front (enstrophy centroid)
    umax = np.max(np.abs(U), axis=1)                     # peak amplitude
    print("--- Sabra inviscid N=%d seed=%d ---" % (N, seed), flush=True)
    print("  blew=%s  t_final=%.6f  Omega_final=%.3e  <n>_final=%.2f" % (blew, t[-1], Om[-1], cent[-1]), flush=True)
    if nu == 0:
        print("  ANCHOR E: max|dE/E0|=%.2e | H: max|dH/H0|=%.2e" %
              (np.max(np.abs(Es - E0)) / abs(E0), np.max(np.abs(Hs - H0)) / (abs(H0) + 1e-30)), flush=True)
    # --- t* from Omega^{-1/2} ~ (t*-t) linear on the window closest to blowup ---
    late = Om > 1e-2 * Om.max()
    tl = t[late]; Oml = Om[late]; centl = cent[late]; uml = umax[late]
    w = tl > tl[0] + 0.7 * (tl[-1] - tl[0])
    A = np.vstack([tl[w], np.ones(w.sum())]).T
    (m, b), *_ = np.linalg.lstsq(A, Oml[w] ** -0.5, rcond=None)
    tstar = -b / m
    dt_ = tstar - tl
    fitw = (dt_ > 0)
    fitw &= dt_ < 0.5 * dt_[fitw].max() if fitw.any() else fitw   # asymptotic window near t*
    X = -np.log(dt_[fitw])
    # via 1: front speed  <n> ~ slope*(-ln(t*-t)), slope=1/((1-x)lnLAM) => x=1-1/(slope lnLAM)
    A1 = np.vstack([X, np.ones(fitw.sum())]).T
    (s1, _), *_ = np.linalg.lstsq(A1, centl[fitw], rcond=None)
    x_front = 1.0 - 1.0 / (s1 * np.log(LAM))
    # via 2: amplitude  ln(umax) ~ (x/(1-x))*ln(t*-t)  => slope p=x/(1-x) => x=p/(1+p)
    (s2, _), *_ = np.linalg.lstsq(np.vstack([np.log(dt_[fitw]), np.ones(fitw.sum())]).T, np.log(uml[fitw]), rcond=None)
    x_amp = s2 / (1.0 + s2)
    print("  t*=%.6f | x(front)=%.4f  x(amplitude)=%.4f   [target x~0.281]" % (tstar, x_front, x_amp), flush=True)
    return dict(t=t, Om=Om, cent=cent, tstar=tstar, x_front=x_front, x_amp=x_amp, U=U, kn=kn, blew=blew)


if __name__ == "__main__":
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 36
    print("=== STEP 1: Sabra inviscid blowup, reproduce x~0.281 ===", flush=True)
    for sd in (1, 2, 3):
        run(N=N, seed=sd)
        print("", flush=True)
