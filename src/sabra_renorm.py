"""
STEP 2b: Dombre-Gilson RENORMALIZED Sabra dynamics (the RG formulation).
From Campolina-Simonnet-Thalabard 2501.07377 Eq.3 (read verbatim):

  s = -log(t*-t)  (log time) ;  w_n = i k_n u_n e^{-s}  (rescaled vorticity-like var)
  dw_n/ds = -w_n - [ lambda^{-2} w_{n+2} w*_{n+1} - (1+c) w_{n+1} w*_{n-1} + c lambda^2 w_{n-1} w_{n-2} ]

Self-similar blowups = fixed-point ATTRACTORS = travelling waves of constant shape moving in n.
Front speed in s gives x:  eta_n = lambda^n e^{-s/(1-x)} fixed => n_front = s/((1-x)ln lambda)+const,
so  dn_front/ds = 1/((1-x) ln lambda)  =>  x = 1 - 1/(speed * ln lambda).
The stable (N=1) profile is the attractor of THIS system; linearising its RHS around the fixed
point (co-moving frame) gives the stability spectrum (step 3, the RG relevant/irrelevant eigenvalues).
"""
import numpy as np
from scipy.integrate import solve_ivp

LAM = 2.0
C = -1.0 / LAM


def _sL(a, k): return np.concatenate([a[k:], np.zeros(k, dtype=a.dtype)])
def _sR(a, k): return np.concatenate([np.zeros(k, dtype=a.dtype), a[:-k]])


def rhs(s, y, N):
    w = y.view(np.complex128)
    nl = (LAM ** -2) * _sL(w, 2) * np.conj(_sL(w, 1)) \
         - (1.0 + C) * _sL(w, 1) * np.conj(_sR(w, 1)) \
         + (C * LAM ** 2) * _sR(w, 1) * _sR(w, 2)
    dw = -w - nl
    return dw.view(np.float64)


def front_centroid(w):
    e = np.abs(w) ** 2
    return np.sum(np.arange(len(w)) * e) / (np.sum(e) + 1e-300)


def run(N=80, s_end=30.0, seed=1, amp=0.5, npts=3000):
    rng = np.random.RandomState(seed)
    prof = np.exp(-(np.arange(N) - 3.0) ** 2 / 2.0) * amp
    w0 = (prof * np.exp(1j * 2 * np.pi * rng.rand(N))).astype(np.complex128)
    y0 = w0.view(np.float64).copy()
    # stop if front nears the top shell (out of resolution)
    def ev(s, y):
        return (N - 6) - front_centroid(y.view(np.complex128))
    ev.terminal = True; ev.direction = -1
    sol = solve_ivp(lambda s, y: rhs(s, y, N), [0, s_end], y0, method="RK45",
                    rtol=1e-9, atol=1e-12, events=ev, t_eval=np.linspace(0, s_end, npts))
    S = sol.t
    W = sol.y.T.copy().view(np.complex128)
    cent = np.array([front_centroid(W[i]) for i in range(len(S))])
    norm = np.array([np.sqrt(np.sum(np.abs(W[i]) ** 2)) for i in range(len(S))])
    # front speed on the established travelling-wave window (after transient, before top)
    half = len(S) // 2
    A = np.vstack([S[half:], np.ones(len(S) - half)]).T
    (speed, b), *_ = np.linalg.lstsq(A, cent[half:], rcond=None)
    R2 = 1 - np.sum((cent[half:] - A @ [speed, b]) ** 2) / np.sum((cent[half:] - cent[half:].mean()) ** 2 + 1e-30)
    x_est = 1.0 - 1.0 / (speed * np.log(LAM))
    # profile shape: co-moving, snap last few times to integer front, overlay
    print("--- Dombre-Gilson renorm  N=%d seed=%d amp=%.1f s_final=%.2f ---" % (N, seed, amp, sol.t[-1]), flush=True)
    print("  front centroid: %.2f -> %.2f | norm: %.3e -> %.3e (steady=>traveling wave)" %
          (cent[0], cent[-1], norm[0], norm[-1]), flush=True)
    print("  front speed dn/ds=%.4f (R2=%.4f) -> x = %.4f   [target x~0.281]" % (speed, R2, x_est), flush=True)
    return dict(S=S, W=W, cent=cent, norm=norm, speed=speed, x=x_est)


if __name__ == "__main__":
    print("=== STEP 2b: Dombre-Gilson renormalized Sabra (RG fixed-point / traveling wave) ===", flush=True)
    for sd in (1, 2, 3):
        run(seed=sd)
        print("", flush=True)
