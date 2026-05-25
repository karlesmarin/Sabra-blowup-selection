"""
STEP 2b (correct method): connecting-orbit solver for the Sabra self-similar profile (2501.07377 Eq.9).

Autonomous system in tau=log(eta), W(tau)=e^tau U(e^tau):
  W'(tau) = W + lambda^{-2} W(tau+2L) W(tau+L) - (1+c) W(tau+L) W(tau-L) + c lambda^2 W(tau-L) W(tau-2L)
  L = log(lambda). BC: W -> 0 as tau -> +-infinity.  (real-profile reduction; conjugates -> W)
The blowup profile = a localized connecting orbit. x is READ from the IR tail:
  U ~ eta^{-x} (eta->0) => W ~ e^{(1-x) tau} (tau->-inf) => slope of log|W| vs tau = (1-x).
N-bump family = multi-hump solutions (different initial guesses). N=1 must give x ~ 0.281 (DNS cross-check).

Method: discretize tau on uniform grid, spacing Delta = L/m so shifts +-L,+-2L are exact index shifts
+-m,+-2m. Residual = Eq.9 (centered diff for W'); zero-pad outside grid. Translation invariance handled
by least_squares converging from the initial guess (any shift of the orbit is acceptable).
"""
import numpy as np
from scipy.optimize import least_squares

LAM = 2.0
C = -1.0 / LAM
L = np.log(LAM)


def make_grid(m=6, tau_min=-22.0, tau_max=7.0):
    d = L / m
    tau = np.arange(tau_min, tau_max + 0.5 * d, d)
    return tau, d, m


def shift(W, k):
    """W(tau + k*Delta) with zero-pad; k>0 = advance (tau+), k<0 = retard."""
    out = np.zeros_like(W)
    if k == 0:
        return W.copy()
    if k > 0:
        out[:-k] = W[k:]
    else:
        out[-k:] = W[:k]
    return out


def residual_c(W, d, m):
    """COMPLEX residual of Eq.9 with the Sabra conjugation pattern (from Eq.3):
       W' = W + lam^{-2} W(+2L) W*(+L) - (1+c) W(+L) W*(-L) + c lam^2 W(-L) W(-2L)."""
    Wp = (shift(W, 1) - shift(W, -1)) / (2 * d)
    nl = (LAM ** -2) * shift(W, 2 * m) * np.conj(shift(W, m)) \
         - (1.0 + C) * shift(W, m) * np.conj(shift(W, -m)) \
         + (C * LAM ** 2) * shift(W, -m) * shift(W, -2 * m)
    F = -Wp + W + nl
    F[0] = W[0]; F[-1] = W[-1]
    return F


def residual(WR, d, m):
    """real-packed wrapper for least_squares: WR = [Re(W), Im(W)]."""
    M = len(WR) // 2
    W = WR[:M] + 1j * WR[M:]
    F = residual_c(W, d, m)
    return np.concatenate([F.real, F.imag])


def extract_x(tau, W):
    aW = np.abs(W)
    peak = np.argmax(aW)
    # IR tail: left of peak, where W is small but resolved, fit log|W| vs tau
    sel = (np.arange(len(W)) < peak) & (aW > 1e-6 * aW.max()) & (aW > 0)
    if sel.sum() < 5:
        return np.nan
    A = np.vstack([tau[sel], np.ones(sel.sum())]).T
    (slope, _), *_ = np.linalg.lstsq(A, np.log(aW[sel]), rcond=None)
    return 1.0 - slope                                   # slope = 1 - x


def solve(nbump=1, m=6, seed=0, amp=1.5):
    tau, d, m = make_grid(m=m)
    M = len(tau)
    rng = np.random.RandomState(seed)
    # initial guess: nbump humps in the bulk
    ctrs = np.linspace(-8, 0, nbump + 2)[1:-1] if nbump > 0 else [-4.0]
    W0c = np.zeros(M, dtype=complex)
    for cc in (ctrs if nbump > 0 else [-4.0]):
        ph = np.exp(1j * (0.5 * tau + 2 * np.pi * rng.rand()))   # complex hump with a chirp phase
        W0c += amp * np.exp(-(tau - cc) ** 2 / 1.5) * ph * (1 + 0.1 * rng.randn())
    W0 = np.concatenate([W0c.real, W0c.imag])
    sol = least_squares(residual, W0, args=(d, m), method="lm", max_nfev=40000, xtol=1e-14, ftol=1e-14)
    W = sol.x[:M] + 1j * sol.x[M:]
    res = np.sqrt(np.mean(residual(sol.x, d, m) ** 2))
    nontrivial = np.max(np.abs(W)) > 1e-3
    x = extract_x(tau, W) if nontrivial else np.nan
    nbumps = int(np.sum((np.abs(W)[1:-1] > 0.3 * np.max(np.abs(W))) &
                        (np.abs(W)[1:-1] > np.abs(W)[:-2]) & (np.abs(W)[1:-1] > np.abs(W)[2:])))
    print("  guess N=%d seed=%d: rms_res=%.2e  max|W|=%.3f  detected_bumps=%d  x=%.4f  [target N=1: 0.281]"
          % (nbump, seed, res, np.max(np.abs(W)), nbumps, x), flush=True)
    return dict(tau=tau, W=W, x=x, res=res, nbumps=nbumps)


if __name__ == "__main__":
    print("=== STEP 2b: connecting-orbit Newton for Sabra profile (Eq.9) ===", flush=True)
    print("-- N=1 (attractor, must give x~0.281) --", flush=True)
    for sd in range(4):
        solve(nbump=1, seed=sd)
