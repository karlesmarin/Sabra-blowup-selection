"""
STEP 2b (CORRECTED): connecting-orbit Newton for the Sabra self-similar profile, with x as EIGENVALUE.

Bug found in v1 (sabra_profile_newton.py) by re-deriving the equation (read-the-formula):
v1 used  W' = W + NL  -> coefficient of W baked to 1 -> implicitly x=0 -> extract_x always read ~0.04.

Correct autonomous profile equation (derived from the validated Sabra ODE + ansatz
u_n=-i theta^{x/(1-x)} U(eta_n), eta_n=theta^{1/(1-x)} k_n, then W(tau)=e^tau U, tau=ln eta):

  W'(tau) = (1-x) * [ W
                      + lambda^{-2} W(tau+2L) W*(tau+L)
                      - (1+c)       W(tau+L)  W*(tau-L)
                      + c lambda^2  W(tau-L)  W(tau-2L) ]      ,  L=ln(lambda)

  BCs: W -> 0 as tau -> +-inf.  IR slope:  W ~ e^{(1-x)tau} (tau->-inf)  <=> U ~ eta^{-x}.  [consistent]

x is an UNKNOWN (eigenvalue): a localized connecting orbit exists only for discrete x. We solve for
(W, x) jointly by least_squares, with a normalization condition pinning the amplitude+phase+translation
gauge (W at an anchor node = seed value). Seeded with the DNS-extracted profile (extract_profile_renorm.py).
N=1 attractor must give x ~ 0.281; multi-hump seeds -> N-bump family {x_N}.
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
    """W(tau + k*Delta) with zero-pad. k>0 advance (tau+), k<0 retard."""
    out = np.zeros_like(W)
    if k == 0:
        return W.copy()
    if k > 0:
        out[:-k] = W[k:]
    else:
        out[-k:] = W[:k]
    return out


def nlW(W, m):
    """NL bracket in W (the part multiplied by (1-x))."""
    return (LAM ** -2) * shift(W, 2 * m) * np.conj(shift(W, m)) \
           - (1.0 + C) * shift(W, m) * np.conj(shift(W, -m)) \
           + (C * LAM ** 2) * shift(W, -m) * shift(W, -2 * m)


def residual_c(W, x, d, m):
    """COMPLEX residual of the corrected profile equation."""
    Wp = (shift(W, 1) - shift(W, -1)) / (2 * d)
    F = -Wp + (1.0 - x) * (W + nlW(W, m))
    F[0] = W[0]; F[-1] = W[-1]                  # Dirichlet BCs (profile decays)
    return F


def residual(z, d, m, anchor, target, wnorm):
    """real-packed: z = [Re(W), Im(W), x].  Adds a normalization residual to pin the gauge."""
    M = (len(z) - 1) // 2
    W = z[:M] + 1j * z[M:2 * M]
    x = z[-1]
    F = residual_c(W, x, d, m)
    norm = wnorm * (W[anchor] - target)         # pin amplitude+phase+translation
    return np.concatenate([F.real, F.imag, [norm.real, norm.imag]])


def extract_x_ir(tau, W):
    """independent x check: IR slope of log|W| (left of peak) = (1-x)."""
    aW = np.abs(W); peak = np.argmax(aW)
    sel = (np.arange(len(W)) < peak) & (aW > 1e-5 * aW.max())
    if sel.sum() < 5:
        return np.nan
    A = np.vstack([tau[sel], np.ones(sel.sum())]).T
    (slope, _), *_ = np.linalg.lstsq(A, np.log(aW[sel]), rcond=None)
    return 1.0 - slope


def seed_from_dns(tau, npz="profile_W_seed1.npz"):
    """interpolate the DNS-extracted complex profile onto the Newton grid; zero outside its range."""
    d = np.load(npz)
    td, Wd, x0 = d["tau"], d["W"], float(d["x"])
    o = np.argsort(td); td, Wd = td[o], Wd[o]
    re = np.interp(tau, td, Wd.real, left=0.0, right=0.0)
    im = np.interp(tau, td, Wd.imag, left=0.0, right=0.0)
    return (re + 1j * im), x0


def solve(seed_npz="profile_W_seed1.npz", m=6, x_guess=None, W0=None, label="N=1 DNS-seeded"):
    tau, d, m = make_grid(m=m)
    M = len(tau)
    if W0 is None:
        W0, x0 = seed_from_dns(tau, seed_npz)
        if x_guess is None:
            x_guess = x0
    if x_guess is None:
        x_guess = 0.281
    anchor = int(np.argmax(np.abs(W0)))          # pin at the seed's peak
    target = W0[anchor]
    wnorm = 10.0 * np.max(np.abs(residual_c(W0, x_guess, d, m)))  # comparable weight
    z0 = np.concatenate([W0.real, W0.imag, [x_guess]])
    res0 = np.sqrt(np.mean(residual_c(W0, x_guess, d, m) ** 2))
    sol = least_squares(residual, z0, args=(d, m, anchor, target, wnorm),
                        method="trf", max_nfev=20000, xtol=1e-14, ftol=1e-14, gtol=1e-14)
    W = sol.x[:M] + 1j * sol.x[M:2 * M]; x = sol.x[-1]
    res = np.sqrt(np.mean(residual_c(W, x, d, m) ** 2))
    x_ir = extract_x_ir(tau, W)
    nontrivial = np.max(np.abs(W)) > 1e-3
    nb = int(np.sum((np.abs(W)[1:-1] > 0.3 * np.max(np.abs(W))) &
                    (np.abs(W)[1:-1] > np.abs(W)[:-2]) & (np.abs(W)[1:-1] > np.abs(W)[2:])))
    print("  [%s] seed_res=%.2e -> final_res=%.2e | x_eig=%.4f  x_IR=%.4f  max|W|=%.3f  bumps=%d  [target 0.281]"
          % (label, res0, res, x, x_ir, np.max(np.abs(W)), nb), flush=True)
    return dict(tau=tau, W=W, x=x, x_ir=x_ir, res=res, res0=res0, nbumps=nb)


if __name__ == "__main__":
    print("=== STEP 2b CORRECTED: x-as-eigenvalue connecting-orbit Newton, DNS-seeded ===", flush=True)
    print("-- N=1 attractor: seed = DNS profile, x_guess = 0.281, must refine to ~0.281 --", flush=True)
    solve(seed_npz="profile_W_seed1.npz", label="N=1 seed1")
    solve(seed_npz="profile_W_seed2.npz", label="N=1 seed2")
