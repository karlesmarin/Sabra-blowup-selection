"""
STEP 2b (v3, the careful one): connecting-orbit Newton for the REAL Sabra profile in the s-frame.

s-frame = paper eq.13 (s=(1-x)*log(eta), W(s)=e^s U): coefficient of W is 1, shift delta=(1-x)*log(lambda),
profile is REAL, BC W->0 both ends (homoclinic to 0):

    W'(s) = W + lam^{-2} W_{2delta}W_{delta} - (1+c) W_{delta}W_{-delta} + c lam^2 W_{-delta}W_{-2delta}

DEVIL-IN-THE-DETAILS choices:
 (1) grid spacing d = delta/m = (1-x)*log(lambda)/m  => shifts +-delta,+-2delta are EXACT integer index
     shifts +-m,+-2m. x enters ONLY through d in the derivative term W'=(W_{i+1}-W_{i-1})/(2d). (v1 bug: used
     d=log(lambda)/m == x=0.)
 (2) x is an UNKNOWN eigenvalue (localized orbit exists only for special x = homoclinic bifurcation). No (1-x)
     prefactor here, so NO degenerate x->1 sink (x->1 just makes d->0, singular).
 (3) profile REAL, NO conjugates (the -i ansatz already absorbed them).
 (4) anti-trivial: anchor W at its peak index to a fixed value (kills W=0 and pins translation+amplitude).
 (5) phase/translation: anchoring the peak value at a fixed grid index centres the bump (autonomous eq).
"""
import numpy as np
from scipy.optimize import least_squares

LAM = 2.0
C = -1.0 / LAM
L = np.log(LAM)


def shift(W, k):
    out = np.zeros_like(W)
    if k == 0:
        return W.copy()
    if k > 0:
        out[:-k] = W[k:]
    else:
        out[-k:] = W[:k]
    return out


def nl(W, m):
    return (LAM**-2) * shift(W, 2*m) * shift(W, m) \
        - (1.0 + C) * shift(W, m) * shift(W, -m) \
        + (C * LAM**2) * shift(W, -m) * shift(W, -2*m)


def residual_W(W, x, m):
    """real residual of eq.13 (REAL profile). d=(1-x)L/m."""
    d = (1.0 - x) * L / m
    Wp = (shift(W, 1) - shift(W, -1)) / (2 * d)
    F = -Wp + W + nl(W, m)
    F[0] = W[0]; F[-1] = W[-1]                 # Dirichlet BC (decays both ends)
    return F


def residual(z, m, anchor, target, wnorm):
    W = z[:-1]; x = z[-1]
    F = residual_W(W, x, m)
    norm = wnorm * (W[anchor] - target)        # anti-trivial + pin translation/amplitude
    return np.concatenate([F, [norm]])


def x_from_ir(s, W):
    """independent check: in s-frame the IR tail is W~e^s => slope of log|W| (left of peak) = 1 (any x).
    The eigenvalue x is NOT read from this slope here (it is fixed by orbit existence); we instead report
    the achieved residual and x. This is a consistency check that the IR tail behaves like e^s."""
    aW = np.abs(W); pk = np.argmax(aW)
    sel = (np.arange(len(W)) < pk) & (aW > 1e-4 * aW.max())
    if sel.sum() < 5:
        return np.nan
    A = np.vstack([s[sel], np.ones(sel.sum())]).T
    (slope, _), *_ = np.linalg.lstsq(A, np.log(aW[sel]), rcond=None)
    return slope                                # expect ~1


def make_grid(x, m, s_min=-15.0, s_max=5.0):
    d = (1.0 - x) * L / m
    s = np.arange(s_min, s_max + 0.5 * d, d)
    return s, d


def seed_real(s, kind="dns", x=0.281):
    """real seed bump. 'dns': use the extracted |W(tau)| envelope mapped tau->s=(1-x)tau; else gaussian."""
    if kind == "dns":
        try:
            dd = np.load("profile_W_seed1.npz")
            tau, Wc = dd["tau"], dd["W"]
            o = np.argsort(tau); tau, Wc = tau[o], Wc[o]
            s_nodes = (1.0 - x) * tau                       # map tau-frame -> s-frame abscissa
            env = np.abs(Wc)                                 # gauge-invariant magnitude (real, positive)
            W0 = np.interp(s, s_nodes, env, left=0.0, right=0.0)
            return W0
        except Exception as e:
            print("  (dns seed failed: %s -> gaussian)" % e)
    pk = 0.0
    return 0.6 * np.exp(-(s - pk) ** 2 / 2.0)


def solve(m=6, x_guess=0.281, seed_kind="dns", verbose=True):
    s, d = make_grid(x_guess, m)
    W0 = seed_real(s, kind=seed_kind, x=x_guess)
    anchor = int(np.argmax(np.abs(W0)))
    target = W0[anchor]
    if target == 0:
        print("  seed is all zero; abort"); return None
    seed_res = np.sqrt(np.mean(residual_W(W0, x_guess, m) ** 2))
    if verbose:
        print("  seed[%s] m=%d: max|W0|=%.3f at i=%d (s=%.2f), grid=%d pts, seed_res(x=%.3f)=%.3e"
              % (seed_kind, m, np.abs(W0).max(), anchor, s[anchor], len(s), x_guess, seed_res), flush=True)
    wnorm = 10.0 * max(seed_res, 1e-3)
    z0 = np.concatenate([W0, [x_guess]])
    sol = least_squares(residual, z0, args=(m, anchor, target, wnorm),
                        method="trf", max_nfev=30000, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    W = sol.x[:-1]; x = sol.x[-1]
    res = np.sqrt(np.mean(residual_W(W, x, m) ** 2))
    ir = x_from_ir(s, W)
    nb = int(np.sum((np.abs(W)[1:-1] > 0.3*np.max(np.abs(W))) &
                    (np.abs(W)[1:-1] > np.abs(W)[:-2]) & (np.abs(W)[1:-1] > np.abs(W)[2:])))
    print("  -> final_res=%.3e | x=%.5f  max|W|=%.3f  bumps=%d  IR-slope(expect~1)=%.3f   [target x=0.281]"
          % (res, x, np.max(np.abs(W)), nb, ir), flush=True)
    return dict(s=s, W=W, x=x, res=res, nbumps=nb, ir=ir)


if __name__ == "__main__":
    print("=== STEP 2b v3: REAL connecting-orbit Newton, s-frame, x-in-the-shift ===", flush=True)
    print("-- smoke: seed residuals at a few m, x=0.281 --", flush=True)
    for m in (4, 6, 8):
        solve(m=m, x_guess=0.281, seed_kind="dns")
    print("-- gaussian seed control --", flush=True)
    solve(m=6, x_guess=0.281, seed_kind="gauss")
