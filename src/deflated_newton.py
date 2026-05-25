"""
STEP 4 (real attempt): DEFLATED Newton for the N-bump Sabra family (ML-free substitute).

Idea (Farrell deflation): converge the 1-bump W1, then solve the SAME connecting-orbit residual but
multiplied by a deflation factor eta(W)=1/||W-W1||^p + sigma that blows up at W1 -> the solver is forced
AWAY from the known 1-bump toward a DISTINCT orbit (the unstable 2-bump, x_2 in (0.281, x_Hopf=0.3665]).
Seed guided by the reflection: near the limit cycle => x_guess in [0.30,0.36], two-loop (2-bump) seed.

This replaces the paper's curated ML with deterministic deflation (classical multiple-solution finder).
"""
import numpy as np
from scipy.optimize import least_squares
from sabra_profile_newton3 import residual_W, make_grid, L, solve as newton1

# --- 1-bump building block W1(s) centered at peak ---
_R1 = newton1(m=6, x_guess=0.281, seed_kind="dns", verbose=False)
_s1 = (np.arange(len(_R1["W"])) * ((1.0 - _R1["x"]) * L / 6))
_s1 -= _s1[int(np.argmax(np.abs(_R1["W"])))]
_W1shape = _R1["W"]
X1 = _R1["x"]


def bump(s):
    return np.interp(s, _s1, _W1shape, left=0.0, right=0.0)


def W1_on_grid(s, anchor_s):
    """the 1-bump placed with its peak at anchor_s (for deflation distance)."""
    return bump(s - anchor_s)


def defl_residual(z, m, anchor, target, wnorm, W1g, p=2.0, sigma=1.0):
    W = z[:-1]; x = z[-1]
    F = residual_W(W, x, m)
    norm = wnorm * (W[anchor] - target)
    R = np.concatenate([F, [norm]])
    dist2 = np.sum((W - W1g) ** 2) + 1e-12
    eta = (1.0 / dist2 ** (p / 2.0)) + sigma          # Farrell deflation factor
    return np.sqrt(eta) * R


def seed_two_bump(s, sep, anchor_idx_ref=None):
    c = sep / 2.0
    return bump(s - (-c)) + bump(s - c)               # two 1-bump copies at +-sep/2


def try_deflated(sep=6.0, x_guess=0.33, m=6, p=2.0, sigma=1.0):
    s, d = make_grid(x_guess, m)
    W0 = seed_two_bump(s, sep)
    anchor = int(np.argmax(np.abs(W0)))
    target = W0[anchor]
    W1g = W1_on_grid(s, s[anchor])                    # deflate the 1-bump sitting at the anchor
    seed_res = np.sqrt(np.mean(residual_W(W0, x_guess, m) ** 2))
    wnorm = 10.0 * max(seed_res, 1e-3)
    z0 = np.concatenate([W0, [x_guess]])
    sol = least_squares(defl_residual, z0, args=(m, anchor, target, wnorm, W1g, p, sigma),
                        method="trf", max_nfev=40000, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    W = sol.x[:-1]; x = sol.x[-1]
    res = np.sqrt(np.mean(residual_W(W, x, m) ** 2))   # UN-deflated residual (true orbit test)
    aW = np.abs(W)
    nb = int(np.sum((aW[1:-1] > 0.25 * aW.max()) & (aW[1:-1] > aW[:-2]) & (aW[1:-1] > aW[2:])))
    distW1 = np.sqrt(np.sum((W - W1_on_grid(s, s[int(np.argmax(aW))])) ** 2))
    return dict(x=x, res=res, nb=nb, maxW=aW.max(), sep=sep, xg=x_guess, distW1=distW1, W=W, s=s)


if __name__ == "__main__":
    print("=== STEP 4: DEFLATED Newton for the N-bump family (1-bump deflated) ===", flush=True)
    print("1-bump building block: x1=%.5f, max|W1|=%.3f" % (X1, np.abs(_W1shape).max()), flush=True)
    found = {}
    for xg in (0.30, 0.32, 0.34, 0.36):
        for sep in (4.0, 6.0, 8.0, 10.0, 13.0, 16.0):
            for sig in (0.1, 1.0):
                r = try_deflated(sep=sep, x_guess=xg, sigma=sig)
                # genuine NEW orbit: machine-precision, multi-bump, x distinct from 1-bump
                if r["res"] < 1e-9 and r["maxW"] > 1e-2 and abs(r["x"] - X1) > 3e-3 and r["nb"] >= 2:
                    key = round(r["x"], 4)
                    if key not in found or r["res"] < found[key]["res"]:
                        found[key] = r
    if found:
        print("\n  *** NEW multi-bump orbits found (machine precision, x != x_1): ***", flush=True)
        for k in sorted(found):
            r = found[k]
            print("    x=%.5f  res=%.1e  bumps=%d  max|W|=%.3f  dist-from-1bump=%.3f  (seed sep=%.1f xg=%.2f)"
                  % (r["x"], r["res"], r["nb"], r["maxW"], r["distW1"], r["sep"], r["xg"]), flush=True)
        # save the best (lowest-x distinct) for spectrum analysis
        kbest = sorted(found)[0]
        np.savez("nbump_W.npz", W=found[kbest]["W"], s=found[kbest]["s"], x=found[kbest]["x"])
        print("    saved nbump_W.npz (x=%.5f) for spectrum" % kbest, flush=True)
    else:
        print("\n  no distinct multi-bump orbit yet (=> try limit-cycle continuation from x_Hopf)", flush=True)
