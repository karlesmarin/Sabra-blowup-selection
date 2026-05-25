"""
STEP 4 probe: can the corrected Newton (v3) find MULTI-bump connecting orbits (the unstable N-bump family,
x_N >= 0.281)? Seed with N gaussians separated by Delta in s; scan separation + x_guess. Cheap tractability test.
"""
import numpy as np
from scipy.optimize import least_squares
from sabra_profile_newton3 import residual, residual_W, make_grid, L, solve as newton1


# --- build the real 1-bump profile shape W*(s), centered at s=0, as an interpolable building block ---
_R1 = newton1(m=6, x_guess=0.281, seed_kind="dns", verbose=False)
_s1 = np.arange(len(_R1["W"])) * ((1.0 - _R1["x"]) * L / 6)
_s1 = _s1 - _s1[int(np.argmax(np.abs(_R1["W"])))]      # center at peak
_W1 = _R1["W"]


def bump_shape(s):
    return np.interp(s, _s1, _W1, left=0.0, right=0.0)


def seed_multi(s, nbump, sep, amp=0.6, width=1.0, kind="profile"):
    centers = (np.arange(nbump) - (nbump - 1) / 2.0) * sep
    W = np.zeros_like(s)
    for cc in centers:
        if kind == "profile":
            W += bump_shape(s - cc)                    # real 1-bump shape as building block
        else:
            W += amp * np.exp(-(s - cc) ** 2 / (2 * width ** 2))
    return W


def try_nbump(nbump=2, sep=4.0, x_guess=0.30, m=6):
    s, d = make_grid(x_guess, m)
    W0 = seed_multi(s, nbump, sep)
    anchor = int(np.argmax(np.abs(W0)))
    target = W0[anchor]
    seed_res = np.sqrt(np.mean(residual_W(W0, x_guess, m) ** 2))
    wnorm = 10.0 * max(seed_res, 1e-3)
    z0 = np.concatenate([W0, [x_guess]])
    sol = least_squares(residual, z0, args=(m, anchor, target, wnorm),
                        method="trf", max_nfev=30000, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    W = sol.x[:-1]; x = sol.x[-1]
    res = np.sqrt(np.mean(residual_W(W, x, m) ** 2))
    aW = np.abs(W)
    nb = int(np.sum((aW[1:-1] > 0.25 * aW.max()) & (aW[1:-1] > aW[:-2]) & (aW[1:-1] > aW[2:])))
    return dict(x=x, res=res, nb=nb, maxW=aW.max(), sep=sep, x_guess=x_guess)


if __name__ == "__main__":
    print("=== STEP 4 probe: multi-bump connecting orbits (PROFILE-building-block seed) ===", flush=True)
    print("-- 2-bump: scan separation x x_guess, seed = two copies of real W*(s) --", flush=True)
    best = {}
    for xg in (0.281, 0.30, 0.33, 0.37, 0.42):
        for sep in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
            r = try_nbump(nbump=2, sep=sep, x_guess=xg)
            if r["res"] < 1e-10 and r["maxW"] > 1e-2 and r["nb"] >= 2 and abs(r["x"] - 0.2815) > 2e-3:
                key = round(r["x"], 4)
                if key not in best or r["res"] < best[key]["res"]:
                    best[key] = r
    if best:
        print("  converged 2-bump orbits (machine-precision), by exponent x:")
        for k in sorted(best):
            r = best[k]
            print("    x=%.5f  res=%.1e  detected_bumps=%d  max|W|=%.3f  (seed sep=%.1f xg=%.2f)"
                  % (r["x"], r["res"], r["nb"], r["maxW"], r["sep"], r["x_guess"]), flush=True)
    else:
        print("  no clean 2-bump orbit found in this seed grid (=> needs better seeds / continuation)", flush=True)
