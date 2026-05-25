"""
Dynamic-rescaling Sabra -> CLEAN self-similar profile (Mailybaev/Dombre-Gilson style).

Renormalized var (Eq.3):  w_n = i k_n u_n (t*-t)   [= i k_n u_n e^{-s}, s=-log(t*-t)]
  dw_n/ds = -w_n - [ lam^{-2} w_{n+2} w*_{n+1} - (1+c) w_{n+1} w*_{n-1} + c lam^2 w_{n-1} w_{n-2} ]
This equation is SHIFT-COVARIANT in n (no explicit k_n) -> the front can be recentred freely, so we
follow the blowup to arbitrary depth. In w, the profile LOCALISES at the front (IR killed by small k_n,
UV by u->0) -> no IR contamination. The self-similar blowup is the STABLE fixed point (attractor) of
this flow -> seeding with the DNS profile (right amplitude+shape) relaxes TO it = clean profile.
x is read from the front speed:  dn_front/ds = 1/((1-x) ln lam)  =>  x = 1 - 1/(speed ln lam).
"""
import numpy as np
from scipy.integrate import solve_ivp
from sabra_blowup import run as dns_run

LAM = 2.0
C = -1.0 / LAM
Lg = np.log(LAM)


def _sL(a, k): return np.concatenate([a[k:], np.zeros(k, dtype=a.dtype)])
def _sR(a, k): return np.concatenate([np.zeros(k, dtype=a.dtype), a[:-k]])


def rhs(s, y, N):
    w = y.view(np.complex128)
    nl = (LAM ** -2) * _sL(w, 2) * np.conj(_sL(w, 1)) \
         - (1.0 + C) * _sL(w, 1) * np.conj(_sR(w, 1)) \
         + (C * LAM ** 2) * _sR(w, 1) * _sR(w, 2)
    return (-w - nl).view(np.float64)


def centroid(w):
    e = np.abs(w) ** 2
    return np.sum(np.arange(len(w)) * e) / (np.sum(e) + 1e-300)


def seed_from_dns(N, dns_seed=1):
    R = dns_run(N=50, seed=dns_seed, t_end=0.5)
    t, U, kn, tstar, Om = R["t"], R["U"], R["kn"], R["tstar"], R["Om"]
    k = np.argmax(Om)                                  # deepest resolved snapshot
    th = tstar - t[k]
    w = 1j * kn * U[k] * th                            # w_n = i k_n u_n (t*-t)
    # embed into N-shell array, shift the |w|-peak to the centre
    w = w.astype(np.complex128)
    if len(w) < N:
        w = np.concatenate([w, np.zeros(N - len(w), dtype=complex)])
    else:
        w = w[:N]
    pk = int(np.argmax(np.abs(w)))
    shift = N // 3 - pk
    w = np.roll(w, shift);
    if shift > 0: w[:shift] = 0
    elif shift < 0: w[shift:] = 0
    return w


def run(N=64, ds_out=0.25, s_end=8.0, dns_seed=1, recenter_to=None):
    if recenter_to is None:
        recenter_to = N // 3
    w = seed_from_dns(N, dns_seed)
    print("seed: max|w|=%.3f at shell %d, norm=%.3f" % (np.abs(w).max(), np.argmax(np.abs(w)), np.sqrt(np.sum(np.abs(w)**2))), flush=True)
    s = 0.0; snaps = []; cents = []; ss = []
    profiles = []
    while s < s_end:
        sol = solve_ivp(lambda s, y: rhs(s, y, N), [s, s + ds_out], w.view(np.float64),
                        method="RK45", rtol=1e-9, atol=1e-12, dense_output=False)
        w = sol.y[:, -1].view(np.complex128).copy()
        s += ds_out
        c = centroid(w)
        cents.append(c); ss.append(s)
        # recenter: integer-shift so |w|-peak returns to recenter_to (shift-covariant => exact)
        pk = int(np.argmax(np.abs(w)))
        sh = recenter_to - pk
        if sh != 0:
            w = np.roll(w, sh)
            if sh > 0: w[:sh] = 0
            elif sh < 0: w[sh:] = 0
        profiles.append(w.copy())
        if not np.all(np.isfinite(w)) or np.abs(w).max() > 1e6 or np.abs(w).max() < 1e-6:
            print("  diverged/decayed at s=%.2f (max|w|=%.2e)" % (s, np.abs(w).max()), flush=True); break
    ss = np.array(ss); cents = np.array(cents)
    # front speed BEFORE recentering: reconstruct cumulative shift
    # (we recenter each step; the raw centroid drift per step = speed*ds_out)
    # measure speed from the per-step pre-recenter centroid minus recenter_to
    return dict(w=w, profiles=profiles, ss=ss, cents=cents, N=N)


def profile_convergence(prof, tail=5):
    """relative L2 change between last few co-moving profiles (convergence to fixed point)."""
    if len(prof) < tail + 1:
        return np.nan
    diffs = []
    for i in range(len(prof) - tail, len(prof)):
        a, b = prof[i - 1], prof[i]
        diffs.append(np.sqrt(np.sum(np.abs(a - b) ** 2)) / (np.sqrt(np.sum(np.abs(b) ** 2)) + 1e-30))
    return np.mean(diffs)


if __name__ == "__main__":
    print("=== dynamic-rescaling Sabra: relax DNS seed to clean fixed-point profile ===", flush=True)
    R = run(N=64, ds_out=0.2, s_end=6.0)
    conv = profile_convergence(R["profiles"])
    w = R["w"]
    print("max|w|=%.3f  final co-moving profile-change(last5)=%.3e  (->0 = converged to fixed point)"
          % (np.abs(w).max(), conv), flush=True)
    # speed from per-step centroid drift (pre-recenter offset)
    if len(R["cents"]) > 3:
        sp = np.mean(np.diff(R["cents"][len(R["cents"])//2:])) / 0.2 + 0  # rough
    np.savez("../probes/clean_w_profile.npz", w=w, profiles=np.array(R["profiles"]), ss=R["ss"])
    print("saved clean_w_profile.npz", flush=True)
