"""
STEP 2a: self-similar profile collapse for the attracting (N=1) Sabra blowup.

If u_n(t) = (t*-t)^{x/(1-x)} U(eta_n), eta_n = k_n (t*-t)^{1/(1-x)}, then plotting
  Uresc = |u_n(t)| (t*-t)^{-x/(1-x)}   vs   eta_n
at several late times must COLLAPSE onto a single curve U(eta) -> confirms self-similarity AND
extracts the profile of the attracting (minimal-x) member. Quality = spread of the collapsed points
binned in log(eta).
"""
import numpy as np
from sabra_blowup import run, LAM


def collapse(seed=1, N=50, x=0.281, ntimes=8):
    R = run(N=N, seed=seed, t_end=0.5)
    t, U, kn, tstar = R["t"], R["U"], R["kn"], R["tstar"]
    Om = R["Om"]
    if not (0 < tstar < t[-1] + 0.05):
        print("  seed=%d: t* fit unreliable (%.4f); skip" % (seed, tstar)); return None
    # pick late times spanning a decade of Omega growth, all before t*
    mask = (t < tstar) & (Om > 1e-2 * Om.max())
    ti = t[mask]
    idx = np.linspace(len(ti) - 1 - len(ti)//3, len(ti) - 2, ntimes).astype(int)  # last third, near t*
    idx = np.unique(np.clip(idx, 0, len(ti) - 1))
    p = x / (1 - x); q = 1.0 / (1 - x)
    alleta, allU = [], []
    for j in idx:
        # locate this time in full array
        k = np.where(t == ti[j])[0][0]
        dt = tstar - t[k]
        if dt <= 0:
            continue
        eta = kn * dt ** q
        Ur = np.abs(U[k]) * dt ** (-p)
        good = np.abs(U[k]) > 1e-9 * np.max(np.abs(U[k]))
        alleta.append(eta[good]); allU.append(Ur[good])
    alleta = np.concatenate(alleta); allU = np.concatenate(allU)
    # collapse quality: bin in log10(eta), measure relative spread of Uresc per bin
    le = np.log10(alleta)
    bins = np.linspace(le.min(), le.max(), 16)
    which = np.digitize(le, bins)
    spreads = []
    for b in range(1, len(bins)):
        sel = which == b
        if sel.sum() >= 3 and np.median(allU[sel]) > 1e-6 * allU.max():
            spreads.append(np.std(allU[sel]) / (np.median(allU[sel]) + 1e-30))
    qual = np.median(spreads) if spreads else np.nan
    print("  seed=%d  t*=%.4f  %d times x %d shells collapsed | median rel-spread per log-eta bin = %.3f"
          % (seed, tstar, len(idx), N, qual), flush=True)
    print("    (spread << 1 => clean collapse => self-similar; profile U(eta) extracted)", flush=True)
    return dict(eta=alleta, U=allU, qual=qual, tstar=tstar)


if __name__ == "__main__":
    print("=== STEP 2a: self-similar profile collapse (attracting N=1 profile) ===", flush=True)
    for sd in (1, 2):
        collapse(seed=sd)
