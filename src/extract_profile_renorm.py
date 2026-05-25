"""
STEP 2b-prep: extract a SMOOTH COMPLEX profile W(tau) from the DNS, in the RENORMALIZED frame.

Why: the profile collapse (step 2a) only used |U|. Newton on the profile equation (Eq.7) needs the
COMPLEX profile, but a single DNS snapshot has its phase scrambled by interpolation + the Sabra phase
symmetry. Here we:
  1. take several late snapshots before t*,
  2. map each to the co-moving frame:  U(eta_n) = i * u_n(t) * (t*-t)^{-x/(1-x)},  eta_n = k_n (t*-t)^{1/(1-x)},
  3. work in tau = ln(eta), W(tau) = e^tau * U(eta)  (Eq.9 variable),
  4. MEASURE how aligned |W| and arg(W) are across snapshots (the real question),
  5. gauge-fix the phase (Sabra has a 2-param phase symmetry phi_{n+1}=phi_n+phi_{n-1}) and average
     -> smooth complex W(tau) on a common tau grid, saved for Newton seeding.

Sabra phase symmetry (derived from the nonlinear term u_{n+2}u*_{n+1}, u_{n+1}u*_{n-1}, u_{n-1}u_{n-2}):
  u_n -> e^{i phi_n} u_n leaves the equations invariant iff phi_{n+1} = phi_n + phi_{n-1}.
  => 2-parameter gauge freedom. We fix it per-snapshot by a global rotation + a linear-in-n detrend
     so the reference shell is real-positive and the local phase ramp is removed, THEN average.
"""
import numpy as np
from sabra_blowup import run, LAM

X_DEFAULT = 0.281


def _snapshots(R, x=X_DEFAULT, ntimes=12, amp_floor=1e-6, om_floor=1e-4):
    """Return list of (tau_n, W_n complex, dt) for late snapshots, restricted to the active front.
    Each snapshot's front sits at a different tau band (eta=k_n dt^q shifts with dt); pooled they
    tile a wide tau range with overlap, which is what we want for a smooth averaged profile."""
    t, U, kn, tstar, Om = R["t"], R["U"], R["kn"], R["tstar"], R["Om"]
    if not (0 < tstar < t[-1] + 0.05):
        raise RuntimeError("t* fit unreliable: %.4f" % tstar)
    p = x / (1 - x); q = 1.0 / (1 - x)
    mask = (t < tstar) & (Om > om_floor * Om.max())
    ti = np.where(mask)[0]
    # span the whole high-Omega window (not just last third) so snapshots tile tau with overlap
    sel = np.unique(np.linspace(0, len(ti) - 1, ntimes).astype(int))
    snaps = []
    for j in sel:
        k = ti[j]
        dt = tstar - t[k]
        if dt <= 0:
            continue
        eta = kn * dt ** q                       # eta_n
        Ucplx = 1j * U[k] * dt ** (-p)           # U = i u_n dt^{-p}  (from u_n = -i dt^p U)
        W = eta * Ucplx                          # W(tau) = e^tau U = eta * U
        good = np.abs(U[k]) > amp_floor * np.max(np.abs(U[k]))
        snaps.append((np.log(eta[good]), W[good], dt))
    return snaps


def _gauge_align(tau_i, W_i, tau_ref, W_ref):
    """Align snapshot i to the reference in their tau-overlap by removing a phase (a + b*tau)
    [Sabra 2-param gauge, linearized over the front] AND a real amplitude scale. Returns aligned W_i."""
    lo, hi = max(tau_i.min(), tau_ref.min()), min(tau_i.max(), tau_ref.max())
    ov = (tau_i >= lo) & (tau_i <= hi)
    if ov.sum() < 4:
        return W_i, 0.0, 0.0, 1.0          # no overlap -> leave as is
    # reference phase & amplitude interpolated onto this snapshot's overlap nodes
    pr = np.interp(tau_i[ov], tau_ref, np.unwrap(np.angle(W_ref)))
    ar = np.interp(tau_i[ov], tau_ref, np.abs(W_ref))
    dphi = np.unwrap(np.angle(W_i[ov])) - pr
    A = np.vstack([tau_i[ov], np.ones(ov.sum())]).T
    (b, a), *_ = np.linalg.lstsq(A, dphi, rcond=None)          # phase gauge a + b*tau
    s = np.median(ar / (np.abs(W_i[ov]) + 1e-30))              # amplitude scale (pre-asymptotic drift)
    return W_i * s * np.exp(-1j * (b * tau_i + a)), a, b, s


def extract(seed=1, N=60, x=X_DEFAULT, ntimes=12, ngrid=240, save=True):
    R = run(N=N, seed=seed, t_end=0.5)
    snaps = _snapshots(R, x=x, ntimes=ntimes)
    print("  seed=%d  %d snapshots in co-moving frame" % (seed, len(snaps)), flush=True)
    if len(snaps) < 2:
        print("  too few snapshots; widen window"); return None

    # reference = the most asymptotic (smallest dt) snapshot
    ref = min(range(len(snaps)), key=lambda i: snaps[i][2])
    tau_ref0, W_ref0, _ = snaps[ref]
    o = np.argsort(tau_ref0); tau_ref0, W_ref0 = tau_ref0[o], W_ref0[o]

    # gauge-align every snapshot to the reference frame, then POOL all points
    allt, allW = [], []
    for i, (tau, W, dt) in enumerate(snaps):
        o = np.argsort(tau); tau, W = tau[o], W[o]
        Wa, a, b, s = _gauge_align(tau, W, tau_ref0, W_ref0)
        allt.append(tau); allW.append(Wa)
    allt = np.concatenate(allt); allW = np.concatenate(allW)

    # bin-average the COMPLEX W in tau -> smooth profile; coherence per bin = |<W>|/<|W|>
    tmin, tmax = np.percentile(allt, 1), np.percentile(allt, 99)
    edges = np.linspace(tmin, tmax, ngrid + 1)
    taug = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(allt, edges) - 1
    Wbar = np.full(ngrid, np.nan, dtype=np.complex128)
    coh = np.full(ngrid, np.nan)
    magspread = np.full(ngrid, np.nan)
    for b_ in range(ngrid):
        sel = idx == b_
        if sel.sum() >= 3:
            Ws = allW[sel]
            Wbar[b_] = Ws.mean()
            coh[b_] = np.abs(Ws.mean()) / (np.abs(Ws).mean() + 1e-30)
            magspread[b_] = np.std(np.abs(Ws)) / (np.median(np.abs(Ws)) + 1e-30)
    ok = np.isfinite(Wbar)
    taug, Wbar, coh, magspread = taug[ok], Wbar[ok], coh[ok], magspread[ok]

    coherence = np.median(coh)
    mag_spread = np.median(magspread)
    print("  pooled %d points over tau in [%.2f, %.2f], %d filled bins" % (len(allt), taug.min(), taug.max(), len(taug)), flush=True)
    print("  |W| bin spread (median) = %.3f   complex coherence |<W>|/<|W|> (median) = %.3f  [1=aligned]" % (mag_spread, coherence), flush=True)
    print("  profile peak |W|=%.3e at tau=%.2f ; W range tau covers %.1f decades of eta" % (np.abs(Wbar).max(), taug[np.argmax(np.abs(Wbar))], (taug.max()-taug.min())/np.log(10)), flush=True)

    out = dict(tau=taug, W=Wbar, coh=coh, mag_spread=mag_spread, coherence=coherence, tstar=R["tstar"], x=x)
    if save:
        np.savez("profile_W_seed%d.npz" % seed, tau=taug, W=Wbar, coh=coh, x=x, tstar=R["tstar"])
        print("  saved profile_W_seed%d.npz" % seed, flush=True)
    return out


if __name__ == "__main__":
    print("=== STEP 2b-prep: extract smooth COMPLEX profile W(tau) in renormalized frame ===", flush=True)
    for sd in (1, 2):
        print("--- seed %d ---" % sd, flush=True)
        extract(seed=sd)
        print("", flush=True)
