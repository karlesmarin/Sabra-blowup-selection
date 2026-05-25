"""
STEP 3: linear stability spectrum of the Sabra self-similar profile (the deliverable).

Renormalized-time dynamics (derived + validated):  dw_n/d𝓉 = -w_n - 𝒩_n[w],
  𝒩_n[w] = λ^{-2} w_{n+2}w*_{n+1} - (1+c) w_{n+1}w*_{n-1} + c λ^2 w_{n-1}w_{n-2}.
Self-similar solution = travelling wave w_n(𝓉)=W*(τ_n), τ_n=nL-q𝓉, q=1/(1-x). Seek modes
φ_n(𝓉)=e^{Λ𝓉}Φ(τ_n): the -qΦ' from the moving frame makes it AUTONOMOUS. In s=(1-x)τ:
        (D_s - I - D𝒩[W*]) Φ = Λ Φ ,   Re(Λ)>0  <=>  UNSTABLE (grows as 𝓉->t*).

Profile W* is REAL => D𝒩 (which mixes Φ,Φ* via the conjugates) splits into two real NxN blocks:
   A_plus  = D_s - I - (P+Q)   (real/amplitude sector; carries the translation zero-mode W*')
   A_minus = D_s - I - (P-Q)   (imag/phase sector; carries the phase-symmetry modes)
P = complex-linear part of D𝒩, Q = anti-linear (conjugate-acting) part. spectrum = eig(A_plus) U eig(A_minus).

Sanity gate (analytic): differentiating dW/ds=W+𝒩[W] gives A_plus W*' = 0  -> verified numerically first.
Instability order = #{Λ: Re Λ>0} excluding trivial modes (translation Λ=0; t*-shift Λ=1).
"""
import numpy as np
from sabra_profile_newton3 import solve as newton_solve, LAM, C, L


def _spectral_D(Nn, d):
    """Fourier spectral first-derivative matrix on a uniform periodic grid (profile ~0 at both ends).
    Kills the high-frequency lattice modes that centered differences spuriously destabilize: in the
    'vacuum' (W*=0) the operator becomes D_s - I with D_s purely imaginary => Re=-1 (stable)."""
    freqs = 2.0 * np.pi * np.fft.fftfreq(Nn, d=d)
    F = np.fft.fft(np.eye(Nn), axis=0)
    D = np.fft.ifft((1j * freqs)[:, None] * F, axis=0).real
    return D


def build_operators(W, x, m, deriv="spectral"):
    """W: real profile on s-grid (length Nn), spacing d=(1-x)L/m. Return A_plus, A_minus (Nn x Nn)."""
    Nn = len(W)
    d = (1.0 - x) * L / m
    if deriv == "spectral":
        Dm = _spectral_D(Nn, d)
    else:
        Dm = np.zeros((Nn, Nn))
        for i in range(1, Nn - 1):
            Dm[i, i + 1] = 1.0 / (2 * d)
            Dm[i, i - 1] = -1.0 / (2 * d)
    I = np.eye(Nn)

    def Wg(j):  # W at index j, zero-pad
        return W[j] if 0 <= j < Nn else 0.0

    P = np.zeros((Nn, Nn)); Q = np.zeros((Nn, Nn))
    for i in range(Nn):
        # P (complex-linear, acts on plain phi):
        if i + 2*m < Nn: P[i, i + 2*m] += (LAM**-2) * Wg(i + m)        # lam^-2 W_{i+m} phi_{i+2m}
        if 0 <= i + m < Nn: P[i, i + m] += -(1.0 + C) * Wg(i - m)      # -(1+c) W_{i-m} phi_{i+m}
        if 0 <= i - 2*m < Nn: P[i, i - 2*m] += (C*LAM**2) * Wg(i - m)  # c lam^2 W_{i-m} phi_{i-2m}
        if 0 <= i - m < Nn: P[i, i - m] += (C*LAM**2) * Wg(i - 2*m)    # c lam^2 W_{i-2m} phi_{i-m}
        # Q (anti-linear, acts on phi*):
        if 0 <= i + m < Nn: Q[i, i + m] += (LAM**-2) * Wg(i + 2*m)     # lam^-2 W_{i+2m} phi*_{i+m}
        if 0 <= i - m < Nn: Q[i, i - m] += -(1.0 + C) * Wg(i + m)      # -(1+c) W_{i+m} phi*_{i-m}

    A_plus = Dm - I - (P + Q)
    A_minus = Dm - I - (P - Q)
    return A_plus, A_minus, Dm


def gate_translation(A_plus, W, Dm):
    """A_plus W*' must be ~0 (translation zero-mode). Use the SAME stencil (Dm@W) for consistency."""
    Wp = Dm @ W
    r = A_plus @ Wp
    return np.linalg.norm(r[3:-3]) / (np.linalg.norm(Wp[3:-3]) + 1e-30)


def _localization(vec, W):
    """fraction of eigenvector power sitting on the profile support (|W|>5% max). Physical modes ~1,
    spurious grid/boundary modes spread into the empty grid -> small."""
    supp = np.abs(W) > 0.05 * np.abs(W).max()
    p = np.abs(vec) ** 2
    return p[supp].sum() / (p.sum() + 1e-300)


def _eig_modes(A):
    w, V = np.linalg.eig(A)
    return w, V


GOLDEN = (1.0 + np.sqrt(5.0)) / 2.0    # Sabra phase symmetry theta_{n+1}=theta_n+theta_{n-1} = Fibonacci


def trivial_phase_lambdas(x):
    """The 2-param Sabra phase symmetry (Fibonacci recurrence) generators psi_+^n, psi_-^n become e^{a s}
    in the s-frame with a = ln|psi|/((1-x)L). These are TRIVIAL symmetry modes (sector -)."""
    a_plus = np.log(GOLDEN) / ((1.0 - x) * L)            # psi_+ = golden ratio
    a_minus = np.log(1.0 / GOLDEN) / ((1.0 - x) * L)     # psi_- = -1/golden, |psi_-|=1/golden
    return a_plus, a_minus


def spectrum(m=6, x_guess=0.281, ntop=12, loc_cut=0.5, deriv="spectral", verbose=True):
    R = newton_solve(m=m, x_guess=x_guess, seed_kind="dns", verbose=False)
    W, x = R["W"], R["x"]
    A_plus, A_minus, Dm = build_operators(W, x, m, deriv=deriv)
    g = gate_translation(A_plus, W, Dm)
    s = np.arange(len(W)) * ((1.0 - x) * L / m)
    s = s - s[int(np.argmax(np.abs(W)))]                 # s=0 at the bump peak
    a_plus, a_minus = trivial_phase_lambdas(x)
    if verbose:
        print("profile x=%.5f max|W|=%.3f res=%.1e (m=%d,grid=%d,deriv=%s) | GATE |A+ W*'|/|W*'|=%.2e"
              % (x, np.abs(W).max(), R["res"], m, len(W), deriv, g), flush=True)
        print("PREDICTED trivial modes: t*-shift Lambda=1 ; translation Lambda=0 ; golden-phase psi_+ "
              "Lambda=ln(phi)/((1-x)L)=%.4f ; psi_- Lambda=%.4f" % (a_plus, a_minus), flush=True)

    out = []
    for A, tag in ((A_plus, '+'), (A_minus, '-')):
        w, V = _eig_modes(A)
        for j in range(len(w)):
            loc = _localization(V[:, j], W)
            out.append((w[j], tag, loc, V[:, j]))
    out.sort(key=lambda t: -t[0].real)
    # fundamental Brillouin zone: the fixed shift delta makes the spectrum periodic in Im(Lambda) with
    # period 2*pi/delta; copies at Im+/-k*2pi/delta are ALIASES of the same mode -> keep |Im|<pi/delta.
    delta = (1.0 - x) * L
    bz = np.pi / delta
    phys = [(e, sg, loc, v) for (e, sg, loc, v) in out if loc > loc_cut and abs(e.imag) < bz]
    if verbose:
        print("  (fundamental Brillouin zone |Im(Lambda)| < pi/delta = %.2f ; alias copies removed)" % bz, flush=True)

    def classify(e):
        if abs(e.real-1) < 0.06 and abs(e.imag) < 0.06: return ' <- t*-shift (TRIVIAL)'
        if abs(e.real-a_plus) < 0.05 and abs(e.imag) < 0.05: return ' <- golden-phase psi_+ (TRIVIAL, =ln(phi)/((1-x)L))'
        if abs(e.real) < 0.03 and abs(e.imag) < 0.03: return ' <- translation (TRIVIAL, Lambda=0)'
        return ''

    if verbose:
        print("\nPHYSICAL (loc>%.2f, %s deriv) eigenvalues by Re(Lambda):" % (loc_cut, deriv))
        for (e, sg, loc, v) in phys[:ntop]:
            print("   Lambda=%+.4f %+.4fi  [%s] loc=%.2f%s" % (e.real, e.imag, sg, loc, classify(e)), flush=True)
        # verify the golden-phase eigenvector ~ e^{a_plus s} * W*  (imaginary perturbation, sector -)
        cand = [(e, v) for (e, sg, loc, v) in phys if sg == '-' and abs(e.real-a_plus) < 0.05 and abs(e.imag) < 0.05]
        if cand:
            e, v = cand[0]
            model = np.exp(a_plus * s) * W
            mask = np.abs(W) > 0.02 * np.abs(W).max()
            vv = (v.real)[mask]; mm_ = model[mask]
            corr = abs(np.dot(vv, mm_)) / (np.linalg.norm(vv)*np.linalg.norm(mm_) + 1e-30)
            print("   golden-phase eigvec vs model e^{a+ s}W*: |correlation|=%.4f (1=perfect match)" % corr, flush=True)

    tol = 5e-3
    def is_trivial(e):
        return (abs(e.real-1) < 0.06 and abs(e.imag) < 0.06) or \
               (abs(e.real-a_plus) < 0.05 and abs(e.imag) < 0.05) or \
               (abs(e.real) < 0.03 and abs(e.imag) < 0.03)
    genuine = [e for (e, sg, loc, v) in phys if e.real > tol and not is_trivial(e)]
    if verbose:
        print("\n  PHYSICAL Re>0, NON-trivial = %d  ->  1-bump instability order = %d  (%s)"
              % (len(genuine), len(genuine), "STABLE" if len(genuine) == 0 else "UNSTABLE"), flush=True)
    return dict(x=x, gate=g, phys=phys, genuine=genuine, m=m, a_plus=a_plus)


if __name__ == "__main__":
    print("=== STEP 3: linear stability spectrum of the 1-bump Sabra profile (SPECTRAL deriv) ===", flush=True)
    spectrum(m=6, deriv="spectral")
    print("\n=== mesh-convergence (spectral): physical eigenvalues must be m-stable ===", flush=True)
    for mm in (8, 10):
        r = spectrum(m=mm, deriv="spectral", verbose=False)
        top = [e for (e, sg, loc, v) in sorted(r["phys"], key=lambda t: -t[0].real)][:5]
        print("m=%2d x=%.4f gate=%.1e a+=%.4f | top physical Re: %s | nontrivial-unstable=%d" %
              (mm, r["x"], r["gate"], r["a_plus"],
               ", ".join("%+.3f%+.3fi" % (e.real, e.imag) for e in top), len(r["genuine"])), flush=True)



if __name__ == "__main__":
    print("=== STEP 3: linear stability spectrum of the 1-bump Sabra profile ===", flush=True)
    spectrum(m=6)
