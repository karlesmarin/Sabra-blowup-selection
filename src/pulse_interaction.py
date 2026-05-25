"""
STEP 4 (the engine move): PULSE-INTERACTION spectrum of N-bump bound states, WITHOUT solving the saddle.

Reflection/engine result: an N-bump = N weakly-coupled copies of the 1-bump (separation large, x_N -> x_1).
Weak-interaction theory: the N translation modes of the N copies (each Lambda=0 for an isolated pulse)
SPLIT under tail coupling into N small eigenvalues. One stays ~0 (overall translation); the other N-1 are
the INTERACTION eigenvalues. Their sign => stability. Conjecture: order(N-bump) = N-1 (=> only 1-bump stable
=> selection mechanism).

We compute this with the SAME stability operator A = D_s - I - D𝒩, evaluated on a SUPERPOSITION of pulses
(a near-solution; the small/interaction eigenvalues are correct to leading order in the overlap). We track
the near-zero cluster as a function of separation Delta.
"""
import numpy as np
from sabra_spectrum import build_operators, _eig_modes, trivial_phase_lambdas, GOLDEN
from deflated_newton import bump, X1            # 1-bump shape W*(s) + its exponent
from sabra_profile_newton3 import L

M = 6
D = (1.0 - X1) * L / M                          # grid spacing consistent with build_operators(.,X1,M)


def npulse_on_grid(nb, sep, half_width=22.0):
    """uniform grid (spacing D) holding nb copies of the 1-bump at separation 'sep', centered."""
    Nn = int(2 * half_width / D)
    s = (np.arange(Nn) - Nn // 2) * D
    centers = (np.arange(nb) - (nb - 1) / 2.0) * sep
    W = np.zeros_like(s)
    for cc in centers:
        W += bump(s - cc)
    return s, W


def near_zero_cluster(nb, sep, nshow=6):
    s, W = npulse_on_grid(nb, sep)
    A_plus, A_minus, Dm = build_operators(W, X1, M, deriv="spectral")
    a_plus, _ = trivial_phase_lambdas(X1)
    bz = np.pi / ((1.0 - X1) * L)
    ev = []
    for A, tag in ((A_plus, '+'), (A_minus, '-')):
        w, V = _eig_modes(A)
        for j in range(len(w)):
            if abs(w[j].imag) < bz:                       # fundamental Brillouin zone
                p = np.abs(V[:, j]) ** 2
                loc = p[np.abs(W) > 0.05 * np.abs(W).max()].sum() / (p.sum() + 1e-300)
                if loc > 0.5:
                    ev.append((w[j], tag))
    # the near-zero cluster: eigenvalues with small |Lambda| (the split translation modes), in A_plus
    # (translation lives in the '+' sector). Exclude the known trivial t*(~1) and golden(~a_plus).
    def trivial(e):
        return (abs(e.real - 1) < 0.06 and abs(e.imag) < 0.06) or \
               (abs(e.real - a_plus) < 0.06 and abs(e.imag) < 0.06)
    small = sorted([e for (e, tg) in ev if tg == '+' and not trivial(e)], key=lambda e: abs(e))
    return small[:nshow], ev


if __name__ == "__main__":
    print("=== STEP 4: pulse-interaction eigenvalues of the N-bump bound states ===", flush=True)
    print("1-bump x1=%.5f, grid spacing D=%.4f, golden a+=%.4f" % (X1, D, trivial_phase_lambdas(X1)[0]), flush=True)
    print("\n-- 2-PULSE: near-zero cluster vs separation (1 mode ~0 = translation; the other = INTERACTION) --", flush=True)
    for sep in (4.0, 6.0, 8.0, 10.0, 12.0):
        small, ev = near_zero_cluster(2, sep)
        s_str = ", ".join("%+.4f%+.4fi" % (e.real, e.imag) for e in small[:4])
        # interaction eigenvalue = the largest-|Re| of the near-zero pair (the non-translation one)
        cand = [e for e in small if abs(e) > 1e-3]
        lint = max(cand, key=lambda e: abs(e.real)) if cand else 0
        print("  sep=%4.1f | near-0 modes: %s | Lambda_int Re=%+.4f -> 2-bump %s" %
              (sep, s_str, (lint.real if cand else 0.0),
               "UNSTABLE (order>=1)" if (cand and lint.real > 1e-3) else "stable?"), flush=True)
    print("\n-- 3-PULSE: expect 2 interaction modes (order 2 if both Re>0) --", flush=True)
    for sep in (6.0, 8.0, 10.0):
        small, ev = near_zero_cluster(3, sep)
        s_str = ", ".join("%+.4f%+.4fi" % (e.real, e.imag) for e in small[:5])
        nunst = sum(1 for e in small if e.real > 1e-3 and abs(e) > 1e-3)
        print("  sep=%4.1f | near-0 modes: %s | #unstable interaction = %d" % (sep, s_str, nunst), flush=True)
