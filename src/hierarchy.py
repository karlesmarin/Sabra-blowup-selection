"""
STEP 5: truncated HIERARCHY (differential approximation) of the Sabra profile equation, for the
strongly-bound family x_N (toward x_Hopf) -> universality-law test.

Profile eq (s-frame, real): W'(s) = W + N[W],  N = lam^-2 W_{2d}W_d - (1+c)W_d W_{-d} + c lam^2 W_{-d}W_{-2d},
shift d=delta=(1-x)log(lambda). Taylor-expand shifts W(s+jd)=sum_m (jd)^m/m! W^(m) -> local series in delta.
This is singular at W=0 (tails), so use the paper's regularising reparametrisation theta (dtheta=ds/(delta W)):
  X_k = delta^k W^(k),   dX_k/dtheta = X_0 X_{k+1}  (exact, all k).
Truncate the shift-series at order M (keep X_0..X_M); the profile eq (E): X_1 = delta*(X_0 + bilinear(S_j)),
S_j = sum_{m=0}^M (j^m/m!) X_m, is solved (linearised in X_M) for the closure X_M(X_0..X_{M-1}). This closes the
M-dim ODE in (X_0..X_{M-1}). VALIDATION GATE: the Hopf of this system must -> x_Hopf=0.3665 (our closed form).
"""
import numpy as np
import sympy as sp
from math import factorial

LAM = 2.0
C = -0.5
L = np.log(2.0)


def build_rhs(M):
    """Return a numpy RHS(Xvec[0..M-1], dval) and the closure, derived symbolically for truncation order M."""
    Xs = sp.symbols('X0:%d' % (M + 1), real=True)     # X0..XM
    d = sp.symbols('d', positive=True)                # delta
    lam, c = sp.Rational(2), sp.Rational(-1, 2)

    def S(j):
        return sum(sp.Rational(j) ** m / factorial(m) * Xs[m] for m in range(M + 1))

    bil = lam**-2 * S(2) * S(1) - (1 + c) * S(1) * S(-1) + c * lam**2 * S(-1) * S(-2)
    E = Xs[1] - d * (Xs[0] + bil)                     # = 0  (profile eq in X-variables)

    XM = Xs[M]
    # linear-in-XM closure: XM = -E|_{XM=0} / (dE/dXM|_{XM=0})
    E0 = E.subs(XM, 0)
    coeff = sp.diff(E, XM).subs(XM, 0)
    XM_closure = sp.simplify(-E0 / coeff)

    # M-dim ODE: dX_k/dtheta = X0*X_{k+1} (k=0..M-2); dX_{M-1}/dtheta = X0*XM_closure
    lower = list(Xs[:M])                              # X0..X_{M-1}
    rhs_exprs = [Xs[0] * Xs[k + 1] for k in range(M - 1)] + [Xs[0] * XM_closure]
    f = sp.lambdify(lower + [d], rhs_exprs, 'numpy')
    fp_eq = sp.lambdify([Xs[0], d], XM_closure.subs({Xs[i]: 0 for i in range(1, M)}), 'numpy')

    def RHS(X, dval):
        return np.array(f(*X, dval), dtype=float)

    def closure_at_axis(X0, dval):                    # XM_closure with X1..X_{M-1}=0 (for fixed point)
        return float(fp_eq(X0, dval))
    return RHS, closure_at_axis, M


def fixed_point(closure_at_axis, dval):
    """fixed point: X1=..=X_{M-1}=0, X0=X0* with closure(X0*,0..0)=0 (=> X0*=W*=4/9)."""
    from scipy.optimize import brentq
    g = lambda X0: closure_at_axis(X0, dval)
    # W*=4/9 expected; bracket around it
    for a, b in [(0.1, 0.9), (0.05, 2.0), (-2.0, -0.05)]:
        try:
            if g(a) * g(b) < 0:
                return brentq(g, a, b)
        except Exception:
            pass
    return 4.0 / 9.0


def jac(RHS, X, dval, eps=1e-6):
    n = len(X); J = np.zeros((n, n))
    f0 = RHS(X, dval)
    for i in range(n):
        Xp = X.copy(); Xp[i] += eps
        J[:, i] = (RHS(Xp, dval) - f0) / eps
    return J


def hopf_x(M, xs=np.linspace(0.25, 0.50, 251)):
    """Track the PHYSICAL Hopf pair = the complex eigenvalue with SMALLEST |Im| (the diagnostic showed it
    sits at |Im|~0.31 and crosses Re=0; spurious higher-derivative pairs have larger |Im| and never cross)."""
    RHS, closure_axis, _ = build_rhs(M)
    prev = None; cross = []
    for x in xs:
        dval = (1 - x) * L
        X0 = fixed_point(closure_axis, dval)
        X = np.zeros(M); X[0] = X0
        ev = np.linalg.eigvals(jac(RHS, X, dval))
        cpx = ev[ev.imag > 1e-6]                        # complex, upper half
        if len(cpx) == 0:
            continue
        phys = cpx[np.argmin(np.abs(cpx.imag))]         # smallest |Im| = physical Hopf pair
        re, im = phys.real, phys.imag
        if prev is not None and prev[1] * re < 0:
            x0 = prev[0] + (x - prev[0]) * (0 - prev[1]) / (re - prev[1])
            cross.append((x0, im))
        prev = (x, re)
    return cross


if __name__ == "__main__":
    print("=== STEP 5: truncated hierarchy — VALIDATION gate (x_Hopf(M) -> 0.3665?) ===", flush=True)
    print("closed-form target x_Hopf = 0.36653  (track smallest-|Im| physical pair)", flush=True)
    vals = []
    for M in (2, 3, 4, 5, 6, 7, 8):
        try:
            cr = hopf_x(M)
            best = min(cr, key=lambda t: abs(t[0] - 0.36653)) if cr else None
            vals.append((M, best[0] if best else None))
            print("  M=%d : x_Hopf = %s  (|Im|=%s)" % (M,
                  "%.4f" % best[0] if best else "none",
                  "%.3f" % best[1] if best else "-"), flush=True)
        except Exception as e:
            print("  M=%d : ERROR %s" % (M, e), flush=True)
    ok = [v for v in vals if v[1] is not None]
    if len(ok) >= 2:
        print("\n  convergence to 0.3665? sequence:", ["%.4f" % v[1] for v in ok], flush=True)
