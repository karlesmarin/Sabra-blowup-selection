"""Figures for the Sabra blowup selection result: profile, spectrum, order=N-1, phase discriminator."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sabra_profile_newton3 import solve as newton1, L
from sabra_spectrum import spectrum, trivial_phase_lambdas
from pulse_interaction import near_zero_cluster

fig, ax = plt.subplots(2, 2, figsize=(12, 9))

# --- Panel A: the 1-bump profile W*(s) ---
R = newton1(m=8, x_guess=0.281, seed_kind="dns", verbose=False)
W, x = R["W"], R["x"]
s = np.arange(len(W)) * ((1 - x) * L / 8); s -= s[int(np.argmax(np.abs(W)))]
ax[0, 0].plot(s, W, lw=2, color="navy")
ax[0, 0].axhline(0, color="gray", lw=0.5)
ax[0, 0].set_title("A. 1-bump self-similar profile  W*(s)   (x=%.4f, machine-prec.)" % x)
ax[0, 0].set_xlabel("s = (1-x) log η"); ax[0, 0].set_ylabel("W*(s)"); ax[0, 0].set_xlim(-12, 5)

# --- Panel B: stability spectrum of the 1-bump (complex plane) ---
sp = spectrum(m=8, deriv="spectral", verbose=False)
a_plus, _ = trivial_phase_lambdas(sp["x"])
evs = [e for (e, sg, loc, v) in sp["phys"]]
re = np.array([e.real for e in evs]); im = np.array([e.imag for e in evs])
ax[0, 1].axvline(0, color="red", lw=1, ls="--", label="stability boundary Re Λ=0")
ax[0, 1].scatter(re, im, s=40, color="gray", alpha=0.6, label="physical modes")
for val, lab, col in [(1.0, "t*-shift (trivial)", "darkorange"),
                      (a_plus, "golden-phase (trivial)", "green"),
                      (0.0, "translation (trivial)", "purple")]:
    ax[0, 1].scatter([val], [0], s=90, color=col, zorder=5, label="%s Λ≈%.3f" % (lab, val))
ax[0, 1].set_title("B. 1-bump stability spectrum → order 0 (STABLE)")
ax[0, 1].set_xlabel("Re Λ  (>0 = unstable)"); ax[0, 1].set_ylabel("Im Λ")
ax[0, 1].set_xlim(-1.2, 1.3); ax[0, 1].legend(fontsize=7, loc="upper left")

# --- Panel C: instability order = N-1 (pulse interaction) ---
Ns = [1, 2, 3, 4, 5]; orders = []
for nb in Ns:
    small, _ = near_zero_cluster(nb, 6.0, nshow=8)
    orders.append(sum(1 for e in small if e.real > 1e-3 and abs(e) > 1e-3))
ax[1, 0].plot(Ns, [n - 1 for n in Ns], "k--", label="N−1 (theory count)")
ax[1, 0].scatter(Ns, orders, s=90, color="crimson", zorder=5, label="computed #unstable")
ax[1, 0].set_title("C. Instability order = N−1  → only N=1 stable ⇒ SELECTION")
ax[1, 0].set_xlabel("N (number of bumps)"); ax[1, 0].set_ylabel("instability order")
ax[1, 0].set_xticks(Ns); ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=0.3)

# --- Panel D: phase discriminator (real → N−1 uniform; phase → variable) ---
def lap(N):
    M = np.zeros((N - 1, N - 1))
    for i in range(N - 1):
        M[i, i] = 2.0
        if i > 0: M[i, i - 1] = -1.0
        if i < N - 2: M[i, i + 1] = -1.0
    return M
Nd = 5
real_unstable = int(np.sum(np.linalg.eigvalsh(lap(Nd)) > 1e-9))
phase_patterns = {"all in-phase": [0, 0, 0, 0, 0], "mixed": [0, 0, np.pi, 0, np.pi],
                  "all anti-phase": [0, np.pi, 0, np.pi, 0]}
labels = ["REAL pulse\n(Sabra)"] + list(phase_patterns.keys())
counts = [real_unstable]
for ph in phase_patterns.values():
    stiff = np.cos(np.diff(ph))
    counts.append(int(np.sum(np.linalg.eigvals(np.diag(stiff) @ lap(Nd)).real > 1e-9)))
colors = ["crimson"] + ["steelblue"] * 3
ax[1, 1].bar(range(len(labels)), counts, color=colors)
ax[1, 1].axhline(Nd - 1, color="k", ls="--", lw=1, label="N−1=%d" % (Nd - 1))
ax[1, 1].set_xticks(range(len(labels))); ax[1, 1].set_xticklabels(labels, fontsize=8)
ax[1, 1].set_title("D. Phase discriminator (N=5): real → N−1 uniform; phase → 0..N−1")
ax[1, 1].set_ylabel("#unstable"); ax[1, 1].legend(fontsize=8)

plt.tight_layout()
out = "../figures_sabra_blowup.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print("saved", out, "| panel C orders:", orders, "| panel D counts:", counts)
