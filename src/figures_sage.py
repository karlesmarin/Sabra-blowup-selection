#!/usr/bin/env sage
# Figures for the Sabra blowup paper, rendered with SageMath native graphics.
# Run inside the sagemath/sagemath docker with the thread dir mounted at /work.
from sage.all import *
import numpy as np, sys
sys.path.insert(0, '/work/solver')

from sabra_profile_newton3 import solve as newton1, L
from sabra_spectrum import spectrum, trivial_phase_lambdas
from pulse_interaction import near_zero_cluster

# ---------- data ----------
R = newton1(m=8, x_guess=0.281, seed_kind='dns', verbose=False)
W, xx = R['W'], R['x']
s = np.arange(len(W)) * ((1 - xx) * L / 8); s = s - s[int(np.argmax(np.abs(W)))]

sp = spectrum(m=8, deriv='spectral', verbose=False)
a_plus, _ = trivial_phase_lambdas(sp['x'])
evs = [e for (e, sg, loc, v) in sp['phys']]

Ns = [1, 2, 3, 4, 5]; orders = []
for nb in Ns:
    small, _ = near_zero_cluster(nb, 6.0, nshow=8)
    orders.append(sum(1 for e in small if e.real > 1e-3 and abs(e) > 1e-3))

def lap(N):
    M = np.zeros((N - 1, N - 1))
    for i in range(N - 1):
        M[i, i] = 2.0
        if i > 0: M[i, i - 1] = -1.0
        if i < N - 2: M[i, i + 1] = -1.0
    return M
Nd = 5
counts = [int(np.sum(np.linalg.eigvalsh(lap(Nd)) > 1e-9))]
for ph in [[0,0,0,0,0],[0,0,np.pi,0,np.pi],[0,np.pi,0,np.pi,0]]:
    stiff = np.cos(np.diff(ph))
    counts.append(int(np.sum(np.linalg.eigvals(np.diag(stiff) @ lap(Nd)).real > 1e-9)))

# ---------- panels (Sage native graphics; per-panel titles via text(), short axis labels) ----------
TT = dict(fontsize=13, fontweight='bold', horizontal_alignment='left')
Wmax = float(max(W))

A = line(list(zip([float(v) for v in s], [float(v) for v in W])), thickness=2, color='navy')
A += line([(-12,0),(5,0)], color='gray', thickness=0.5)
A += text('A. 1-bump profile  $W^*(s)$', (-11.5, Wmax*1.02), color='black', **TT)
A.axes_labels(['$s$', '$W^*$'])
A.set_axes_range(-12, 5, -0.05, Wmax*1.10)

B  = line([(0,-0.048),(0,0.048)], color='red', linestyle='--', legend_label='Re$\\,\\Lambda=0$')
B += points([(float(e.real), float(e.imag)) for e in evs], size=22, color='gray', legend_label='physical')
B += points([(1.0,0.0)], size=55, color='orange', legend_label='$t^*$-shift')
B += points([(float(a_plus),0.0)], size=55, color='green', legend_label='golden phase')
B += points([(0.0,0.0)], size=55, color='purple', legend_label='translation')
B += text('B. 1-bump spectrum: order 0 (STABLE)', (-1.15, 0.044), color='black', **TT)
B.axes_labels(['Re$\\,\\Lambda$', 'Im$\\,\\Lambda$'])
B.set_axes_range(-1.25, 1.35, -0.05, 0.052)
B.set_legend_options(loc='lower right', font_size=9)

C  = line([(n, n-1) for n in Ns], color='black', linestyle='--', legend_label='$N-1$')
C += points([(Ns[i], orders[i]) for i in range(len(Ns))], size=55, color='crimson', legend_label='computed')
C += text('C. instability order $=N-1\\ \\Rightarrow$ selection', (2.95, 0.45), color='black', fontsize=13, fontweight='bold')
C.axes_labels(['$N$', 'order'])
C.set_axes_range(0.7, 5.3, -0.35, 4.4)
C.set_legend_options(loc='upper left', font_size=10)

cats = ['Sabra (real)', 'in-phase', 'mixed', 'anti-phase']
D = bar_chart(counts, width=0.7, color='steelblue')
D += line([(-0.5, Nd-1),(len(counts)-0.5, Nd-1)], color='black', linestyle='--', legend_label='$N-1=%d$'%(Nd-1))
for i,ct in enumerate(cats):
    D += text(ct, (i, -0.32), fontsize=10, color='black')
D += text('D. phase discriminator ($N=5$)', (-0.45, 4.15), color='black', **TT)
D.axes_labels(['', '#unstable'])
D.set_axes_range(-0.6, len(counts)-0.4, -0.55, 4.4)
D.set_legend_options(loc='center right', font_size=10)

ga = graphics_array([[A, B], [C, D]])
ga.save('/work/figures_sage.png', figsize=[13, 9.5], dpi=140)
ga.save('/work/figures_sage.pdf', figsize=[13, 9.5])
print('SAGE FIGS saved | orders:', orders, '| phase counts:', counts)
