#!/usr/bin/env sage
# Figure 2 (advanced): the two-class dichotomy + the phase discriminator, SageMath native graphics.
from sage.all import *
import numpy as np

TT = dict(fontsize=13, fontweight='bold', horizontal_alignment='left')

# ---------- Panel L: rate vs instability order (spread vs cluster) ----------
ns = list(range(0, 7))
# distinct-profile class: reciprocal-affine law (Euler-boundary), lambda_n = 1/(1.4187 n + 1.0863) + 1
euler = [1.0/(1.4187*n + 1.0863) + 1.0 for n in ns]
# multi-pulse class: Sabra exponents cluster at x_1 ~ 0.281 (degenerate)
sabra = [0.281 for n in ns]
L1  = line(list(zip(ns, euler)), color='crimson', thickness=1.5)
L1 += points(list(zip(ns, euler)), color='crimson', size=45, legend_label='distinct-profile (Euler/IPM): SPREADS')
L1 += line(list(zip(ns, sabra)), color='teal', thickness=1.5, linestyle='--')
L1 += points(list(zip(ns, sabra)), color='teal', size=45, legend_label='multi-pulse (Sabra): CLUSTERS')
L1 += text('Left: rate vs instability order', (0.0, 2.18), color='black', **TT)
L1.axes_labels(['instability order $n$', 'exponent $\\lambda_n$ / $x_N$'])
L1.set_axes_range(-0.3, 6.3, 0.0, 2.25)
L1.set_legend_options(loc='upper right', font_size=9)

# ---------- Panel R: complex Lambda-plane — real-symmetric vs complex Toda ----------
def lap(N):
    M = np.zeros((N, N))
    for i in range(N):
        M[i, i] = 2.0
        if i > 0: M[i, i-1] = -1.0
        if i < N-1: M[i, i+1] = -1.0
    return M
Nm = 6
# rigid (real) pulse -> real symmetric interaction -> real eigenvalues (on the axis)
ev_real = np.linalg.eigvalsh(lap(Nm)) - 2.0   # center for display
# phase pulse -> non-Hermitian complex Toda (illustrative): complex diagonal + real coupling
T = lap(Nm).astype(complex)
for i in range(Nm):
    T[i, i] = 0.0 + 1j*0.55*(i - (Nm-1)/2.0)   # complex "velocities"
ev_toda = np.linalg.eigvals(T)
R  = line([(0,-1.8),(0,1.8)], color='gray', thickness=0.5)
R += line([(-2.2,0),(2.2,0)], color='gray', thickness=0.5)
R += points([(float(e),0.0) for e in ev_real], color='teal', size=55, legend_label='rigid pulse: real-symmetric (on axis)')
R += points([(float(e.real),float(e.imag)) for e in ev_toda], color='crimson', size=55, marker='D', legend_label='phase pulse: complex Toda (off axis)')
R += text('Right: phase discriminator (complex $\\Lambda$-plane)', (-2.15, 1.95), color='black', **TT)
R.axes_labels(['Re$\\,\\Lambda$', 'Im$\\,\\Lambda$'])
R.set_axes_range(-2.3, 2.3, -2.0, 2.15)
R.set_legend_options(loc='lower right', font_size=9)

ga = graphics_array([[L1, R]])
ga.save('/work/figures_classes.png', figsize=[13, 5.2], dpi=140)
ga.save('/work/figures_classes.pdf', figsize=[13, 5.2])
print('FIG2 saved | euler:', [round(v,3) for v in euler], '| real ev:', [round(float(e),2) for e in ev_real], '| toda |Im| max:', round(float(max(abs(ev_toda.imag))),2))
