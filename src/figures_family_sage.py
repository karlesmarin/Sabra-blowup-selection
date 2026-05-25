#!/usr/bin/env sage
# N-bump family profiles, drawn HONESTLY as weakly-coupled bound states of the one-bump pulse
# (the weak-interaction limit x_N -> x_1; clean distinct homoclinics-to-0 do not exist, see paper).
from sage.all import *
import numpy as np, sys
sys.path.insert(0, '/work/solver')
from deflated_newton import bump   # interpolatable 1-bump shape W*(s), centered at peak

s = np.linspace(-16, 6, 1400)
sep = 5.0
cols = ['navy', 'crimson', 'green', 'darkorange']

G = Graphics()
for k, N in enumerate([1, 2, 3, 4]):
    centers = (np.arange(N) - (N - 1) / 2.0) * sep
    W = np.zeros_like(s)
    for cc in centers:
        W += np.array([bump(float(sv - cc)) for sv in s])
    off = k * 1.05                       # vertical offset to stack
    G += line(list(zip(s.tolist(), (W + off).tolist())), color=cols[k], thickness=1.6,
              legend_label='$N=%d$ (order %d)' % (N, N - 1))
    G += line([(-16, off), (6, off)], color='gray', thickness=0.3)
    G += text('$N=%d$' % N, (-15.0, off + 0.32), color=cols[k], fontsize=12, horizontal_alignment='left')

G += text('N-bump family: bound states of the 1-bump pulse (weak-interaction limit $x_N\\!\\to\\!x_1$)',
          (-15.5, 4.55), color='black', fontsize=13, fontweight='bold', horizontal_alignment='left')
G.axes_labels(['$s=(1-x)\\log\\eta$', '$W(s)$ (offset by $N$)'])
G.set_axes_range(-16, 6, -0.4, 4.8)
G.set_legend_options(loc='upper right', font_size=10)
G.save('/work/figures_family.png', figsize=[11, 7], dpi=140)
G.save('/work/figures_family.pdf', figsize=[11, 7])
print('FAMILY FIG saved (N=1..4, sep=%.1f)' % sep)
