# sabra-blowup-selection

Code accompanying the paper **"Instability order and the selection mechanism of self-similar blowup in
the Sabra shell model, and a family-type dichotomy of blowup universality"** (C. Marín, 2026).

The inviscid Sabra shell model blows up in finite time through a self-similar profile that is *non-unique*
(an $N$-bump family, Campolina–Simonnet–Thalabard 2025). This code computes the one-bump profile to machine
precision, its renormalized-time stability spectrum, and — via weak pulse interaction — shows the $N$-bump
profile has **instability order $N-1$**, so only the one-bump profile is a stable attractor (the selection
mechanism). It also reproduces the Hopf exponent two independent ways and tests a cross-equation
clustering-vs-spreading dichotomy.

## What each script computes (`src/`)

| Script | Result |
|---|---|
| `sabra_blowup.py` | inviscid Sabra DNS; reproduces the attracting exponent $x\approx0.281$ (front-speed) |
| `profile_collapse.py` | self-similarity check (profile collapse) |
| `extract_profile_renorm.py` | extract the profile in the renormalized frame |
| `sabra_profile_newton3.py` | **connecting-orbit Newton → 1-bump profile to machine precision** ($x\to0.281$) |
| `hopf_symbolic.py` | **closed-form Hopf exponent** $x_{\rm Hopf}=0.3665$ (sympy) |
| `hierarchy.py` | Hopf via the truncated differential-approximation hierarchy ($M=8\Rightarrow0.3665$) |
| `sabra_spectrum.py` | **1-bump stability spectrum** (trivial modes + golden-ratio phase mode; order 0) |
| `pulse_interaction.py` | **instability order $=N-1$** ($N=1..5$) → selection |
| `deflated_newton.py` | deflated-Newton diagnostics for the $N$-bump family |
| `goy_blowup.py` | GOY consistency check ($x_{\rm GOY}\approx0.281$, same class) |
| `sabra_dynrescale.py` | dynamic-rescaling relaxation (auxiliary) |
| `figures_sage.py`, `figures_classes_sage.py`, `figures_family_sage.py` | paper figures (run under SageMath) |

## Reproduce

```bash
pip install -r requirements.txt
python src/sabra_profile_newton3.py   # -> x≈0.281, residual ~1e-16 (1-bump profile)
python src/hopf_symbolic.py           # -> x_Hopf = 0.36653 (closed form)
python src/sabra_spectrum.py          # -> 1-bump: instability order 0 (stable)
python src/pulse_interaction.py       # -> order(N-bump) = N-1, N=1..5
python src/goy_blowup.py              # -> GOY x≈0.281 (same real-pulse class)
```

Figures are produced with SageMath (e.g. via the `sagemath/sagemath` Docker image):
```bash
sage src/figures_sage.py
```

## Requirements
Python 3 with `numpy`, `scipy`, `sympy`, `matplotlib` (see `requirements.txt`). Figures additionally use
SageMath. No GPU or special hardware needed; all computations run in seconds to a few minutes on a laptop.

## Note
This work was developed with the assistance of an AI research assistant; all derivations and computations
were verified by the author, who takes full responsibility for the content. See the accompanying paper for
the full AI-assistance disclosure.

## License
MIT (code). The accompanying manuscript is © the author.
