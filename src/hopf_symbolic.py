"""
STEP 2b: SYMBOLIC derivation of the Hopf-bifurcation exponent x_Hopf for the inviscid Sabra
self-similar blowup, from FIRST PRINCIPLES (no web-extracted formula -- those were garbled).

Autonomous functional ODE (paper eq.13, profile is REAL, 𝒲(τ)):
    𝒲'(τ) = 𝒲 + λ^{-2} 𝒲_{2δ}𝒲_{δ} - (1+c) 𝒲_{δ}𝒲_{-δ} + c λ^2 𝒲_{-δ}𝒲_{-2δ}
    𝒲_{jδ}(τ) = 𝒲(τ + jδ),   δ = (1-x) log λ.

Idea: this autonomous equation has a CONSTANT fixed point 𝒲* (the organizing center whose Hopf
destabilization -> limit cycle -> homoclinic orbit = the blowup profile). Linearize 𝒲 = 𝒲* + w,
w = e^{ζτ}; with μ = e^{ζδ} the shift e^{jζδ}=μ^j. Hopf: a pair ζ=±iω crosses the imaginary axis.

Constant fixed point:  0 = 𝒲* + K 𝒲*^2,  K = λ^{-2} - (1+c) + c λ^2   =>  𝒲* = -1/K.
Dispersion (linearized):
    ζ = 1 + 𝒲*[ λ^{-2}(μ^2+μ) - (1+c)(μ+μ^{-1}) + c λ^2 (μ^{-1}+μ^{-2}) ].
Set ζ=iω, μ=e^{iφ}, φ=ωδ. Real & imaginary parts give a closed system; we solve it symbolically
and compare to the paper's Theorem-1 closed form.
"""
import sympy as sp

lam, c, phi, omega, delta, x = sp.symbols('lambda c phi omega delta x', positive=True, real=True)

K = lam**-2 - (1 + c) + c * lam**2
Wstar = -1 / K

# --- dispersion relation, mu = e^{i phi}; coefficients of the bracket ---
# bracket(mu) = lam^-2 (mu^2+mu) - (1+c)(mu+1/mu) + c lam^2 (1/mu + 1/mu^2)
# Real part with mu=e^{i phi}:  lam^-2(cos2φ+cosφ) - (1+c)(2cosφ) + c lam^2(cosφ+cos2φ)
# Imag part:                    lam^-2(sin2φ+sinφ) + 0           + c lam^2(-sinφ-sin2φ)
cos2, cos1, sin2, sin1 = sp.cos(2*phi), sp.cos(phi), sp.sin(2*phi), sp.sin(phi)
brk_re = lam**-2*(cos2+cos1) - (1+c)*(2*cos1) + c*lam**2*(cos1+cos2)
brk_im = lam**-2*(sin2+sin1) - c*lam**2*(sin1+sin2)        # = (lam^-2 - c lam^2)(sin2φ+sinφ)

# ζ = iω = 1 + Wstar*(brk_re + i brk_im).  Real part: 0 = 1 + Wstar*brk_re.  Imag: ω = Wstar*brk_im.
real_eq = sp.simplify(1 + Wstar*brk_re)             # = 0  -> determines φ (depends only on φ!)
imag_eq = sp.simplify(Wstar*brk_im)                 # = ω

print("=== Hopf for Sabra blowup, derived symbolically (real profile, eq.13) ===")
print("K =", sp.simplify(K), "   Wstar = -1/K =", sp.simplify(Wstar))

# --- REAL equation: reduce to a quadratic in u = cos φ ---
u = sp.symbols('u', real=True)
real_in_u = sp.expand(real_eq.rewrite(sp.cos))
real_in_u = real_in_u.subs(sp.cos(2*phi), 2*u**2 - 1).subs(sp.cos(phi), u)
real_in_u = sp.simplify(sp.numer(sp.together(real_in_u)))   # set numerator = 0
quad = sp.Poly(sp.expand(real_in_u), u)
print("\nReal part = 0  ->  quadratic in u=cos(phi):")
print("   ", quad.as_expr(), "= 0")
u_sols = sp.solve(real_in_u, u)
print("   roots u =", [sp.simplify(s) for s in u_sols])

# --- numeric evaluation at the classical Sabra point lambda=2, g=1 -> c=-1/2 ---
subs0 = {lam: 2, c: sp.Rational(-1, 2)}
print("\n--- classical Sabra: lambda=2, c=-1/2 ---")
u_vals = [complex(sp.N(s.subs(subs0))) for s in u_sols]
u_phys = [s for s in u_vals if abs(s.imag) < 1e-12 and -1 <= s.real <= 1]
u0 = u_phys[0].real
phi0 = float(sp.acos(u0))
omega0 = float(sp.N(imag_eq.subs(subs0).subs(sp.cos(2*phi), 2*u0**2-1).subs(sp.cos(phi), u0)
                                 .rewrite(sp.sin)
                                 .subs(sp.sin(2*phi), 2*sp.sin(phi)*sp.cos(phi))
                                 .subs(sp.cos(phi), u0).subs(sp.sin(phi), sp.sqrt(1-u0**2))))
delta0 = phi0 / omega0
xHopf = 1 - delta0 / float(sp.log(2))
print("   u=cos(phi) =", u0, "  phi =", phi0, "  omega =", omega0)
print("   delta_Hopf =", delta0, "  =>  x_Hopf = 1 - delta/log(lambda) =", xHopf)

# --- closed-form x_Hopf and check it matches the paper's Theorem-1 form ---
# x_Hopf = 1 - phi/(omega*log lam),  phi=acos(u),  omega=Wstar*(lam^-2-c lam^2)*sin(phi)*(1+2u)
omega_sym = Wstar*(lam**-2 - c*lam**2)*sp.sqrt(1-u**2)*(1+2*u)
xHopf_sym = 1 - sp.acos(u)/(omega_sym*sp.log(lam))
print("\nClosed form: x_Hopf = 1 - acos(u) / [ Wstar*(lam^-2 - c lam^2)*(1+2u)*sqrt(1-u^2)*log(lam) ]")
print("   prefactor 1/[Wstar*(lam^-2-c lam^2)] =", sp.simplify(1/(Wstar*(lam**-2-c*lam**2))))
# paper Theorem-1 prefactor:
paper_pref = (lam**2-1)*(1-c*lam**2)/((1-c*lam**4))
print("   paper Thm-1 prefactor (lam^2-1)(1-c lam^2)/(1-c lam^4) =", sp.simplify(paper_pref))
print("   prefactors equal? ", sp.simplify(1/(Wstar*(lam**-2-c*lam**2)) - paper_pref) == 0)
xH_check = float(sp.N(xHopf_sym.subs(subs0).subs(u, u0)))
print("   x_Hopf (closed form, numeric) =", xH_check)
