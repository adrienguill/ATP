"""
=============================================================================
ATP Practical 11 - Population balance equations: DSM and QMOM
PRESENTER VERSION: full code, every blank filled, commented for teaching
=============================================================================

Instructor copy, not for students.

The code is the notebook's, section by section, with:
  - every guided blank filled in, the solution marked  >>> BLANK (Sec. N) <<<
  - comments on what each line does and why
  - references:
      [Note 5, Sec. X]  Cuoci's course note on PBEs (what students saw in class)
      [Guide X.Y]       ATP_Practicals_11_SCIENCE_GUIDE.pdf
      [P1], [P2], ...   earlier practicals of this course
  - "SAY:" lines: one-sentence messages worth saying out loud
  - the exercise solutions, at the end of each section, behind a switch
    (RUN_EXERCISES); off by default so that the main script runs quickly.

Units throughout: radius in um, time in s, number densities per cm3.
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, trapezoid
from math import factorial
import time

RUN_EXERCISES = False      # True: also run the exercise solutions of each section


# =============================================================================
# SECTION 1 - THE SIZE DISTRIBUTION AND ITS MOMENTS        (~15 min)
# [Note 5, Sec. 3.2 and 9.2]  [Guide 3.2, 11]
# =============================================================================
#
# The state of the population is the number density function f(r, t):
#   f dr = number of particles per cm3 with a radius between r and r + dr.
# Units of f: #/(um cm3). It is a DENSITY along the radius axis, not a count.
#
# SAY: "f(5) = 0.134 is not the number of 5 um particles. That number is
#       zero. Only an interval holds particles: integrate f over it."
#
# Physical analogy: f / mu_0 is a probability density of the radius.

# --- initial distribution: f0(r) = a r^2 exp(-b r), a gamma distribution
#     [Guide 3.2]. Shape 3, scale 1/b.
#     b sets the SIZE: peak at 2/b = 3.33 um, mean 3/b = 5 um, sigma sqrt(3)/b.
#     a sets the NUMBER: mu_0 = 2a/b^3. Cuoci chose a = b^3/2 so that mu_0 = 1.
#     The exponent 2 sets the SHAPE: sigma/mean = 1/sqrt(3) whatever a and b.
a = 0.108        # [1/(um^3 cm^3)]  (units chosen so that f is in #/(um cm3))
b = 0.60         # [1/um]

# --- growth law: Rdot = dr/dt = kG / r  (diffusion-controlled growth)
#     [Guide 3.1]: quasi-steady diffusion to a sphere gives the mass flow
#     m_dot = 4 pi r D (c_inf - c_sat); the particle side gives
#     m_dot = rho_p 4 pi r^2 Rdot; equating: Rdot = D (c_inf - c_sat)/rho_p / r.
#     kG = D (c_inf - c_sat)/rho_p ~ 1e-9 m2/s * 1e-3 = 1 um2/s.
#     For cloud droplets (r dr/dt = G S), kG = 0.78 um2/s is S ~ 0.7 %.
#     SAY: "the mass flow grows like r, but it is spread over a surface that
#           grows like r^2: small particles grow faster in radius."
kG = 0.78        # growth constant [um^2/s]
tf = 20.0        # final time [s]

rmax = 30.0                        # domain [0, rmax] um; f0(30) ~ 1e-6, negligible
r = np.linspace(0, rmax, 3001)     # fine grid: plots and trapezoid integrals only
                                   # (the DSM has its own, coarser grid)


def f0(r):
    """Initial number density function [#/(um cm3)]."""
    return a * r**2 * np.exp(-b * r)
    # The r^2 factor matters for the boundary condition [Guide 2.2]:
    # the flux at r = 0 is Rdot*f = (kG/r) * a r^2 ... = kG a r -> 0,
    # so "no particle enters at r = 0" holds automatically even though
    # Rdot itself diverges at r = 0.


def Rdot(kG, r):
    """Diffusion-controlled growth rate dr/dt [um/s]."""
    return kG / r
    # Plays the role of the velocity u of Practical 1, along the radius axis.
    # Never evaluate it at r = 0 (division by zero): the DSM avoids face 0.


def mu_initial(k):
    """Closed-form moments of f0 (gamma distribution), integer k >= -2."""
    return a * factorial(k + 2) / b**(k + 3)
    # mu_k(0) = int a r^(k+2) e^(-br) dr = a (k+2)! / b^(k+3)
    # k = -1: a/b^2 = 0.300 (finite). k = -3 would need (-1)!: mu_-3 diverges,
    # the reason the moment chain cannot be continued downward [Guide 5.2].


plt.figure(figsize=(7, 4))
plt.plot(r, f0(r))
plt.xlabel("radius r [um]")
plt.ylabel("f [#/(um cm3)]")
plt.title("initial size distribution")
plt.show()


def moment(r, f, k):
    """k-th moment of f sampled on the grid r, by the trapezoid rule."""
    # >>> BLANK (Sec. 1) <<<
    return trapezoid(r**k * f, r)
    # mu_k = int_0^inf r^k f dr  [Note 5, Sec. 9.2]
    # Note: r**0 at r = 0 is 1 in NumPy (0**0 = 1), so mu_0 is fine.
    # np.trapz was removed in NumPy 2: trapezoid comes from SciPy.


def mean_sigma(mu0, mu1, mu2):
    """Mean radius and standard deviation from the first three moments."""
    mean = mu1 / mu0
    return mean, np.sqrt(mu2 / mu0 - mean**2)
    # sigma^2 = <r^2> - <r>^2 = mu2/mu0 - (mu1/mu0)^2: only moments are needed.
    # SAY: "this is why moments matter: the engineering quantities (number,
    #       mean, spread, surface, volume) are all moments or ratios of moments."
    #       Physical meaning: mu0 number, mu1/mu0 mean radius, 4 pi mu2 total
    #       surface, 4/3 pi mu3 total volume, d32 = 2 mu3/mu2 Sauter diameter.


mu_num = [moment(r, f0(r), k) for k in range(4)]
for k in range(4):
    print(f"mu_{k}:  trapezoid = {mu_num[k]:9.4f}   closed form = {mu_initial(k):9.4f}")
mean0, sigma0 = mean_sigma(*mu_num[:3])
print(f"mean radius = {mean0:.3f} um, sigma = {sigma0:.3f} um   (check: 5.000 and 2.887)")
# Expected: mu_0 = 1, mu_1 = 5, mu_2 = 33.333, mu_3 = 277.78.

# Answers to the markdown questions of Section 1:
#   f0(5) = 0.108 * 25 * e^-3 = 0.134 #/(um cm3): particles per cm3 per um of
#   radius interval around 5 um. Between 4 and 6 um: quad(f0, 4, 6) = 0.267/cm3.
if RUN_EXERCISES:
    print("particles between 4 and 6 um:", quad(f0, 4, 6)[0], "per cm3  (0.267)")


# =============================================================================
# SECTION 2 - THE EXACT SOLUTION                            (~20 min)
# [Note 5, Sec. 5.4 and 11.4]  [Guide 4, 12]
# =============================================================================
#
# The PBE here: df/dt + d(Rdot f)/dr = 0.  It is the advection equation of
# Practical 1 with x -> r, u -> Rdot, C -> f  [Guide 2.1].
#
# Particle paths (characteristics) [Guide 4.1]:
#   dr/dt = kG/r  ->  r dr = kG dt  ->  r^2 = r0^2 + 2 kG t
#   Every particle gains the SAME squared radius (31.2 um^2 after 20 s).
#   A 2 um particle reaches 5.93 um (+3.93); a 10 um one reaches 11.45 (+1.45).
#
# SAY (before running): "wider or narrower?" Most students say wider
#   (a semester of diffusion). The answer is narrower: small particles catch
#   up with the large ones. Opposite of diffusion.
#
# Note 5 Sec. 11.4 solves constant growth (straight characteristics, f
# constant along them). Here: curved characteristics AND f changes along them.

t_plot = np.linspace(0, tf, 201)
plt.figure(figsize=(7, 4))
for r0 in [0, 1, 2, 4, 6, 8, 10, 15]:
    plt.plot(t_plot, np.sqrt(r0**2 + 2*kG*t_plot), "k", lw=1)
    plt.text(tf + 0.3, np.sqrt(r0**2 + 2*kG*tf), f"{r0}", va="center")
plt.xlim(0, tf + 2)
plt.xlabel("time [s]")
plt.ylabel("radius r [um]")
plt.title("particle paths, labelled by the initial radius r0 [um]")
plt.show()
# The bottom curve (r0 = 0) bounds everything: after t, nothing is smaller
# than sqrt(2 kG t) = 5.59 um at 20 s.

# Density along the paths [Guide 4.2]:
#   no particle created or destroyed -> f(r,t) dr = f0(r0) dr0
#   at fixed t, r dr = r0 dr0 -> dr0/dr = r/r0 -> f(r,t) = (r/r0) f0(r0)
#   The factor r/r0 > 1 is a Jacobian: the paths converge, the same particles
#   are squeezed into a smaller dr, so the density rises (curve gets taller).


def f_exact(r, t, kG=kG):
    """Exact number density function at time t, by the method of characteristics."""
    # >>> BLANK (Sec. 2) <<<
    r = np.asarray(r, dtype=float)
    r0_sq = r**2 - 2*kG*t                  # initial radius (squared) of the
                                           # particle now at r
    f = np.zeros_like(r)                   # default: empty region, f = 0
    inside = r0_sq > 0                     # only where a particle can come from
    r0 = np.sqrt(r0_sq[inside])
    f[inside] = r[inside] / r0 * f0(r0)    # Jacobian r/r0 times the initial density
    return f
    # Accept also the short gamma-specific form:
    #   r0 = np.sqrt(np.clip(r**2 - 2*kG*t, 0, None)); return a*r*r0*np.exp(-b*r0)
    # (zero automatically where r0 = 0, but only because f0(0) = 0).
    # Common mistake: np.where(cond, r/r0*f0(r0), 0) still divides everywhere
    # -> divide-by-zero warnings (the result itself is correct).


t_snap = [0, 5, 10, 20]
plt.figure(figsize=(7, 4))
for t in t_snap:
    plt.plot(r, f_exact(r, t), label=f"t = {t} s")
plt.axvline(np.sqrt(2*kG*tf), color="gray", ls=":", lw=1)
plt.xlabel("radius r [um]")
plt.ylabel("f [#/(um cm3)]")
plt.title("exact solution (dotted: sqrt(2 kG t) at 20 s)")
plt.legend()
plt.show()

print(f"mu_0 at t = 20 s (trapezoid): {moment(r, f_exact(r, tf), 0):.4f}   (check: 1.000)")
# Questions: "where did the small particles go?" (they grew; nothing below
# 5.59 um) and "why taller?" (same area, narrower interval: the Jacobian).


# Exact moments [Guide 4.3]: same change of variables, integral over r0:
#   mu_k(t) = int f0(r0) (r0^2 + 2 kG t)^(k/2) dr0
# Better than integrating f_exact on the grid (the 2025 scripts did that):
# no grid error, no trouble with the sqrt edge of the empty region.
def exact_moment(k, t, kG=kG):
    """Exact k-th moment at time t (any real k), integrated over the initial radii."""
    return quad(lambda r0: f0(r0) * (r0**2 + 2*kG*t)**(k/2), 0, np.inf)[0]
    # Works for k = -1 too (needed in Section 5, exercise 3).


t_ref = np.linspace(0, tf, 81)        # common output times for every method
mu_ex = np.array([[exact_moment(k, t) for t in t_ref] for k in range(3)])
mean_ex, sigma_ex = mean_sigma(*mu_ex)

print(f"t =  0 s: mean = {mean_ex[0]:.4f} um, sigma = {sigma_ex[0]:.4f} um")
print(f"t = 20 s: mean = {mean_ex[-1]:.4f} um, sigma = {sigma_ex[-1]:.4f} um   (check: 7.7643 and 2.0613)")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(t_ref, mu_ex[0])
axes[0].set_ylim(0, 1.2)
axes[0].set_ylabel("mu_0 [#/cm3]")
axes[1].plot(t_ref, mean_ex)
axes[1].set_ylabel("mean radius [um]")
axes[2].plot(t_ref, sigma_ex)
axes[2].set_ylabel("sigma [um]")
for ax in axes:
    ax.set_xlabel("time [s]")
plt.tight_layout()
plt.show()
# SAY: "mean 5.0 -> 7.76 um, sigma 2.89 -> 2.06 um. This is why an operator
#       who wants uniform crystals prefers slow, diffusion-limited growth."
# Reach [Guide 12]: same maths with kG < 0 is droplet evaporation, the
# d^2-law of combustion.


# =============================================================================
# SECTION 3 - THE DISCRETE SECTIONAL METHOD                 (~35 min)
# [Note 5, Sec. 17.7, 21-23]  [Guide 6, 13]
# =============================================================================
#
# Sections [r_i, r_i+1], unknowns N_i = int_{r_i}^{r_i+1} f dr [Note 5, eq. 7].
# Integrating the PBE over a section is EXACT [Guide 6.1]:
#   dN_i/dt = F_i - F_i+1,   F_i = Rdot(r_i) f(r_i)   (particles/cm3/s crossing face i)
# but UNCLOSED (needs f at the faces). Closure [Note 5, Sec. 23.3]:
#   f uniform in each section: f ~ N_i / dr   (cell average)
#   face value taken UPSTREAM (left, since Rdot > 0): F_i+1 = Rdot(r_i+1) N_i/dr
# = the upwind / BDS scheme of Practical 1 [Guide 6.2], and Note 5 Sec. 17.7's
# B_i = G_i-1 N_i-1 / dv_i-1 ("simple upwind discretization").
#
# Boundaries [Guide 2.2]: F_0 = 0 (no nucleation: nothing enters at r = 0);
# F_M = 0 (closed end: particles reaching the last section stay there).


def dsm_rhs(t, N, edges, kG):
    """Right-hand side dN_i/dt of the sectional method, pure growth."""
    dr = np.diff(edges)              # section widths (M values)
    F = np.zeros(len(edges))         # one flux per face (M+1 values), F[0] = F[-1] = 0
    # >>> BLANK (Sec. 3) <<<
    F[1:-1] = Rdot(kG, edges[1:-1]) * N[:-1] / dr[:-1]
    #   face i (i = 1..M-1) sits between section i-1 (left) and i (right);
    #   upwind: f at the face = N[i-1]/dr[i-1], the section on the LEFT.
    #   edges[0] = 0 is never used: no division by zero in Rdot.
    return F[:-1] - F[1:]
    #   section i: inflow through its left face F[i], outflow through F[i+1].
    # Loop version, equally fine for students:
    #   for i in range(1, len(edges) - 1):
    #       F[i] = Rdot(kG, edges[i]) * N[i-1] / dr[i-1]
    # Common mistakes: Rdot at r = 0 (inf*0 = nan); downwind value (unstable);
    # forgetting the closed end (mu_0 leaks).


def dsm_initial(edges):
    """Number of particles in each section at t = 0."""
    return np.array([quad(f0, edges[i], edges[i+1])[0] for i in range(len(edges) - 1)])
    # Exact integral of f0 per section: no initialization error.
    # The sum is 0.999997: the 3e-6 missing is the tail of f0 beyond 30 um,
    # e^-18 (1 + 18 + 162) ~ 2.8e-6, cut once here [Guide 6.2].


def dsm_moment(N, edges, k):
    """k-th moment (k >= 0) of the reconstruction f = N_i/dr, uniform in each section.
    Works for one state N (M values) or for a whole solution sol.y (M x times)."""
    dr = np.diff(edges)
    c = (edges[1:]**(k + 1) - edges[:-1]**(k + 1)) / ((k + 1) * dr)
    return c @ N
    # Each section contributes (N_i/dr) * int r^k dr over the section.
    # c @ N: one dot product per time if N is a matrix (sections x times).


def run_dsm(M, t_eval, method="BDF"):
    edges = np.linspace(0, rmax, M + 1)
    sol = solve_ivp(dsm_rhs, [0, tf], dsm_initial(edges), method=method, t_eval=t_eval,
                    args=(edges, kG), rtol=1e-8, atol=1e-12)
    return edges, sol
    # Method of lines: the PBE becomes M ODEs, integrated by solve_ivp.
    # Practical 1 marched the same scheme with explicit Euler by hand.
    # BDF = backward differentiation formula: implicit, multistep, order 1-5,
    # BDF1 = implicit Euler [P1]; MATLAB's ode15s is the same family [P6, P7].
    # Tight tolerances so that the time error stays far below the
    # discretization error (otherwise the grid study flattens at large M).


M = 100
t0 = time.time()
edges, sol_dsm = run_dsm(M, t_ref)
print(f"DSM, M = {M}: {time.time() - t0:.2f} s, {sol_dsm.nfev} right-hand-side evaluations")

mu_dsm = np.array([dsm_moment(sol_dsm.y, edges, k) for k in range(3)])
mean_dsm, sigma_dsm = mean_sigma(*mu_dsm)
print(f"mu_0:  t = 0: {mu_dsm[0, 0]:.6f}   t = 20 s: {mu_dsm[0, -1]:.6f}")
print(f"t = 20 s: mean  = {mean_dsm[-1]:.4f} um   (exact {mean_ex[-1]:.4f})")
print(f"          sigma = {sigma_dsm[-1]:.4f} um   (exact {sigma_ex[-1]:.4f})")
# Expected: mu_0 identical at 0 and 20 s (telescoping fluxes, closed ends).
# Mean within ~0.1 % (2025 MATLAB gave 7.7691 with another reconstruction).
# sigma TOO LARGE: numerical diffusion D_num ~ Rdot dr/2 = kG dr/(2r)
# widens the curve while the physics narrows it [Guide 6.3, Note 5 Sec. 17.7, 26.1].

centers = 0.5 * (edges[1:] + edges[:-1])
dr = np.diff(edges)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for t in t_snap:
    j = np.argmin(np.abs(t_ref - t))
    line, = axes[0].plot(r, f_exact(r, t), lw=1)
    axes[0].step(centers, sol_dsm.y[:, j] / dr, where="mid", color=line.get_color(), label=f"t = {t} s")
    # step(where="mid"): draws the piecewise-constant reconstruction N_i/dr,
    # which is exactly what the DSM assumes inside each section.
axes[0].set_xlabel("radius r [um]")
axes[0].set_ylabel("f [#/(um cm3)]")
axes[0].set_title(f"thin: exact, steps: DSM, M = {M}")
axes[0].legend()

axes[1].plot(t_ref, mean_ex, "k", label="exact")
axes[1].plot(t_ref, mean_dsm, "--", label="DSM")
axes[1].set_ylabel("mean radius [um]")
axes[2].plot(t_ref, sigma_ex, "k", label="exact")
axes[2].plot(t_ref, sigma_dsm, "--", label="DSM")
axes[2].set_ylabel("sigma [um]")
for ax in axes[1:]:
    ax.set_xlabel("time [s]")
    ax.legend()
plt.tight_layout()
plt.show()

# Why BDF [Guide 6.4]: the DSM system is linear, dN/dt = A N, A lower
# bidiagonal -> eigenvalues = diagonal = -kG / (r_i+1 dr).
#   fastest: first section, |lambda|max = kG/dr^2  (8.7 1/s at M=100, 139 at M=400)
#   stiffness ratio = M
#   CFL reading: Rdot dt/dr <= 1 with Rdot = kG/dr -> dt <= dr^2/kG
# SAY: "an advection problem with a diffusion-like stability limit, because
#       the velocity itself grows like 1/dr near the origin."

if RUN_EXERCISES:
    # --- Exercise 3.1: grid study [P2 skill]. Expected slope ~1 (first order).
    Ms = [25, 50, 100, 200, 400]
    err_mean, err_sigma = [], []
    for Mg in Ms:
        e, s = run_dsm(Mg, [0, tf])
        mg, sg = mean_sigma(*[dsm_moment(s.y[:, -1], e, k) for k in range(3)])
        err_mean.append(abs(mg - mean_ex[-1]) / mean_ex[-1])
        err_sigma.append(abs(sg - sigma_ex[-1]) / sigma_ex[-1])
    drs = rmax / np.array(Ms)
    plt.loglog(drs, err_mean, "o-", label="mean")
    plt.loglog(drs, err_sigma, "s-", label="sigma")
    plt.loglog(drs, err_sigma[2] * drs / drs[2], "k:", label="slope 1")
    plt.xlabel("dr [um]"); plt.ylabel("relative error at 20 s"); plt.legend(); plt.show()
    print("slopes (mean, sigma):",
          np.polyfit(np.log(drs), np.log(err_mean), 1)[0],
          np.polyfit(np.log(drs), np.log(err_sigma), 1)[0])
    # If the mean curve is irregular (partial error cancellation), read sigma.

    # --- Exercise 3.2: M = 25 profile. Lower, wider peak; f > 0 below 5.59 um
    #     where the exact solution is empty; sharp edge smeared into a ramp.
    #     All numerical diffusion, as in Practical 1.
    e25, s25 = run_dsm(25, [0, tf])
    plt.plot(r, f_exact(r, tf), "k", label="exact")
    plt.step(0.5*(e25[1:] + e25[:-1]), s25.y[:, -1] / np.diff(e25), where="mid", label="DSM, M = 25")
    plt.xlabel("radius r [um]"); plt.ylabel("f at 20 s"); plt.legend(); plt.show()

    # --- Exercise 3.3 (optional): RK45 vs BDF. RK45 step ~ 2.8/|lambda|max,
    #     so its nfev grows ~M^2 once stability binds; BDF set by accuracy.
    #     BDF nfev includes ~M evaluations per finite-difference Jacobian:
    #     passing jac= (constant matrix) or jac_sparsity= removes them [P7].
    for Mg in [100, 400]:
        for method in ["RK45", "BDF"]:
            t0 = time.time()
            e, s = run_dsm(Mg, [0, tf], method=method)
            print(f"M = {Mg:3d}, {method:4s}: nfev = {s.nfev:6d}, {time.time() - t0:.2f} s")
        print(f"   kG/dr^2 = {kG / (rmax/Mg)**2:.1f} 1/s")


# =============================================================================
# SECTION 4 - MOMENT EQUATIONS AND CLOSURE                  (~15 min, on paper)
# [Note 5, Sec. 9.3, 9.4, 24]  [Guide 5, 14]
# =============================================================================
#
# Multiply the PBE by r^k, integrate over r, integrate by parts:
#   int r^k d(Rdot f)/dr dr = [r^k Rdot f]_0^inf - k int r^(k-1) Rdot f dr
# The bracket vanishes: f decays at infinity; at r = 0, kG r^(k-1) f -> 0
# since f0 ~ r^2 (and f = 0 near 0 for t > 0). Hence [Note 5, Sec. 9.3]:
#   d mu_k/dt = k int r^(k-1) Rdot f dr = k kG mu_(k-2)   (Rdot = kG/r)
#
#   k=0: d mu0/dt = 0            number conserved
#   k=1: d mu1/dt = kG mu_-1      NEEDS mu_-1: not transported  <-- closure problem
#   k=2: d mu2/dt = 2 kG mu0      closed: mu2(t) = mu2(0) + 2 kG mu0 t
#   k=3: d mu3/dt = 3 kG mu1      closed only if mu1 is known
#   k=4: d mu4/dt = 4 kG mu2      closed
# Even moments: closed chain from mu0. Odd moments: chain from mu_-1.
# Transporting mu_-1 does not help: it needs mu_-3, infinite at t = 0 [Guide 5.2].
#
# General pattern [Guide 5.2 table]: Rdot = kG r^p -> d mu_k/dt = k kG mu_(k+p-1)
#   p = 0 (constant growth) closed, p = 1 closed, p = -1 (here) half closed,
#   p = 2 upward chain (Note 5 Sec. 9.4's generic case).
#   "Closed or not" is decided by the PHYSICS of the rate law, not the numerics.
#
# SAY: "same structure as RANS: averaging Navier-Stokes produces u'u', which is
#       not one of the averaged unknowns. Integrating the PBE produces mu_-1."

m2_line = mu_initial(2) / mu_initial(0) + 2 * kG * t_ref      # integrated k = 2 equation

plt.figure(figsize=(7, 4))
plt.plot(t_ref, m2_line, "k", label="k = 2 moment equation")
plt.plot(t_ref, mu_ex[2] / mu_ex[0], "--", label="exact moments")
plt.plot(t_ref, mu_dsm[2] / mu_dsm[0], ":", label=f"DSM, M = {M}")
plt.xlabel("time [s]")
plt.ylabel("mu_2 / mu_0 [um2]")
plt.legend()
plt.show()

print(f"mu_2/mu_0 at 20 s: moment equation {m2_line[-1]:.3f}, exact {mu_ex[2, -1]/mu_ex[0, -1]:.3f}, "
      f"DSM {mu_dsm[2, -1]/mu_dsm[0, -1]:.3f}")
# Hand value: 33.333 + 2*0.78*20 = 64.533 um^2. Since mu2/mu0 = mean^2 + sigma^2,
# any method's (mean, sigma) can be checked against it [Guide 5.3].
# The DSM is slightly off: it does not satisfy the discrete k=2 equation exactly.

# Bounds on the mean, no simulation [Guide 5.3]:
# >>> BLANK (Sec. 4) <<<
r_upper = np.sqrt(mu_initial(2) / mu_initial(0) + 2 * kG * tf)
#   variance >= 0 -> mean <= sqrt(mu2/mu0) at 20 s = sqrt(64.533) = 8.033
#   (common mistake: using mu2/mu0 at t = 0 -> 5.77, wrong time)
r_lower = np.sqrt((mu_initial(1) / mu_initial(0))**2 + 2 * kG * tf)
#   r0 -> sqrt(r0^2 + 2 kG t) is convex -> Jensen: mean of final radii >= final
#   radius of the mean particle = sqrt(25 + 31.2) = 7.497.
#   = the "one average particle" (monodisperse) model = QMOM with N = 1.

print(f"{r_lower:.3f} <= {mean_ex[-1]:.4f} <= {r_upper:.3f}   (check: 7.497 and 8.033)")


# =============================================================================
# SECTION 5 - THE QUADRATURE METHOD OF MOMENTS              (~35 min)
# [Note 5, Sec. 25, 26.1]  [Guide 7, 15]
# =============================================================================
#
# Idea [Guide 7.1]: f ~ sum_i w_i delta(r - xi_i), N nodes xi_i, N weights w_i,
# chosen so that sum_i w_i xi_i^k = mu_k for k = 0..2N-1.
# 2N unknowns for 2N moments = Gaussian quadrature with f as the weight:
# exact for any polynomial up to degree 2N-1 [Guide 7.2, Note 5 Sec. 25.3].
# Then any integral -> sum over nodes, including mu_-1 ~ sum w_i/xi_i.
#
# Two-node example by hand [Guide 7.3]: m = 1, 5, 33.33, 277.8.
#   nodes = roots of P2 = xi^2 + c1 xi + c0, orthogonal to 1 and xi w.r.t. f:
#   m2 + c1 m1 + c0 = 0,  m3 + c1 m2 + c0 m1 = 0  ->  c1 = -13.33, c0 = 33.33
#   -> xi = 3.33 and 10.0 um, weights 0.75 and 0.25.
# SAY: "for any integral of a cubic or less, f0 behaves EXACTLY like 75 % of
#       particles at 3.33 um and 25 % at 10 um."


def moment_inversion(m):
    """Weights and nodes of the N-point Gauss quadrature of the 2N moments m
    (product-difference algorithm, Gordon 1968)."""
    # Given complete to students. Line by line: [Guide 7.5].
    m = np.asarray(m, dtype=float)
    N = len(m) // 2
    mn = m / m[0]
    # Normalize by the CURRENT mu_0 [Guide 7.6]: PD assumes m0 = 1. Doing it
    # here, at every call, makes Section 7 (mu_0 grows) safe. The 2025 MATLAB
    # script normalized once with the initial mu_0: fine only if mu_0 is constant.

    # Step 1: (2N+1)x(2N+1) array P. Column 0: 1 then zeros.
    #         Column 1: moments with alternating signs.
    P = np.zeros((2*N + 1, 2*N + 1))
    P[0, 0] = 1.0
    P[:2*N, 1] = (-1.0)**np.arange(2*N) * mn[:2*N]
    # Step 2: the "product-difference" rule fills the other columns,
    #         each one entry shorter than the previous one.
    for j in range(2, 2*N + 1):
        for i in range(2*N + 1 - j):
            P[i, j] = P[0, j-1] * P[i+1, j-2] - P[0, j-2] * P[i+1, j-1]

    # Step 3: continued-fraction coefficients from the first row.
    alpha = np.zeros(2*N)
    for i in range(1, 2*N):
        alpha[i] = P[0, i+1] / (P[0, i] * P[0, i-1])

    # Step 4: Jacobi matrix (symmetric tridiagonal) [Guide 7.4].
    #         For N = 2: diag = (5, 8.333), offdiag = 2.887: mean, sigma...
    #         deeper entries carry skewness, flatness.
    #         Note 5 writes the off-diagonal as sqrt(b_j): notation trap.
    diag = np.array([alpha[2*i] + alpha[2*i + 1] for i in range(N)])
    offdiag = np.array([np.sqrt(alpha[2*i + 1] * alpha[2*i + 2]) for i in range(N - 1)])
    J = np.diag(diag) + np.diag(offdiag, 1) + np.diag(offdiag, -1)

    # Step 5: eigenvalues = nodes; weights = mu_0 * (first eigenvector component)^2
    #         (Golub-Welsch) [Note 5 Sec. 25.3, step 4].
    xi, V = np.linalg.eigh(J)
    w = m[0] * V[0, :]**2
    return w, xi
    # Failure mode for large N: some alpha product turns negative -> sqrt -> NaN
    # -> eigh raises LinAlgError. Ill-conditioned Hankel matrix, the main QMOM
    # pitfall [Note 5 Sec. 26.1]. Remedies: rescale r, Wheeler's algorithm.


w2, xi2 = moment_inversion([mu_initial(k) for k in range(4)])
print("N = 2, nodes:", np.round(xi2, 3), " weights:", np.round(w2, 3), "  (check: 3.333 10.0, 0.75 0.25)")
w3, xi3 = moment_inversion([mu_initial(k) for k in range(6)])
print("N = 3, nodes:", np.round(xi3, 3), " weights:", np.round(w3, 3))
# Expected N = 3: nodes 2.53, 7.19, 15.29 um; weights 0.519, 0.453, 0.028.
# (Exact: they are the roots of the generalized Laguerre polynomial L_3^(2)(b r).)

Nq = 3          # number of quadrature nodes -> 2*Nq = 6 transported moments

# >>> BLANK (Sec. 5, part 1) <<<
m_init = np.array([mu_initial(k) for k in range(2 * Nq)])
#   mu_0 .. mu_5 from the closed form. 6 numbers replace the whole curve.


def qmom_rhs(t, m, kG):
    """d mu_k/dt for k = 0 .. 2N-1, closed with the quadrature."""
    # >>> BLANK (Sec. 5, part 2) <<<
    w, xi = moment_inversion(m)                  # moments -> nodes and weights
    k = np.arange(len(m))
    return np.array([kk * np.sum(w * xi**(kk - 1) * Rdot(kG, xi)) for kk in k])
    #   d mu_k/dt = k int r^(k-1) Rdot f dr ~ k sum_i w_i xi_i^(k-1) Rdot(xi_i)
    #   = k kG sum_i w_i xi_i^(k-2) with Rdot = kG/r  [Guide 7.7]
    #   Same line as Cuoci's MATLAB: dmuNorm(i) = k*sum(L.^(k-1).*Rdot(kG,L).*w)
    #   Common mistake: range(1, len(m)) -> drops the mu_0 equation, wrong length.
    #
    # WHERE THE APPROXIMATION LIVES [Guide 7.7] (key message of the session):
    #   k >= 2: xi^(k-2) is a polynomial of degree <= 2N-3 -> integrated EXACTLY
    #   k = 0 : zero
    #   k = 1 : sum w/xi ~ mu_-1  <-- the ONLY approximate number in the system
    #   Its error propagates to mu_3 (needs mu_1) and mu_5. Even moments: exact.


t0 = time.time()
sol_q = solve_ivp(qmom_rhs, [0, tf], m_init, method="BDF", t_eval=t_ref,
                  args=(kG,), rtol=1e-8, atol=1e-10)
print(f"QMOM, N = {Nq}: {time.time() - t0:.2f} s, {2*Nq} equations")
mean_q, sigma_q = mean_sigma(*sol_q.y[:3])
print(f"t = 20 s: mean = {mean_q[-1]:.4f} um, sigma = {sigma_q[-1]:.4f} um   (check: about 7.765 and 2.059)")
# 2025 MATLAB: 7.764768 and 2.058881. Hand check: 7.7648^2 + 2.0589^2 = 64.53.

print(f"{'at t = 20 s':18s}{'equations':>10s}{'mean [um]':>12s}{'error':>10s}{'sigma [um]':>12s}{'error':>10s}")
rows = [(f"DSM, M = {M}", M, mean_dsm[-1], sigma_dsm[-1]),
        (f"QMOM, N = {Nq}", 2*Nq, mean_q[-1], sigma_q[-1])]
print(f"{'exact':18s}{'-':>10s}{mean_ex[-1]:12.4f}{'':10s}{sigma_ex[-1]:12.4f}")
for name, neq, mv, sv in rows:
    em = (mv - mean_ex[-1]) / mean_ex[-1] * 100
    es = (sv - sigma_ex[-1]) / sigma_ex[-1] * 100
    print(f"{name:18s}{neq:10d}{mv:12.4f}{em:9.3f}%{sv:12.4f}{es:9.3f}%")
# SAY: "6 equations get the mean ~10x more accurately than 100 sections."
#      Take-home contrast of the session [Guide 7.8, 15].

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(t_ref, mean_ex, "k", label="exact")
axes[0].plot(t_ref, mean_dsm, "--", label=f"DSM, M = {M}")
axes[0].plot(t_ref, mean_q, ":", label=f"QMOM, N = {Nq}")
axes[0].set_ylabel("mean radius [um]")
axes[1].plot(t_ref, sigma_ex, "k", label="exact")
axes[1].plot(t_ref, sigma_dsm, "--", label=f"DSM, M = {M}")
axes[1].plot(t_ref, sigma_q, ":", label=f"QMOM, N = {Nq}")
axes[1].set_ylabel("sigma [um]")
for ax in axes:
    ax.set_xlabel("time [s]")
    ax.legend()
plt.tight_layout()
plt.show()

w_end, xi_end = moment_inversion(sol_q.y[:, -1])
print("nodes at 20 s [um]:", np.round(xi_end, 2), "  weights [#/cm3]:", np.round(w_end, 3))
# Expected ~6.51, 10.26, 17.92 um; weights ~0.691, 0.296, 0.013.

fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
axes[0].plot(r, f_exact(r, tf), "k")
axes[0].set_ylabel("exact f at 20 s")
axes[1].stem(xi_end, w_end)
axes[1].set_ylabel("QMOM weights [#/cm3]")
axes[1].set_xlabel("radius r [um]")
plt.tight_layout()
plt.show()
# SAY: "the spikes are NOT particles" [Note 5 Sec. 26.1: misinterpreting
#      abscissas and weights as actual sizes]. The ~18 um node carries 1.3 %
#      of the population where f is ~0: it is there to reproduce mu_4, mu_5.
#      Like Gauss points in finite elements: integration points, not material points.

if RUN_EXERCISES:
    # --- Exercise 5.1: hand check; even moments exact.
    print(mean_q[-1]**2 + sigma_q[-1]**2, "vs", mu_initial(2) / mu_initial(0) + 2 * kG * tf)

    # --- Exercise 5.2: N = 1..4. N = 1 gives 7.497 exactly: one node at the
    #     mean, d(mean)/dt = kG/mean -> Jensen lower bound (monodisperse model).
    for Nt in [1, 2, 3, 4]:
        mt = [mu_initial(k) for k in range(2 * Nt)]
        s = solve_ivp(qmom_rhs, [0, tf], mt, method="BDF", args=(kG,), rtol=1e-8, atol=1e-10)
        print(f"N = {Nt}: mean at 20 s = {s.y[1, -1] / s.y[0, -1]:.4f} um")

    # --- Exercise 5.3: the mu_-1 closure. t = 0: 0.270 vs 0.300 (-10 %);
    #     t = 20 s: ~0.1358 vs 0.1359 (-0.08 %). At t = 0 f reaches r = 0 where
    #     1/r blows up (no polynomial imitates it); growth empties that region,
    #     then 1/r is smooth on the support. QMOM IMPROVES during the run.
    for j, t in [(0, 0.0), (-1, tf)]:
        w, xi = moment_inversion(sol_q.y[:, j])
        print(f"t = {t:4.1f} s: sum w/xi = {np.sum(w / xi):.5f}, exact mu_-1 = {exact_moment(-1, t):.5f}")

    # --- Exercise 5.4 (optional): inversion failure and Hankel conditioning.
    #     Where it fails depends on the scaling: read it off the run.
    for Nt in range(2, 16):
        mt = [mu_initial(k) for k in range(2 * Nt)]
        H = np.array([[mu_initial(i + j) for j in range(Nt + 1)] for i in range(Nt + 1)])
        with np.errstate(all="ignore"):
            try:
                w, xi = moment_inversion(mt)
                ok = np.all(np.isfinite(xi)) and np.all(w > 0) and np.all(xi > 0)
            except np.linalg.LinAlgError:
                ok = False
        print(f"N = {Nt:2d}: cond(H) = {np.linalg.cond(H):.2e}, inversion {'ok' if ok else 'FAILED'}")


# =============================================================================
# SECTION 6 - COUPLING WITH THE CONTINUOUS PHASE            (~25 min)
# [Note 5, Sec. 2, 14.5, 15]  [Guide 8, 16]
# =============================================================================
#
# Model [Guide 8.1]: kG ~ (c - c_sat), so kG = kG0 * S(t) with the normalized
# supersaturation S = (c - c_sat)/(c0 - c_sat), S(0) = 1.
# Solute balance of a closed vessel: what leaves the solution enters the particles,
#   dS/dt = -(1/Lambda) d mu3/dt = -(3 kG0/Lambda) S mu1
#   Lambda = 3 (c0 - c_sat)/(4 pi rho_p): solute capacity, the mu3 increase
#   that would use up all the excess solute.
#
# Questions and answers:
#  1. Why mu1 and not mu2? One particle takes rho_p 4 pi r^2 Rdot = 4 pi rho_p kG r,
#     proportional to r -> summed: mu1. For surface-controlled growth (Rdot
#     independent of r): mu2. The growth law decides (Note 5's crystallizer
#     example Gamma_C ~ L^2 G(L) contains both cases).
#  2. S + mu3/Lambda is constant -> mu3 <= mu3(0) + Lambda = 577.78.
#     Uncoupled growth would add 305.8 > 300 -> S must fall well below 1.
#     It decays toward 0 but never reaches it (dS/dt ~ S).
#  3. Still narrows: S multiplies EVERY particle's rate by the same factor, so
#     paths are the uncoupled ones with t replaced by tau = int S dt.
#
# Exact reference survives: f(r, t) = f_exact(r, tau(t)).
# 2023 script did this wrong (size-independent rate, depletion ~ mu0,
# misindexed reconstruction) [Guide 8.2, 19]: not ported.
#
# SAY: "this is the link to CFD: in CFD-PBE each moment or section is one more
#       transported scalar per cell, and the fluid equations get source terms
#       that are integrals over the population [Note 5 Sec. 15.3, 26]."

kG0 = kG           # growth constant at the initial supersaturation [um^2/s]
Lam = 300.0        # solute capacity [um^3/cm^3]


def exact_coupled_rhs(t, y):
    tau, S = y
    return [S, -3 * kG0 / Lam * S * exact_moment(1, tau, kG0)]
    # d tau/dt = S (stretched time); dS/dt with mu1 of the uncoupled exact
    # solution evaluated at tau. Two ODEs, no PDE.


sol_ref = solve_ivp(exact_coupled_rhs, [0, tf], [0.0, 1.0], t_eval=t_ref, rtol=1e-8, atol=1e-10)
tau_ref, S_ref = sol_ref.y
mu_cpl = np.array([[exact_moment(k, tau) for tau in tau_ref] for k in range(3)])
mean_cpl, sigma_cpl = mean_sigma(*mu_cpl)
print(f"exact coupled solution at 20 s: S = {S_ref[-1]:.4f}, tau = {tau_ref[-1]:.3f} s, "
      f"mean = {mean_cpl[-1]:.4f} um, sigma = {sigma_cpl[-1]:.4f} um")


# >>> BLANKS (Sec. 6) <<<
def dsm_coupled_rhs(t, y, edges, kG0, Lam):
    """State: sections N_1 .. N_M, then the supersaturation S."""
    N, S = y[:-1], y[-1]
    dN = dsm_rhs(t, N, edges, kG0 * S)                       # growth slowed by S
    dS = -3 * kG0 / Lam * S * dsm_moment(N, edges, 1)        # mu1 from the sections
    return np.append(dN, dS)
    # M + 1 unknowns. Conservation of S + mu3/Lambda only to DSM accuracy:
    # the discrete d mu3/dt is not exactly 3 kG S mu1 of the reconstruction.


def qmom_coupled_rhs(t, y, kG0, Lam):
    """State: moments mu_0 .. mu_(2N-1), then the supersaturation S."""
    m, S = y[:-1], y[-1]
    dm = qmom_rhs(t, m, kG0 * S)
    dS = -3 * kG0 / Lam * S * m[1]                           # mu1 is transported
    return np.append(dm, dS)
    # 2N + 1 unknowns, no new closure. S + mu3/Lambda conserved to ODE
    # tolerance: d mu3/dt = 3 kG S sum w xi = 3 kG S mu1 exactly by quadrature.
    # Common mistake: using mu2 or mu0 in dS/dt (the 2023 script used mu0).


sol_dc = solve_ivp(dsm_coupled_rhs, [0, tf], np.append(dsm_initial(edges), 1.0), method="BDF",
                   t_eval=t_ref, args=(edges, kG0, Lam), rtol=1e-8, atol=1e-12)
N_dc, S_dc = sol_dc.y[:-1], sol_dc.y[-1]
mean_dc, sigma_dc = mean_sigma(*[dsm_moment(N_dc, edges, k) for k in range(3)])

sol_qc = solve_ivp(qmom_coupled_rhs, [0, tf], np.append(m_init, 1.0), method="BDF",
                   t_eval=t_ref, args=(kG0, Lam), rtol=1e-8, atol=1e-10)
m_qc, S_qc = sol_qc.y[:-1], sol_qc.y[-1]
mean_qc, sigma_qc = mean_sigma(*m_qc[:3])

print("conservation check, S + mu_3/Lambda:")
for name, S, mu3 in [("DSM ", S_dc, dsm_moment(N_dc, edges, 3)), ("QMOM", S_qc, m_qc[3])]:
    print(f"  {name}  t = 0: {S[0] + mu3[0]/Lam:.6f}   t = 20 s: {S[-1] + mu3[-1]/Lam:.6f}")
print(f"S at 20 s: exact {S_ref[-1]:.4f}, DSM {S_dc[-1]:.4f}, QMOM {S_qc[-1]:.4f}")
# Initial value 1 + 277.78/300 = 1.926. Practical 5's "fluxes sum to zero" check.

fig, axes = plt.subplots(2, 2, figsize=(13, 8))
ax = axes[0, 0]
ax.plot(t_ref, S_ref, "k", label="exact")
ax.plot(t_ref, S_dc, "--", label="DSM")
ax.plot(t_ref, S_qc, ":", label="QMOM")
ax.set_ylabel("supersaturation S [-]")
for ax, ex, ds, qm, unc, lab in [(axes[0, 1], mean_cpl, mean_dc, mean_qc, mean_ex, "mean radius [um]"),
                                 (axes[1, 0], sigma_cpl, sigma_dc, sigma_qc, sigma_ex, "sigma [um]")]:
    ax.plot(t_ref, unc, color="gray", lw=1, label="exact, uncoupled")
    ax.plot(t_ref, ex, "k", label="exact")
    ax.plot(t_ref, ds, "--", label="DSM")
    ax.plot(t_ref, qm, ":", label="QMOM")
    ax.set_ylabel(lab)
for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
    ax.set_xlabel("time [s]")
    ax.legend()
ax = axes[1, 1]
ax.plot(r, f_exact(r, tf), color="gray", lw=1, label="exact, uncoupled")
ax.plot(r, f_exact(r, tau_ref[-1]), "k", label="exact")        # same curve, at tau
ax.step(centers, N_dc[:, -1] / dr, "--", where="mid", label="DSM")
ax.set_xlabel("radius r [um]")
ax.set_ylabel("f at 20 s [#/(um cm3)]")
ax.legend()
plt.tight_layout()
plt.show()

# Exercise 6.2: Lambda = 100 -> S collapses early, mu3 -> 377.8, mean stalls;
#               Lambda = 3000 -> S stays near 1, close to uncoupled.
#               (Change Lam and rerun this section, reference included.)
if RUN_EXERCISES:
    # --- Exercise 6.3 (optional): free-molecular / surface-controlled growth,
    #     Rdot = kG independent of r. Uptake ~ mu2. Same initial d(mean)/dt:
    #     kG0_fm = kG mu_-1(0)/mu_0 = 0.234 um/s. Every particle gains the same
    #     radius: the curve SHIFTS, sigma constant. Moment equations closed
    #     (d mu_k/dt = k kG mu_(k-1)): QMOM exact.
    def Rdot_fm(kG, r):
        return kG * np.ones_like(r)

    kG0_fm = kG * mu_initial(-1) / mu_initial(0)

    def qmom_fm_rhs(t, y, kG0, Lam):
        m, S = y[:-1], y[-1]
        w, xi = moment_inversion(m)
        k = np.arange(len(m))
        dm = np.array([kk * np.sum(w * xi**(kk - 1) * Rdot_fm(kG0 * S, xi)) for kk in k])
        return np.append(dm, -3 * kG0 / Lam * S * m[2])     # uptake ~ mu2 now

    s_fm = solve_ivp(qmom_fm_rhs, [0, tf], np.append(m_init, 1.0), method="BDF",
                     t_eval=t_ref, args=(kG0_fm, Lam), rtol=1e-8, atol=1e-10)
    mfm, sfm = mean_sigma(*s_fm.y[:3])
    print(f"surface-controlled: mean {mfm[-1]:.3f} um, sigma {sfm[0]:.3f} -> {sfm[-1]:.3f} um (constant)")


# =============================================================================
# SECTION 7 - BREAKAGE (OPTIONAL)                           (remaining time)
# [Note 5, Sec. 10.4, 12.3, 17.9, 23.2, 23.4, 24.2]  [Guide 9, 17]
# =============================================================================
#
# Binary equal breakage at constant frequency s0 [Guide 9.1]:
#   volume conserved -> daughters at r'/2^(1/3) = 0.794 r', NOT r'/2.
#   (The 2023-24 scripts put daughters at 0.5 r0: volume NOT conserved [Guide 19].)
#   df/dt = int_r^inf b(r|r') s0 f(r') dr' - s0 f(r),  b = 2 delta(r - 2^(-1/3) r')
# Exact moments [Guide 9.2]: d mu_k/dt = s0 (2^(1-k/3) - 1) mu_k
#   exponents per unit s0 t: k=0: +1 (number doubles every ln2/s0), k=1: +0.587,
#   k=2: +0.260, k=3: 0 (volume conserved), k=4: -0.206.
#
# Fixed pivot (Kumar & Ramkrishna 1996) [Guide 9.3, Note 5 Sec. 23.4]:
#   a daughter at rd between pivots x_m <= rd < x_m+1 is split:
#   eta to x_m, 1-eta to x_m+1, with eta x_m^3 + (1-eta) x_m+1^3 = rd^3
#   -> number AND volume conserved by construction.

s0 = 0.05       # breakage frequency [1/s]


def fixed_pivot_fractions(rd, x):
    """Pivot index m with x[m] <= rd < x[m+1], and the fraction eta of the daughter sent to x[m]."""
    m = np.searchsorted(x, rd, side="right") - 1
    if m < 0:
        return 0, 1.0            # smaller than the first pivot: everything to x[0]
    # >>> BLANK (Sec. 7, part 1) <<<
    eta = (x[m+1]**3 - rd**3) / (x[m+1]**3 - x[m]**3)
    #   solve eta x_m^3 + (1 - eta) x_m+1^3 = rd^3 for eta. Number is conserved
    #   because eta + (1 - eta) = 1; volume because of the cube-weighted split.
    return m, eta


def breakage_matrix(x, s):
    """Linear operator dN/dt = B N of binary equal breakage, pivots x, frequency s[i] at pivot i."""
    M = len(x)
    B = np.zeros((M, M))
    for i in range(M):
        B[i, i] -= s[i]                                     # death of the parent
        m, eta = fixed_pivot_fractions(x[i] / 2**(1/3), x)
        B[m, i] += 2 * s[i] * eta                           # birth: two daughters,
        if eta < 1.0:                                       # shared between the
            B[m + 1, i] += 2 * s[i] * (1 - eta)             # two bracketing pivots
    return B
    # Column i = what one particle at pivot i does per second.
    # Linear in N: breakage has one parent (aggregation would be N x N).


x = 0.5 * (edges[1:] + edges[:-1])            # pivots = section centers
B = breakage_matrix(x, s0 * np.ones(len(x)))
sol_b = solve_ivp(lambda t, N: B @ N, [0, tf], dsm_initial(edges), method="BDF", jac=B,
                  t_eval=[0, tf], rtol=1e-8, atol=1e-12)
# jac=B: the system is linear, so the exact Jacobian is B itself (no finite differences).

print(" k    DSM mu_k(20)/mu_k(0)    exact")
for k in range(5):
    mk = x**k @ sol_b.y                       # pivot moments: sum N_i x_i^k
    print(f" {k}    {mk[-1]/mk[0]:14.6f}    {np.exp((2**(1 - k/3) - 1) * s0 * tf):10.6f}")
# Expected: k = 0 -> 2.718282 and k = 3 -> 1.000000 EXACT (imposed by eta);
# k = 1, 2, 4 close but not exact (exact 1.799, 1.297, 0.814): splitting
# preserves only the two moments the fractions were built for.
# Tiny volume error from daughters below the first pivot (all sent to x[0]).


def dsm_gb_rhs(t, N, edges, kG, B):
    return dsm_rhs(t, N, edges, kG) + B @ N
    # Growth (cell-average, upwind fluxes) + breakage (pivots): the two
    # closures of Note 5 Sec. 23.2/23.3 side by side on the same N_i.


runs_gb = {}
for Mg in [100, 400]:
    e = np.linspace(0, rmax, Mg + 1)
    Bg = breakage_matrix(0.5 * (e[1:] + e[:-1]), s0 * np.ones(Mg))
    t0 = time.time()
    s = solve_ivp(dsm_gb_rhs, [0, tf], dsm_initial(e), method="BDF", t_eval=t_ref,
                  args=(e, kG, Bg), rtol=1e-8, atol=1e-12)
    print(f"DSM growth + breakage, M = {Mg}: {time.time() - t0:.1f} s")
    runs_gb[Mg] = np.array([dsm_moment(s.y, e, k) for k in range(3)])
# No exact solution anymore: M = 400 is the reference [Note 5 Sec. 26].


def qmom_gb_rhs(t, m, kG, s0):
    """QMOM right-hand side, growth plus binary equal breakage at constant frequency."""
    # >>> BLANK (Sec. 7, part 2) <<<
    growth = qmom_rhs(t, m, kG)
    k = np.arange(len(m))
    breakage = s0 * (2**(1 - k/3) - 1) * m          # exact for constant frequency
    return growth + breakage
    #   = s0 (2^(1-k/3) - 1) sum_i w_i xi_i^k, and sum w xi^k = mu_k by construction.
    #   Works because moment_inversion divides by the CURRENT mu_0 (which grows).


sol_qgb = solve_ivp(qmom_gb_rhs, [0, tf], m_init, method="BDF", t_eval=t_ref,
                    args=(kG, s0), rtol=1e-8, atol=1e-10)
mu_qgb = sol_qgb.y[:3]

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
labels = ["mu_0 [#/cm3]", "mean radius [um]", "sigma [um]"]
for name, mu, style in [("DSM, M = 400 (reference)", runs_gb[400], "k"),
                        ("DSM, M = 100", runs_gb[100], "--"),
                        (f"QMOM, N = {Nq}", mu_qgb, ":")]:
    mean_, sigma_ = mean_sigma(*mu)
    for ax, y in zip(axes, [mu[0], mean_, sigma_]):
        ax.plot(t_ref, y, style, label=name)
    print(f"{name:26s} t = 20 s: mu_0 = {mu[0, -1]:.4f}, mean = {mean_[-1]:.4f} um, sigma = {sigma_[-1]:.4f} um")
for ax, lab in zip(axes, labels):
    ax.set_xlabel("time [s]")
    ax.set_ylabel(lab)
    ax.legend()
plt.tight_layout()
plt.show()
# Exercise 7.1: QMOM loses part of its advantage. Breakage keeps feeding small
#   daughters toward r = 0, where 1/r is badly integrated: the mu_-1 closure
#   stays poor all run (contrast with Section 5, exercise 3). Read the size of
#   the effect off the table, do not announce it.
# Exercise 7.2: normalizing once by the initial mu_0 breaks PD (it hard-codes
#   m0 = 1, and mu_0 now grows): nodes and weights come out wrong, run drifts/fails.
# Exercise 7.3: s(r) = s0 (r/5)^3 -> d mu_k/dt ~ mu_(k+3): upward chain, never
#   closed (Note 5 Sec. 9.4). DSM: only the frequency vector changes.
#   QMOM: the breakage term becomes a genuine quadrature sum (below).
if RUN_EXERCISES:
    def s_of_r(r):
        return s0 * (r / 5.0)**3

    def qmom_gb3_rhs(t, m, kG):
        w, xi = moment_inversion(m)
        k = np.arange(len(m))
        breakage = np.array([(2**(1 - kk/3) - 1) * np.sum(w * s_of_r(xi) * xi**kk) for kk in k])
        return qmom_rhs(t, m, kG) + breakage

    e = np.linspace(0, rmax, 401)
    xr = 0.5 * (e[1:] + e[:-1])
    s3 = solve_ivp(dsm_gb_rhs, [0, tf], dsm_initial(e), method="BDF", t_eval=[0, tf],
                   args=(e, kG, breakage_matrix(xr, s_of_r(xr))), rtol=1e-8, atol=1e-12)
    q3 = solve_ivp(qmom_gb3_rhs, [0, tf], m_init, method="BDF", t_eval=[0, tf],
                   args=(kG,), rtol=1e-8, atol=1e-10)
    print("size-dependent breakage, mean at 20 s: DSM-400",
          dsm_moment(s3.y[:, -1], e, 1) / dsm_moment(s3.y[:, -1], e, 0),
          " QMOM", q3.y[1, -1] / q3.y[0, -1])


# =============================================================================
# WRAP-UP [Guide 20]
# =============================================================================
# SAY:
#  - "A PBE is advection plus jumps, in property space."
#  - "Moments are cheap but need a closure; here a single number, mu_-1."
#  - "Pick the method by what you need out: the shape (DSM: percentiles,
#     soot sectional models such as the CRECK one) or the moments (QMOM:
#     6 scalars per CFD cell instead of 100)."
