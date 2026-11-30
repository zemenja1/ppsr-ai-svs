# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Dielectric materials – polarization, permittivity and losses
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/05_dielectrics.ipynb)
#
# *Teaching materials of the project “AI ve výuce – Elektrotechnologie”, CTU in Prague, FEE.*
# *Draft version (November 2026). License: text CC BY 4.0, code MIT.*
#
# Every dielectric application asks two questions: **how strongly does the material polarize** ($\varepsilon_r$),
# and **how much energy does it lose doing so** ($\tan\delta$)? A capacitor stores more energy with a larger
# $\varepsilon_r$; a cable, a printed-circuit board or a transformer bushing must carry its field for decades with
# as little loss as possible. In this notebook we compute both quantities – from single dipoles to a real
# capacitor and a ferroelectric actuator.
#
# | Part | Content | Method |
# |---|---|---|
# | 1 Polarization and permittivity | bound charge, $C = \varepsilon_rC_0$, Clausius–Mossotti, the real capacitor | formulas, own 2D finite elements vs COMSOL |
# | 2 Polarization mechanisms | electronic, ionic, orientational, interfacial; resonance and relaxation; temperature | Lorentz and Debye models |
# | 3 Dielectric losses | conduction vs displacement current, $\tan\delta$, Debye, Maxwell–Wagner, voids | own FEM vs COMSOL datasets |
# | 4 Ferroelectrics | spontaneous polarization, hysteresis loop, DC bias, high-k | Landau model, Jiles–Atherton model vs COMSOL |
# | 5 Measurement and AI | equivalent circuits, neural-network surrogates trained on COMSOL | least squares, PyTorch |
#
# **Two simulation tools, one benchmark.** The reference results come from two models of the COMSOL
# Application Library (*Frequency Domain Modeling of a Capacitor*, *Hysteresis in Ferroelectric Material*),
# computed in advance and stored in this repository. Next to each of them we write a **compact Python model**
# that you run here, compare it with COMSOL, and finally train **neural networks** on the COMSOL data to replace
# the solver altogether.
#
# **How to work with this notebook:** run the cells from top to bottom (`Shift+Enter`). Many sections start with
# a **prediction question** – write down your answer *before* you run the cells. Everything runs on the free Colab
# CPU in a few minutes.

# %%
import os, time, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

EPS0 = 8.8541878128e-12          # vacuum permittivity (F/m)
E_CH, K_B, M_E, HBAR = 1.602176634e-19, 1.380649e-23, 9.1093837015e-31, 1.054571817e-34
BLUE, ORANGE, GREEN, GREY, RED = "#1f4e8c", "#e07b10", "#2a9d4b", "#7f7f7f", "#b03a2e"
plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
DATA = "https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/comsol_datasets/data/dielectrics"


def fetch(name):
    """Path of a dataset file: from a local copy of the repository, or downloaded from GitHub."""
    for d in ("../comsol_datasets/data/dielectrics", "comsol_datasets/data/dielectrics"):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    if not os.path.exists(name):
        urllib.request.urlretrieve(f"{DATA}/{name}", name)
    return name


# %% [markdown]
# # Part 1 – Polarization and permittivity
#
# ## 1 Dipoles, polarization and bound charge
#
# **Predict:** a glass plate is pushed between the plates of a charged capacitor that is *disconnected* from the
# source. Does the voltage between the plates go up, down, or stay the same?
#
# An electric **dipole** – charges $\pm q$ at the distance $\mathbf d$ – has the dipole moment
# $\mathbf p = q\mathbf d$ (C·m). In a **nonpolar** material (PE, PTFE, SF₆, mineral oil) the field shifts the
# electron clouds against the nuclei and *induces* dipoles; in a **polar** material (water, PVC, epoxy, cellulose)
# permanent dipoles exist and the field turns them partly into line. The **polarization** is the dipole moment per
# volume, averaged over many molecules,
# $$\mathbf P = N\langle\mathbf p\rangle \quad (\mathrm{C/m^2}).$$
# Inside a uniformly polarized material the $+$ end of one dipole sits next to the $-$ end of the next one, so the
# bulk charge cancels; at a surface a **bound charge** $\sigma_b = \mathbf P\cdot\hat{\mathbf n}$ remains. It
# weakens the field of the free charge on the electrodes. The displacement field collects both:
# $$\mathbf D = \varepsilon_0\mathbf E + \mathbf P,\qquad \mathbf P = \varepsilon_0\chi\mathbf E,\qquad
#   \mathbf D = \varepsilon_0\varepsilon_r\mathbf E,\qquad \varepsilon_r = 1 + \chi ,$$
# and $\nabla\cdot\mathbf D = \rho_{free}$: $\mathbf D$ is set by the free charge only.

# %%
U, d, A, er = 1000.0, 1e-3, 1e-2, 4.2            # 1 kV over 1 mm of glass, plates 10 x 10 cm
E = U / d
P = EPS0 * (er - 1) * E
print(f"field E = {E / 1e6:.1f} MV/m, polarization P = {P * 1e6:.1f} µC/m²")
print(f"free charge on the plates  sigma = eps0 er E = {EPS0 * er * E * 1e6:.1f} µC/m²")
print(f"bound charge on the glass  sigma_b = P      = {P * 1e6:.1f} µC/m²  ({(er - 1) / er:.0%} of the free charge)")
print(f"dipole moment per molecule (N = 2.2e28 m^-3): p = P/N = {P / 2.2e28:.2e} C m "
      f"= charge e shifted by {P / 2.2e28 / E_CH * 1e15:.2f} fm")

# %% [markdown]
# The charge centres move by a fraction of a femtometre – a hundred-thousandth of an atom – and yet the bound charge
# cancels three quarters of the free charge.
#
# ## 2 Constant charge or constant voltage: $C = \varepsilon_rC_0$
#
# Whether the field drops or the charge grows depends on the circuit:
# * **isolated capacitor** (charge $Q_0$ stays): $E = E_0/\varepsilon_r$, $U = U_0/\varepsilon_r$, the stored energy
#   $W = Q^2/2C$ drops – the dielectric is pulled into the capacitor;
# * **connected to a source** (voltage $U$ stays): $E$ stays, the source delivers extra charge
#   $Q = \varepsilon_rQ_0$, the energy $W = CU^2/2$ grows $\varepsilon_r$ times.
#
# In both cases $C = Q/U = \varepsilon_r C_0$, with $C_0 = \varepsilon_0A/d$ for a plate capacitor.

# %%
C0 = EPS0 * A / d
for case, (Q, Uc) in {"isolated (Q constant)": (C0 * U, U / er), "connected (U constant)": (er * C0 * U, U)}.items():
    C = Q / Uc
    print(f"{case:24s}: C = {C * 1e12:6.1f} pF, U = {Uc:6.0f} V, E = {Uc / d / 1e6:.2f} MV/m, "
          f"W = {0.5 * C * Uc**2 * 1e3:.3f} mJ   (without glass: W0 = {0.5 * C0 * U**2 * 1e3:.3f} mJ)")

# %% [markdown]
# ## 3 Local field and the Clausius–Mossotti relation
#
# A single molecule feels the **local field** – the average field plus the field of its polarized neighbours. Its
# induced moment is $\mathbf p = \alpha\mathbf E_{loc}$, with the **polarizability** $\alpha$ (F·m²). In a gas the
# neighbours are far away and $E_{loc}\approx E$, so $\varepsilon_r = 1 + N\alpha/\varepsilon_0$. In liquids and
# solids (cubic symmetry) the neighbours add $\mathbf P/3\varepsilon_0$ (Lorentz), which gives the
# **Clausius–Mossotti** relation
# $$\frac{\varepsilon_r - 1}{\varepsilon_r + 2} = \frac{N\alpha}{3\varepsilon_0}
#   \qquad\Longleftrightarrow\qquad \varepsilon_r = \frac{1 + 2x}{1 - x},\quad x = \frac{N\alpha}{3\varepsilon_0}.$$
# As $x \to 1$ the permittivity diverges: the polarization sustains its own local field – a qualitative argument
# for **spontaneous polarization** (ferroelectrics, Part 4).

# %%
gases = {"H2": (1.00027, "nonpolar"), "O2": (1.00053, "nonpolar"), "N2": (1.00061, "nonpolar"),
         "CH4": (1.00095, "nonpolar"), "N2O": (1.00114, "polar"), "HCl": (1.003, "polar"),
         "NH3": (1.0072, "polar"), "C2H5Cl": (1.0147, "polar")}
N_gas = 101325 / (K_B * 273.15)                  # molecules per m^3 at 0 °C and 1 atm
print("gas      er        alpha/(4 pi eps0) (Å³)")
for g, (e, kind) in gases.items():
    alpha = (e - 1) * EPS0 / N_gas
    print(f"{g:7s} {e:.5f}   {alpha / (4 * np.pi * EPS0) * 1e30:6.2f}   {kind}")

x = np.linspace(0, 0.97, 300)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(x, (1 + 2 * x) / (1 - x), color=BLUE, label="Clausius–Mossotti (local field)")
ax[0].plot(x, 1 + 3 * x, "--", color=ORANGE, label="no local-field correction (gas)")
ax[0].set_yscale("log"); ax[0].set_xlabel("x = Nα / 3ε₀"); ax[0].set_ylabel("εr"); ax[0].legend()
ax[0].set_title("the local field amplifies the response")
# density dependence: the same molecule (alpha of N2) compressed from gas to liquid density
a_N2 = (1.00061 - 1) * EPS0 / N_gas
Ns = np.logspace(24, 29, 200)
ax[1].semilogx(Ns, (1 + 2 * Ns * a_N2 / (3 * EPS0)) / (1 - Ns * a_N2 / (3 * EPS0)), color=BLUE)
ax[1].axvline(N_gas, color=GREY, ls=":"); ax[1].text(N_gas * 1.3, 1.25, "gas, 1 atm", fontsize=8)
ax[1].axvline(1.74e28, color=GREY, ls=":"); ax[1].text(1.74e28 * 1.3, 1.25, "liquid N₂", fontsize=8)
ax[1].set_xlabel("molecules per m³"); ax[1].set_ylabel("εr"); ax[1].set_title("N₂: from gas to liquid")
plt.tight_layout(); plt.show()
print(f"Clausius–Mossotti for liquid N2: er = {(1 + 2 * 1.74e28 * a_N2 / (3 * EPS0)) / (1 - 1.74e28 * a_N2 / (3 * EPS0)):.3f} "
      "(measured 1.43)")

# %% [markdown]
# The polarizabilities of nonpolar molecules are a few Å³ – about the volume of the molecule; polar molecules
# appear larger because orientation adds to the induced moment (Part 2). Clausius–Mossotti predicts liquid nitrogen
# from the gas value within a few per cent: the polarizability is a molecular property, the density does the rest.
#
# ## 4 The real capacitor: fringing field and a benchmark
#
# **Predict:** the COMSOL model is a capacitor with quartz-glass dielectric ($\varepsilon_r = 4.2$), electrode
# discs of radius 10 cm and a gap of 3 cm. The formula $\varepsilon_0\varepsilon_rA/d$ gives 38.9 pF. Is the
# real capacitance larger or smaller, and by how much?
#
# The model of the COMSOL Application Library (*Frequency Domain Modeling of a Capacitor*, AC/DC Module) solves
# the electric-currents equation in the frequency domain,
# $$\nabla\cdot\bigl[(\sigma + j\omega\varepsilon_0\varepsilon_r)\nabla V\bigr] = 0,\qquad
#   \mathbf E = -\nabla V,$$
# in 3D: two copper discs (radius 10 cm, 0.5 cm thick) with lead wires, 3 cm of glass
# ($\varepsilon_r = 4.2$, $\sigma = 10^{-14}$ S/m) between them, everything inside a cylinder of air (radius and
# height 20 cm) with an insulating outer surface. One electrode is at 10 kV, the other grounded; from the terminal
# current COMSOL obtains the admittance $Y = I/U = G + j\omega C$, i.e. the capacitance $C = \mathrm{Im}\,Y/\omega$
# and the loss power $P = \tfrac12\mathrm{Re}(Y)\,U^2$ (amplitudes).
#
# The device is **rotationally symmetric**, so the same problem can be solved in the $(r, z)$ plane. Our own
# finite-element code below does exactly that, with linear triangles on a mesh refined at the electrode edges:
# $$\int_\Omega(\sigma + j\omega\varepsilon_0\varepsilon_r)\,\nabla V\cdot\nabla\varphi_i\;2\pi r\,\mathrm dr\,\mathrm dz = 0$$
# for every test function $\varphi_i$, with $V$ fixed on the electrodes. The terminal current is the “reaction”
# of the electrode nodes, $I = \sum_{i\in\text{electrode}}(\mathbf K\mathbf V)_i$.

# %%
CM = 1e-2
GEO = dict(R_air=20 * CM, H_air=20 * CM, R_el=10 * CM, t_el=0.5 * CM, z_el=8 * CM, gap=3 * CM, r_lead=0.75 * CM)


def graded(breaks, h_fine, h_coarse, growth=1.2):
    """1D node coordinates through the break points: spacing h_fine at every break point, growing geometrically
    to at most h_coarse in between."""
    breaks = sorted(set(breaks))
    xs = [breaks[0]]
    for a, b in zip(breaks[:-1], breaks[1:]):
        L, left, h = b - a, [], h_fine
        while sum(left) + h < L / 2:
            left.append(h); h = min(h * growth, h_coarse)
        rest = L - 2 * sum(left)
        n_mid = max(1, int(np.ceil(rest / h_coarse))) if rest > 1e-15 else 0
        steps = np.array(left + [rest / n_mid] * n_mid + left[::-1])
        xs.extend(a + np.cumsum(steps * L / steps.sum()))
    return np.array(xs)


class Capacitor:
    """Axisymmetric P1 finite elements for the disc capacitor of the COMSOL model. The gap can hold several layers
    (thickness fractions from the lower electrode up) and a coin-shaped void on the axis."""

    def __init__(self, gap=3 * CM, h_fine=0.05 * CM, h_coarse=0.8 * CM, extra_z=(), extra_r=()):
        g = dict(GEO, gap=gap); self.g = g
        z1 = g["z_el"] + g["t_el"]; z2 = z1 + gap; z3 = z2 + g["t_el"]
        self.zgap = (z1, z2)
        H = max(g["H_air"], z3 + 5 * CM)
        r = graded([0, g["r_lead"], g["R_el"], g["R_air"]] + list(extra_r), h_fine, h_coarse)
        z = graded([0, g["z_el"], z1, z2, z3, H] + [z1 + e for e in extra_z], h_fine, h_coarse)
        R, Z = np.meshgrid(r, z, indexing="ij")
        self.r, self.z, self.nodes = r, z, np.c_[R.ravel(), Z.ravel()]
        idx = np.arange(len(r) * len(z)).reshape(len(r), len(z))
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        self.tri = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
        P = self.nodes; rr, zz = P[:, 0], P[:, 1]; e = 1e-12
        self.ground = ((rr <= g["R_el"] + e) & (zz >= g["z_el"] - e) & (zz <= z1 + e)) | \
                      ((rr <= g["r_lead"] + e) & (zz <= g["z_el"] + e))
        self.term = ((rr <= g["R_el"] + e) & (zz >= z2 - e) & (zz <= z3 + e)) | ((rr <= g["r_lead"] + e) & (zz >= z3 - e))
        self.cent = P[self.tri].mean(axis=1); cr, cz = self.cent.T
        self.in_gap = (cr < g["R_el"]) & (cz > z1) & (cz < z2)
        metal = ((cr < g["R_el"]) & (((cz > g["z_el"]) & (cz < z1)) | ((cz > z2) & (cz < z3)))) | \
                ((cr < g["r_lead"]) & ((cz < g["z_el"]) | (cz > z3)))
        self.active = ~metal
        x, y = P[self.tri, 0], P[self.tri, 1]
        det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        self.bx = np.c_[y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]] / det[:, None]
        self.by = np.c_[x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]] / det[:, None]
        self.w = 2 * np.pi * cr * 0.5 * np.abs(det)            # 2 pi r dA of every triangle
        self.layers, self.void = [(1.0, 4.2, 1e-14)], None

    def set_materials(self, layers, void=None):
        """layers: [(thickness fraction, eps_r or eps_r(f), sigma), ...]; void: (radius, height, eps_r, sigma)."""
        self.layers, self.void = layers, void

    def admittivity(self, f):
        w = 2 * np.pi * f
        kap = np.full(len(self.tri), 1j * w * EPS0, complex)     # air
        (z1, z2), (cr, cz) = self.zgap, self.cent.T
        zb = z1
        for frac, er, sig in self.layers:
            zt = zb + frac * (z2 - z1)
            sel = self.in_gap & (cz >= zb) & (cz < zt)
            kap[sel] = sig + 1j * w * EPS0 * (er(f) if callable(er) else er)
            zb = zt
        if self.void is not None:
            rv, hv, er, sig = self.void
            kap[(cr < rv) & (np.abs(cz - (z1 + z2) / 2) < hv / 2)] = sig + 1j * w * EPS0 * er
        return kap

    def solve(self, f, U=1.0):
        """Potential at the nodes for the frequency f (terminal at U, ground at 0); returns the admittance Y."""
        kap = self.admittivity(f)
        t, k = self.tri[self.active], (kap * self.w)[self.active]
        bx, by = self.bx[self.active], self.by[self.active]
        Ke = k[:, None, None] * (bx[:, :, None] * bx[:, None, :] + by[:, :, None] * by[:, None, :])
        n = len(self.nodes)
        K = sp.csr_matrix((Ke.ravel(), (np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel())), shape=(n, n))
        used = np.zeros(n, bool); used[t.ravel()] = True
        fixed = self.ground | self.term; free = used & ~fixed
        V = np.zeros(n, complex); V[self.term] = U
        V[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ V[fixed])
        self.V, self.kap = V, kap
        return (K @ V)[self.term].sum() / U

    def field(self):
        """Complex field components and the time-averaged loss density 0.5 Re(kappa) |E|^2 of every triangle."""
        Vt = self.V[self.tri]
        Er, Ez = -(self.bx * Vt).sum(1), -(self.by * Vt).sum(1)
        q = np.where(self.active, 0.5 * self.kap.real * (np.abs(Er)**2 + np.abs(Ez)**2), 0)
        return Er, Ez, q


t0 = time.time()
cap = Capacitor()
Y = cap.solve(1000.0, U=1e4)
Er, Ez, q = cap.field()
t_fem = time.time() - t0
C_py, G_py, P_py = Y.imag / (2 * np.pi * 1000), Y.real, (q * cap.w).sum()
# reference: the results stored in the COMSOL model (3D, 1 Hz - 100 kHz, identical at every frequency)
C_cs, G_cs, P_cs = 43.4428e-12, 1.04778e-14, 5.23892e-7
print(f"{'':28s}{'C (pF)':>10s}{'G (S)':>13s}{'P at 10 kV (W)':>16s}")
print(f"{'plate formula eps A/d':28s}{EPS0 * 4.2 * np.pi * 0.1**2 / 0.03 * 1e12:10.2f}{1e-14 * np.pi * 0.1**2 / 0.03:13.4e}")
print(f"{'own 2D FEM (%d nodes)' % len(cap.nodes):28s}{C_py * 1e12:10.2f}{G_py:13.4e}{P_py:16.4e}")
print(f"{'COMSOL 3D':28s}{C_cs * 1e12:10.2f}{G_cs:13.4e}{P_cs:16.4e}")
print(f"difference FEM - COMSOL: C {100 * (C_py / C_cs - 1):+.2f} %, G {100 * (G_py / G_cs - 1):+.2f} %;  "
      f"own FEM solved in {t_fem:.2f} s")

# %% [markdown]
# The two independent solvers agree to 0.2 %. (Refining our mesh shows that the coarser 3D COMSOL mesh
# overestimates $C$ by about this amount – a finite-element solution with fixed potentials always overestimates
# the stored energy.) The real capacitance is **12 % larger** than the plate formula: field lines bulge out at
# the edge of the electrodes and close through the air – the **fringing field**. Let us look at it.

# %%
Vn = cap.V.real.reshape(len(cap.r), len(cap.z))
E_abs = np.hypot(np.abs(Er), np.abs(Ez))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cs = ax[0].contourf(cap.z / CM, cap.r / CM, Vn / 1e3, 30, cmap="RdBu_r")
ax[0].contour(cap.z / CM, cap.r / CM, Vn / 1e3, 15, colors="k", linewidths=0.4)
plt.colorbar(cs, ax=ax[0], label="V (kV)")
from matplotlib.colors import LogNorm
tc = ax[1].tripcolor(cap.nodes[:, 1] / CM, cap.nodes[:, 0] / CM, cap.tri, np.where(cap.active, E_abs / 1e3, np.nan),
                     cmap="inferno", norm=LogNorm(vmin=3, vmax=1000), shading="flat")
plt.colorbar(tc, ax=ax[1], label="|E| (kV/m), log scale")
for a, t in zip(ax, ("potential (r–z half plane)", "field strength")):
    for zb in (8, 11.5):
        a.add_patch(plt.Rectangle((zb, 0), 0.5, 10, color="#bbb", zorder=3))
    a.add_patch(plt.Rectangle((0, 0), 8, 0.75, color="#bbb", zorder=3)); a.add_patch(plt.Rectangle((12, 0), 8, 0.75, color="#bbb", zorder=3))
    a.set_xlabel("z (cm)"); a.set_ylabel("r (cm)"); a.set_title(t); a.set_aspect("equal"); a.grid(False)
plt.tight_layout(); plt.show()
sel = cap.in_gap
print(f"field in the middle of the glass: {E_abs[sel].min() / 1e3:.0f}...{np.median(E_abs[sel]) / 1e3:.0f} kV/m "
      f"(U/d = {1e4 / 0.03 / 1e3:.0f} kV/m); maximum at the electrode edge: {E_abs[cap.active].max() / 1e3:.0f} kV/m")

# %% [markdown]
# Inside the glass the field is the uniform $U/d$; at the **edges of the electrodes** it is several times
# stronger (on the mesh it grows with refinement – a sharp metal edge is a field singularity). This is where
# insulation fails first – the topic of the next lecture (field grading, rounded electrodes, guard rings).
#
# **How large is the fringing correction?** It depends on the ratio of the gap to the electrode radius and on
# the permittivity inside: the more of the field runs through the glass, the less the air around matters.

# %%
gaps = np.array([0.5, 1, 2, 3, 5, 8]) * CM
fig, ax = plt.subplots(figsize=(7, 3.6))
for er_, col in [(1.0, GREY), (4.2, BLUE), (20.0, ORANGE)]:
    ratio = []
    for gp in gaps:
        c_ = Capacitor(gap=gp, h_coarse=1.0 * CM); c_.set_materials([(1.0, er_, 0.0)])
        ratio.append(c_.solve(1.0).imag / (2 * np.pi) / (EPS0 * er_ * np.pi * 0.1**2 / gp))
    ax.plot(gaps / (10 * CM), ratio, "o-", color=col, label=f"εr = {er_:g}")
ax.set_xlabel("gap / electrode radius"); ax.set_ylabel("C / (ε₀εᵣA/d)"); ax.legend()
ax.set_title("fringing: the plate formula is a small-gap limit"); plt.tight_layout(); plt.show()

# %% [markdown]
# Measuring $\varepsilon_r = C/C_0$ therefore needs either a thin sample or a **guard ring** (a grounded ring around
# the measuring electrode that takes the fringing current away) – the guarded electrode cell of Part 5.
#
# # Part 2 – Polarization mechanisms
#
# ## 5 Resonance and relaxation: the dielectric spectrum
#
# **Predict:** the static permittivity of water is 80, but at optical frequencies $\varepsilon_r = n^2 = 1.77$.
# Where do the other 78 go?
#
# Four mechanisms contribute to $\mathbf P$, each with its own time scale:
#
# | Mechanism | What moves | Restoring force | Time scale | Frequency response |
# |---|---|---|---|---|
# | electronic | electron cloud vs. nucleus | elastic, strong | 10⁻¹⁵ s | resonance (UV) |
# | ionic | ions in the lattice | elastic | 10⁻¹³–10⁻¹² s | resonance (infrared) |
# | orientational | permanent dipoles | thermal disorder | 10⁻¹¹ s (water) … s (polymers) | relaxation |
# | interfacial (Maxwell–Wagner) | free charge to interfaces | – | 10⁻⁵…10⁴ s | relaxation |
#
# An **elastic** mechanism is a damped oscillator (Lorentz): a charge on a spring follows the field until the
# frequency approaches its resonance $\omega_0$, then lags and falls behind,
# $$\varepsilon_r(\omega) = \varepsilon_\infty + \Delta\varepsilon\,\frac{\omega_0^2}{\omega_0^2 - \omega^2 + j\gamma\omega}.$$
# A **relaxation** mechanism has no inertia: the dipoles turn with a characteristic time $\tau$ (Debye),
# $$\varepsilon_r(\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon}{1 + j\omega\tau},\qquad
#   \varepsilon' = \varepsilon_\infty + \frac{\Delta\varepsilon}{1 + \omega^2\tau^2},\qquad
#   \varepsilon'' = \frac{\Delta\varepsilon\,\omega\tau}{1 + \omega^2\tau^2}.$$
# We write $\varepsilon_r = \varepsilon' - j\varepsilon''$ (time dependence $e^{j\omega t}$): $\varepsilon''$ is the
# part of the response that lags by 90° – it dissipates energy. The loss peaks at $\omega\tau = 1$ with the height
# $\Delta\varepsilon/2$.

# %%
def debye(f, de, tau):
    return de / (1 + 2j * np.pi * f * tau)


def lorentz(f, de, f0, gamma_rel=0.05):
    w, w0 = 2 * np.pi * f, 2 * np.pi * f0
    return de * w0**2 / (w0**2 - w**2 + 1j * gamma_rel * w0 * w)


f = np.logspace(-3, 17, 4000)
parts = [("interfacial", lambda f: debye(f, 30, 10.0)), ("orientational", lambda f: debye(f, 20, 1e-9)),
         ("ionic", lambda f: lorentz(f, 6, 5e12)), ("electronic", lambda f: lorentz(f, 1.2, 2e15))]
eps = 1 + sum(p(f) for _, p in parts)
fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
ax[0].semilogx(f, eps.real, color=BLUE); ax[0].set_ylabel("ε′")
ax[1].loglog(f, np.maximum(-eps.imag, 1e-4), color=ORANGE); ax[1].set_ylabel("ε″"); ax[1].set_ylim(1e-3, 50)
for x0, lab in [(1e-1, "interfacial"), (1.6e8, "orientational"), (5e12, "ionic"), (2e15, "electronic")]:
    ax[0].annotate(lab, (x0, 1), xytext=(0, 85), textcoords="offset points", ha="center", fontsize=8, color=GREY)
for x0, lab in [(50, "50 Hz"), (1e9, "1 GHz"), (5e14, "light")]:
    for a in ax:
        a.axvline(x0, color=GREY, ls=":", lw=0.8)
    ax[0].text(x0 * 1.3, 50, lab, fontsize=8, color=GREY)
ax[1].set_xlabel("frequency (Hz)")
ax[0].set_title("schematic spectrum: each mechanism drops out above its frequency, with a loss peak")
plt.tight_layout(); plt.show()

# %% [markdown]
# At 50 Hz all four mechanisms follow the field (slow interfacial and dipolar processes may already be frozen);
# at 1 GHz only electronic, ionic and fast dipolar polarization remain; light sees only the electrons:
# $\varepsilon_r = n^2$. Relaxations give **broad** loss peaks, resonances **sharp** ones.
#
# **Free electrons: the plasma frequency.** Without a restoring force ($\omega_0 = 0$) and without collisions the
# Lorentz term becomes the Drude model of free electrons,
# $\varepsilon_r = 1 - \omega_p^2/\omega^2$, with $\omega_p^2 = ne^2/(\varepsilon_0m_e)$. Below $\omega_p$ the
# permittivity is negative, the wave cannot propagate and is reflected.

# %%
for name, n in [("copper (free electrons)", 8.5e28), ("ionosphere (day)", 1e12), ("ionosphere (night)", 1e10)]:
    fp = np.sqrt(n * E_CH**2 / (EPS0 * M_E)) / (2 * np.pi)
    print(f"{name:26s} n = {n:.1e} m^-3   f_p = {fp:.3e} Hz")

# %% [markdown]
# Metals reflect everything below the ultraviolet – hence they shine; the ionosphere reflects short waves
# (a few MHz) around the globe, but lets FM radio, GPS and satellite links through.
#
# ## 6 Temperature moves the relaxation
#
# Turning a dipole means crossing an energy barrier $E_a$ by thermal activation, so the relaxation time follows
# the Arrhenius law $\tau(T) = \tau_0\exp(E_a/k_BT)$: **higher temperature → shorter $\tau$ → the loss peak moves to
# higher frequency**. At a fixed frequency $\varepsilon''$ therefore peaks at a temperature $T_m$, and at high
# temperature the DC conductivity (also thermally activated) takes over.

# %%
T = np.linspace(220, 420, 300)
f2 = np.logspace(-1, 7, 300)
tau = 1e-14 * np.exp(0.6 * E_CH / (K_B * T))             # Ea = 0.6 eV
sig = 1e-6 * np.exp(-1.0 * E_CH / (K_B * T)) * 1e9        # conduction, Ea = 1.0 eV (arbitrary scale)
FF, TT = np.meshgrid(f2, T)
TAU = 1e-14 * np.exp(0.6 * E_CH / (K_B * TT))
epp = -debye(FF, 10, TAU).imag + 1e-9 * np.exp(-1.0 * E_CH / (K_B * TT)) * 1e14 / (2 * np.pi * FF * EPS0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
pc = ax[0].pcolormesh(f2, T - 273.15, np.log10(epp), shading="auto", cmap="viridis", vmin=-2, vmax=1.5)
ax[0].set_xscale("log"); ax[0].set_xlabel("frequency (Hz)"); ax[0].set_ylabel("T (°C)")
plt.colorbar(pc, ax=ax[0], label="log₁₀ ε″"); ax[0].set_title("loss map: the relaxation peak moves with T"); ax[0].grid(False)
for fx, col in [(50, BLUE), (1e3, ORANGE), (1e5, GREEN)]:
    i = np.argmin(np.abs(f2 - fx))
    ax[1].semilogy(T - 273.15, epp[:, i], color=col, label=f"{fx:g} Hz")
ax[1].set_xlabel("T (°C)"); ax[1].set_ylabel("ε″"); ax[1].legend(); ax[1].set_ylim(1e-2, 50)
ax[1].set_title("isochronal: peak at T_m, conduction at high T")
plt.tight_layout(); plt.show()

# %% [markdown]
# Heat raises the conductivity, the conductivity raises the losses, the losses raise the temperature: the route
# to **thermal breakdown** (next lecture).
#
# # Part 3 – Dielectric losses
#
# ## 7 Conduction and displacement current, $\tan\delta$
#
# **Predict:** the COMSOL capacitor has glass with $\sigma = 10^{-14}$ S/m. Below which frequency does the
# conduction current exceed the displacement current?
#
# In a real dielectric two currents flow through the same volume: the **conduction** current $\sigma\mathbf E$ of
# free charge and the **displacement** current $\partial\mathbf D/\partial t$, which for $e^{j\omega t}$ becomes
# $j\omega\varepsilon_0\varepsilon_r\mathbf E$. Together
# $$\mathbf J = \bigl(\sigma + j\omega\varepsilon_0\varepsilon_r\bigr)\mathbf E
#   = j\omega\varepsilon_0\Bigl(\varepsilon' - j\varepsilon'' - j\frac{\sigma}{\omega\varepsilon_0}\Bigr)\mathbf E .$$
# Everything in phase with $\mathbf E$ dissipates: the conduction current and the polarization loss
# $\omega\varepsilon_0\varepsilon''$. The **loss tangent** is the ratio of the in-phase to the out-of-phase current,
# $$\tan\delta = \frac{\sigma + \omega\varepsilon_0\varepsilon''}{\omega\varepsilon_0\varepsilon'},\qquad
#   P = \omega C U^2\tan\delta\ \ (\text{RMS}),\qquad f_c = \frac{\sigma}{2\pi\varepsilon_0\varepsilon'} .$$
# Below $f_c$ conduction dominates, above it displacement. The two descriptions – an ideal capacitor plus a
# conductance, or one complex permittivity $\varepsilon'' _{eff} = \varepsilon'' + \sigma/\omega\varepsilon_0$ –
# carry the same information; at one frequency they cannot be told apart.

# %%
print(f"glass of the COMSOL model: f_c = {1e-14 / (2 * np.pi * EPS0 * 4.2):.1e} Hz")
for fx in (50, 1e5):
    print(f"1 µF, 230 V RMS, tan d = 1e-3 at {fx:g} Hz: P = {2 * np.pi * fx * 1e-6 * 230**2 * 1e-3:.3g} W")

# %% [markdown]
# For the glass the crossover lies at 40 µHz – the COMSOL model is an almost ideal capacitor at all its
# frequencies. To see the transition we give the dielectric a larger conductivity. The **COMSOL dataset**
# `cap_uniform.csv` contains the same 3D model with $\varepsilon_r$ between 2 and 10 and $\sigma$ between
# $10^{-12}$ and $10^{-6}$ S/m, at 25 frequencies from 1 Hz to 1 MHz; we compare it with our own FEM and with the
# parallel-RC formula $\tan\delta = 1/(\omega R_pC_p)$.

# %%
cu = pd.read_csv(fetch("cap_uniform.csv"))
cu["C"] = cu.ImY / (2 * np.pi * cu.f); cu["tand"] = cu.ReY / cu.ImY
print(f"COMSOL dataset: {cu.cid.nunique()} cases x {cu.f.nunique()} frequencies")
ref = cu[cu.cid == "U00"]
print(f"case U00 (the library model): C = {ref.C.mean() * 1e12:.3f} pF at all frequencies, "
      f"G = {ref.ReY.mean():.4e} S")

picks = cu.groupby("cid").first().sort_values("sig")
picks = picks.iloc[[2, len(picks) // 2, -2]]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
t0 = time.time(); nsolve = 0
for (cid, row), col in zip(picks.iterrows(), (BLUE, ORANGE, GREEN)):
    d_ = cu[cu.cid == cid]
    c_ = Capacitor(); c_.set_materials([(1.0, row.eps, row.sig)])
    Yp = np.array([c_.solve(fx) for fx in d_.f]); nsolve += len(d_)
    lab = f"εr = {row.eps:.1f}, σ = {row.sig:.1e} S/m"
    ax[0].semilogx(d_.f, d_.C * 1e12, "o", color=col, ms=4, label="COMSOL, " + lab)
    ax[0].semilogx(d_.f, Yp.imag / (2 * np.pi * d_.f) * 1e12, "-", color=col)
    ax[1].loglog(d_.f, d_.ReY, "o", color=col, ms=4); ax[1].loglog(d_.f, Yp.real, "-", color=col)
    ax[2].loglog(d_.f, d_.tand, "o", color=col, ms=4); ax[2].loglog(d_.f, Yp.real / Yp.imag, "-", color=col)
    fc = row.sig / (2 * np.pi * EPS0 * row.eps)
    ax[2].axvline(fc, color=col, ls=":", lw=0.8)
ax[0].set_ylabel("C = Im Y / ω (pF)"); ax[1].set_ylabel("G = Re Y (S)"); ax[2].set_ylabel("tan δ = G / ωC")
ax[2].axhline(1, color=GREY, lw=0.8)
for a in ax:
    a.set_xlabel("f (Hz)"); a.set_xlim(0.7, 1.5e6)
ax[0].legend(fontsize=7); ax[2].set_title("dotted: f_c = σ / 2πε₀εᵣ (tan δ = 1)")
plt.tight_layout(); plt.show()
print(f"points: COMSOL, lines: own FEM ({(time.time() - t0) / nsolve * 1e3:.0f} ms per frequency)")

# %% [markdown]
# Capacitance and conductance do not depend on frequency – the material constants do not – but $\tan\delta$ falls
# as $1/\omega$ and crosses 1 exactly at $f_c$: a pure conduction loss. A **leaky capacitor** is fully described
# by the parallel RC circuit.
#
# ## 8 Debye relaxation in the capacitor and the Cole–Cole plot
#
# **Predict:** a dielectric with a Debye relaxation at $\tau$ = 1 ms fills the capacitor. At which frequency is
# the loss power per cycle the largest? And the loss power itself?
#
# A relaxation can be drawn as an equivalent circuit (**Debye circuit**): $C_\infty$ for the instantaneous
# (electronic, ionic) polarization, a branch $R_r$–$C_r$ in series for the dipoles ($C_r\propto\varepsilon_s -
# \varepsilon_\infty$, $\tau = R_rC_r$) and a resistor $R$ for the DC conduction. At low frequency $C_r$ charges
# fully ($\varepsilon' = \varepsilon_s$); at high frequency the branch is resistive ($\varepsilon' = \varepsilon_\infty$)
# but still conducts: the **AC conductivity** $\sigma_{ac} = \omega\varepsilon_0\varepsilon''$ rises to a plateau.
#
# The dataset `cap_debye.csv` contains the 3D COMSOL capacitor with a Debye dielectric,
# $\varepsilon_r = \varepsilon_\infty + \Delta\varepsilon/(1 + j\omega\tau)$, and a small DC conductivity. From the
# “measured” admittance we recover the permittivity as a dielectric spectrometer does:
# $\varepsilon^*_{app} = Y/(j\omega C_{geo})$, where $C_{geo}$ is the capacitance of the empty cell.

# %%
cd_ = pd.read_csv(fetch("cap_debye.csv"))
c_air = Capacitor(); c_air.set_materials([(1.0, 1.0, 0.0)])
C_empty = c_air.solve(1.0).imag / (2 * np.pi)
C_plate = EPS0 * np.pi * 0.1**2 / 0.03
row = cd_.groupby("cid").first().iloc[np.argmin(np.abs(np.log10(cd_.groupby("cid").first().tau) + 3))]
d_ = cd_[cd_.cid == row.name]
w_ = 2 * np.pi * d_.f.values
Yc = d_.ReY.values + 1j * d_.ImY.values
eps_app = Yc / (1j * w_ * C_plate)                 # spectrometer without a guard ring: C_geo = eps0 A / d
c_ = Capacitor(); c_.set_materials([(1.0, lambda fx: row.einf + row.de / (1 + 2j * np.pi * fx * row.tau), row.sig)])
Yp = np.array([c_.solve(fx) for fx in d_.f])
true = row.einf + row.de / (1 + 1j * w_ * row.tau) - 1j * row.sig / (w_ * EPS0)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogx(d_.f, eps_app.real, "o", color=BLUE, ms=4, label="ε′ from COMSOL Y")
ax[0].semilogx(d_.f, (Yp / (1j * w_ * C_plate)).real, "-", color=BLUE, label="own FEM")
ax[0].semilogx(d_.f, true.real, "--", color=GREY, label="material (true)")
ax[0].semilogx(d_.f, -eps_app.imag, "o", color=ORANGE, ms=4, label="ε″")
ax[0].semilogx(d_.f, -(Yp / (1j * w_ * C_plate)).imag, "-", color=ORANGE)
ax[0].semilogx(d_.f, -true.imag, "--", color=GREY)
ax[0].set_yscale("log"); ax[0].set_xlabel("f (Hz)"); ax[0].legend(fontsize=7)
ax[0].set_title(f"Debye: εs = {row.einf + row.de:.1f}, ε∞ = {row.einf:.1f}, τ = {row.tau * 1e3:.2f} ms")
ax[1].plot(eps_app.real, -eps_app.imag, "o-", color=BLUE, ms=3, label="from COMSOL Y (no guard ring)")
ax[1].plot(true.real, -true.imag, "--", color=GREY, label="material")
th = np.linspace(0, np.pi, 100)
ax[1].plot(row.einf + row.de / 2 * (1 + np.cos(th)), row.de / 2 * np.sin(th), ":", color=GREEN, label="Debye semicircle")
ax[1].set_xlabel("ε′"); ax[1].set_ylabel("ε″"); ax[1].set_ylim(0, row.de); ax[1].set_aspect("equal", "box")
ax[1].legend(fontsize=7); ax[1].set_title("Cole–Cole plot")
ax[2].loglog(d_.f, w_ * EPS0 * (-eps_app.imag), "o-", color=BLUE, ms=3)
ax[2].set_xlabel("f (Hz)"); ax[2].set_ylabel("σ_ac = ωε₀ε″ (S/m)"); ax[2].set_title("AC conductivity")
plt.tight_layout(); plt.show()
print(f"empty cell: C_geo = {C_empty * 1e12:.2f} pF vs eps0 A/d = {C_plate * 1e12:.2f} pF "
      f"-> without a guard ring the apparent permittivity is off by up to {100 * (C_empty / C_plate - 1):.0f} %")

# %% [markdown]
# The Cole–Cole plot of the capacitor is the Debye **semicircle**, slightly enlarged – the fringing field in the
# air adds to the measured capacitance – and at low frequency the DC conduction makes $\varepsilon''$ rise without
# limit (the “tail” on the right). The loss **per cycle** peaks at $\omega\tau = 1$; the loss **power**
# $\propto\omega\varepsilon''$ keeps growing up to the plateau of $\sigma_{ac}$.
#
# ## 9 Maxwell–Wagner: two layers
#
# **Predict:** an insulation consists of a dry layer (polyethylene-like, $\varepsilon_r = 2.2$,
# $\sigma = 10^{-12}$ S/m, 1 cm) and a moist layer ($\varepsilon_r = 6$, $\sigma = 10^{-8}$ S/m, 2 cm). Which layer
# carries the larger field at 50 kHz, and which one at 1 Hz?
#
# Each layer is a lossy capacitor; in series they behave like **one** material with a relaxation that none of the
# layers has – the **interfacial (Maxwell–Wagner) polarization**: free charge piles up at the interface. For
# layers of thickness $d_1, d_2$ (plate geometry),
# $$Y = \Bigl(\frac{1}{Y_1} + \frac{1}{Y_2}\Bigr)^{-1},\qquad Y_i = (\sigma_i + j\omega\varepsilon_0\varepsilon_i)\frac{A}{d_i},
#   \qquad \tau_{MW} = \varepsilon_0\,\frac{\varepsilon_1d_2 + \varepsilon_2d_1}{\sigma_1d_2 + \sigma_2d_1}.$$
# The current density is the same in both layers, so the fields divide as
# $E_1/E_2 = |\sigma_2 + j\omega\varepsilon_0\varepsilon_2| / |\sigma_1 + j\omega\varepsilon_0\varepsilon_1|$:
# **at high frequency the permittivities decide** ($E_1/E_2 = \varepsilon_2/\varepsilon_1$, the low-$\varepsilon$
# layer carries the higher field), **under DC the conductivities** ($E_1/E_2 = \sigma_2/\sigma_1$).

# %%
cl = pd.read_csv(fetch("cap_layers.csv"))
L0 = cl.groupby("cid").first().loc["L00"]
dL = cl[cl.cid == "L00"]
d1, d2 = L0.d1 * CM, 3 * CM - L0.d1 * CM
w_ = 2 * np.pi * dL.f.values
Y1 = (L0.sig1 + 1j * w_ * EPS0 * L0.eps1) * np.pi * 0.1**2 / d1
Y2 = (L0.sig2 + 1j * w_ * EPS0 * L0.eps2) * np.pi * 0.1**2 / d2
Yf = 1 / (1 / Y1 + 1 / Y2)
cap2 = Capacitor(extra_z=(d1,)); cap2.set_materials([(d1 / (3 * CM), L0.eps1, L0.sig1), (d2 / (3 * CM), L0.eps2, L0.sig2)])
Yp = np.array([cap2.solve(fx) for fx in dL.f])
tau_mw = EPS0 * (L0.eps1 * d2 + L0.eps2 * d1) / (L0.sig1 * d2 + L0.sig2 * d1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].semilogx(dL.f, dL.ImY / w_ / C_plate, "o", color=BLUE, ms=4, label="ε′_app COMSOL")
ax[0].semilogx(dL.f, Yp.imag / w_ / C_plate, "-", color=BLUE, label="own FEM")
ax[0].semilogx(dL.f, Yf.imag / w_ / C_plate, "--", color=GREY, label="series-layer formula")
ax[0].semilogx(dL.f, dL.ReY / w_ / C_plate, "o", color=ORANGE, ms=4, label="ε″_app COMSOL")
ax[0].semilogx(dL.f, Yp.real / w_ / C_plate, "-", color=ORANGE); ax[0].semilogx(dL.f, Yf.real / w_ / C_plate, "--", color=GREY)
ax[0].axvline(1 / (2 * np.pi * tau_mw), color=GREEN, ls=":", label="1/(2π τ_MW)")
ax[0].set_yscale("log"); ax[0].set_xlabel("f (Hz)"); ax[0].legend(fontsize=7); ax[0].set_title("apparent permittivity")
ratio_f = np.abs(L0.sig2 + 1j * w_ * EPS0 * L0.eps2) / np.abs(L0.sig1 + 1j * w_ * EPS0 * L0.eps1)
ax[1].semilogx(dL.f, dL.E1_avg / dL.E2_avg, "o", color=BLUE, ms=4, label="COMSOL (layer averages)")
ax[1].semilogx(dL.f, ratio_f, "--", color=GREY, label="|κ₂| / |κ₁|")
ax[1].axhline(L0.eps2 / L0.eps1, color=ORANGE, ls=":", label="ε₂/ε₁ (AC limit)")
ax[1].set_yscale("log"); ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel("E₁ / E₂"); ax[1].legend(fontsize=7)
ax[1].set_title("field in the dry layer / moist layer")
for fx, col in [(1.0, BLUE), (1e5, ORANGE)]:
    cap2.solve(fx, U=1e4); Er2, Ez2, _ = cap2.field()
    on_axis = cap2.cent[:, 0] < 0.5 * CM
    zc = cap2.cent[on_axis, 1]; o = np.argsort(zc)
    ax[2].plot(zc[o] / CM, np.hypot(np.abs(Er2), np.abs(Ez2))[on_axis][o] / 1e3, color=col, label=f"{fx:g} Hz")
ax[2].set_xlim(8.3, 11.7); ax[2].set_xlabel("z (cm) on the axis"); ax[2].set_ylabel("|E| (kV/m) at 10 kV")
ax[2].axvspan(8.5, 8.5 + L0.d1, color=GREY, alpha=0.15); ax[2].text(8.6, 50, "dry", fontsize=8)
ax[2].legend(fontsize=8); ax[2].set_title("field profile across the gap")
plt.tight_layout(); plt.show()
print(f"tau_MW = {tau_mw * 1e3:.2f} ms  ->  loss peak at {1 / (2 * np.pi * tau_mw):.1f} Hz")

# %% [markdown]
# Two loss-free-looking materials in series create a **large apparent permittivity at low frequency and a loss
# peak** at $1/2\pi\tau_{MW}$ – a fingerprint that dielectric spectroscopy uses to detect moisture in transformer
# insulation. The field profile shows the design rule for layered insulation: under AC the field crowds into the
# low-$\varepsilon$ (dry) layer; under DC (here 1 Hz is already “DC”) the poorly conducting layer takes almost all
# the voltage – a cable designed for AC can fail under DC.
#
# ## 10 A void in the insulation
#
# **Predict:** a thin, coin-shaped air bubble sits in the glass. Is the field inside the bubble weaker or
# stronger than in the glass around it?
#
# At the flat faces of the void the normal component of $\mathbf D$ is continuous (no free charge), so
# $\varepsilon_0E_{void} = \varepsilon_0\varepsilon_rE_{glass}$: a **flat** void carries $\varepsilon_r$ times the
# field of the glass around it. For a flat void of height $h$ in a gap $d$ (voltage $U$, undisturbed field
# $E_0 = U/d$) the voltage divides as in two capacitors in series,
# $$E_{void} = \frac{\varepsilon_r}{1 + (\varepsilon_r - 1)\,h/d}\,E_0 \;\approx\; \varepsilon_rE_0 ,$$
# while a small **spherical** void carries only $E_{void} = \frac{3\varepsilon_r}{2\varepsilon_r + 1}E_0$ – between 1
# and 1.5 times. Air breaks down at about 3 MV/m (much less in a small void at low pressure – next lecture): voids
# are where **partial discharges** start. The dataset `cap_void.csv` holds COMSOL runs with voids of different
# diameter, height and glass permittivity; we compare the average field in the void with the flat-void formula.

# %%
cv = pd.read_csv(fetch("cap_void.csv"))
cv1 = cv[cv.f == cv.f.min()].copy()
E0, dgap = 1e4 / (3 * CM), 3 * CM
flat = lambda er_, h: er_ / (1 + (er_ - 1) * h / dgap)
cv1["aspect"] = 2 * cv1.rv / cv1.hv
cv1["rel"] = cv1.E1_avg / E0 / flat(cv1.eps, cv1.hv * CM)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sc = ax[0].scatter(cv1.aspect, cv1.rel, c=cv1.eps, cmap="viridis", vmin=2, vmax=10, s=40, label="COMSOL")
plt.colorbar(sc, ax=ax[0], label="εr of the glass")
hv = 0.2 * CM
for er_ in (2.0, 6.0, 10.0):
    rr = []
    for a_ in (1, 2, 4, 8, 16, 32, 64):
        rv = a_ * hv / 2
        c_ = Capacitor(extra_z=(1.5 * CM - hv / 2, 1.5 * CM + hv / 2), extra_r=(rv,), h_coarse=1.0 * CM)
        c_.set_materials([(1.0, er_, 0.0)], void=(rv, hv, 1.0, 0.0)); c_.solve(50.0, U=1e4)
        Erv, Ezv, _ = c_.field(); E_ = np.hypot(np.abs(Erv), np.abs(Ezv))
        cr, cz = c_.cent.T; zm = sum(c_.zgap) / 2
        s1 = (cr < rv) & (np.abs(cz - zm) < hv / 2)
        rr.append((a_, (E_[s1] * c_.w[s1]).sum() / c_.w[s1].sum() / E0 / flat(er_, hv)))
    rr = np.array(rr); colr = plt.cm.viridis((er_ - 2) / 8)
    ax[0].plot(rr[:, 0], rr[:, 1], "-", color=colr, lw=1.2)
    ax[0].plot(1, 3 * er_ / (2 * er_ + 1) / flat(er_, hv), "s", mfc="none", mec=colr, ms=8)
ax[0].axhline(1, color=GREY, ls=":"); ax[0].text(20, 1.02, "flat-void formula", fontsize=8)
ax[0].set_xscale("log"); ax[0].set_xlabel("void diameter / height"); ax[0].set_ylabel("E_void / flat-void formula")
ax[0].set_title("points: COMSOL, lines: own FEM (h = 2 mm), squares: sphere")
hv, rv = 0.2 * CM, 1.0 * CM
c_ = Capacitor(extra_z=(1.5 * CM - hv / 2, 1.5 * CM + hv / 2), extra_r=(rv,), h_fine=0.02 * CM)
c_.set_materials([(1.0, 4.2, 0.0)], void=(rv, hv, 1.0, 0.0)); c_.solve(50.0, U=1e4)
Erv, Ezv, _ = c_.field()
tc = ax[1].tripcolor(c_.nodes[:, 1] / CM, c_.nodes[:, 0] / CM, c_.tri,
                     np.where(c_.active, np.hypot(np.abs(Erv), np.abs(Ezv)) / 1e3, np.nan), cmap="inferno", vmax=1600)
plt.colorbar(tc, ax=ax[1], label="|E| (kV/m) at 10 kV")
ax[1].set_xlim(8.3, 11.7); ax[1].set_ylim(0, 3); ax[1].set_aspect("equal"); ax[1].grid(False)
ax[1].set_xlabel("z (cm)"); ax[1].set_ylabel("r (cm)"); ax[1].set_title("void 2 cm × 2 mm in glass (εr = 4.2)")
plt.tight_layout(); plt.show()
v0 = cv1[cv1.cid == "V00"].iloc[0]
print(f"case V00 (void 2 cm x 2 mm, er = 4.2): E_void = {v0.E1_avg / 1e3:.0f} kV/m = {v0.E1_avg / E0:.2f} E0 "
      f"(flat-void formula {flat(4.2, 0.2 * CM):.2f} E0, sphere {3 * 4.2 / 9.4:.2f} E0)")

# %% [markdown]
# Wide, flat voids reach the flat-void field ($\approx\varepsilon_rE_0$), round ones much less; the field is highest
# in the middle of a flat void and drops near its rim. In high-voltage insulation the solid carries 3–5 MV/m – a
# flat void in a material with $\varepsilon_r = 4$ then sees 12–20 MV/m and discharges. Impregnation (oil-paper),
# vacuum casting (epoxy) and extrusion without bubbles (XLPE) exist to avoid exactly this.
#
# # Part 4 – Ferroelectrics
#
# ## 11 Spontaneous polarization: the Landau picture and why it fails
#
# **Predict:** the coercive field of a single, perfect BaTiO₃ crystal follows from its free energy. Real BaTiO₃
# ceramics switch at about 0.1–0.5 MV/m. Is the ideal crystal harder or easier to switch?
#
# Below the Curie temperature a **ferroelectric** has a spontaneous polarization that a field can switch
# (BaTiO₃, PZT). Landau's free energy expands the energy density in powers of $P$:
# $$F(P) = \tfrac12 a_0(T - T_0)P^2 + \tfrac14 bP^4 - EP .$$
# Above $T_0$ the minimum is $P = 0$ and $\varepsilon_r - 1 = 1/(\varepsilon_0a_0(T - T_0))$ – the **Curie–Weiss**
# law with the Curie constant $C = 1/(\varepsilon_0a_0)$. Below $T_0$ two minima $\pm P_s$ appear, and a single
# domain switches when one minimum disappears, at the **intrinsic coercive field**
# $E_c = \frac{2}{3\sqrt3}\,\frac{|a|^{3/2}}{\sqrt b}$, $a = a_0(T - T_0)$.

# %%
C_cw, T0_, Ps_ = 1.5e5, 390.0, 0.26                       # BaTiO3-like: Curie constant (K), T0 (K), Ps at 300 K
a0 = 1 / (EPS0 * C_cw)
a_ = a0 * (300 - T0_); b_ = -a_ / Ps_**2
Ec_int = 2 / (3 * np.sqrt(3)) * abs(a_)**1.5 / np.sqrt(b_)
Pp = np.linspace(-0.4, 0.4, 801)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for Ex, col in [(0, BLUE), (0.5 * Ec_int, ORANGE), (1.05 * Ec_int, RED)]:
    ax[0].plot(Pp, (0.5 * a_ * Pp**2 + 0.25 * b_ * Pp**4 - Ex * Pp) / 1e6, color=col, label=f"E = {Ex / 1e6:.1f} MV/m")
ax[0].set_xlabel("P (C/m²)"); ax[0].set_ylabel("F (MJ/m³)"); ax[0].legend(fontsize=8); ax[0].set_title("Landau free energy at 300 K")
Ebranch = a_ * Pp + b_ * Pp**3                            # dF/dP = 0: all equilibria
stable = a_ + 3 * b_ * Pp**2 > 0
ax[1].plot(Ebranch[stable] / 1e6, Pp[stable], ".", color=BLUE, ms=2, label="stable")
ax[1].plot(Ebranch[~stable] / 1e6, Pp[~stable], ".", color=GREY, ms=1, label="unstable")
ax[1].set_xlim(-15, 15); ax[1].set_xlabel("E (MV/m)"); ax[1].set_ylabel("P (C/m²)"); ax[1].legend(fontsize=8)
ax[1].set_title(f"single domain: E_c = {Ec_int / 1e6:.1f} MV/m")
TT = np.linspace(300, 600, 300)
ax[2].plot(TT - 273.15, np.where(TT > T0_, C_cw / (TT - T0_), np.nan), color=BLUE)
ax[2].set_yscale("log"); ax[2].set_xlabel("T (°C)"); ax[2].set_ylabel("εr above T₀"); ax[2].set_title("Curie–Weiss law")
plt.tight_layout(); plt.show()

# %% [markdown]
# The perfect crystal would need about 7 MV/m – **tens of times more** than real ferroelectrics. Real materials
# switch by moving **domain walls** that nucleate at defects, exactly like soft magnets (notebook
# `04_magnetism`: Stoner–Wohlfarth vs. domain walls). Engineering models therefore describe the loop
# phenomenologically.
#
# ## 12 The Jiles–Atherton model of a PZT actuator
#
# The second COMSOL model (*Hysteresis in Ferroelectric Material*) is a PZT-5A disc (radius 12.7 mm, thickness
# 0.254 mm) between two electrodes, 2D axisymmetric electrostatics with COMSOL's **Jiles–Atherton** ferroelectric
# material model; the voltage $V_{max}\sin(2\pi t)$ is stepped through several cycles. The model splits the
# polarization into a reversible part (bending of pinned domain walls) and an irreversible part (wall jumps):
# $$P = c\,P_{an} + (1 - c)P_{irr},\qquad P_{an} = P_sL\!\left(\frac{E_{eff}}{a}\right),\quad
#   L(x) = \coth x - \frac1x,\quad E_{eff} = E + \alpha P,$$
# $$\frac{\mathrm dP_{irr}}{\mathrm dE_{eff}} = \frac{P_{an} - P_{irr}}{k}\quad\text{if the field change drives }P_{irr}
#   \text{ towards } P_{an},\ \text{else } 0 .$$
# $P_{an}$ is the **anhysteretic** curve (no pinning), $a$ sets its width (domain-wall density), $\alpha$ couples the
# domains (mean field), $k$ is the **pinning** strength (≈ coercive field) and $c$ the reversible fraction. For
# PZT-5A (Smith & Ounaies 2000): $P_s$ = 0.49 C/m², $a$ = 0.44 MV/m, $\alpha$ = 3.6 MV·m/C, $c$ = 0.18,
# $k$ = 1.9 MV/m. The disc is thin (radius/thickness = 50), so at its centre $E = V/h$ is uniform and the model
# reduces to one ODE in $E$ – our Python version. The strong mean-field coupling ($\alpha P_s/a = 4$) makes the
# switching an avalanche, so each step solves the implicit equation for $P$ by bracketing.

# %%
PZT5A = dict(Ps=0.49, a=4.4e5, alpha=3.6e6, c=0.18, k=1.9e6)
H0 = 0.01 * 0.0254                                         # actuator thickness (m)


def langevin(x):
    x = np.asarray(x, float); small = np.abs(x) < 1e-4; xs = np.where(small, 1.0, x)
    return np.where(small, x / 3 - x**3 / 45, 1 / np.tanh(xs) - 1 / xs)


def ja_loop(E, Ps=0.49, a=4.4e5, alpha=3.6e6, c=0.18, k=1.9e6, ngrid=801):
    """Polarization (C/m²) along the field history E (V/m), starting from the unpolarized state."""
    Pg = np.linspace(-Ps, Ps, ngrid) * 0.9999            # candidate values of the new polarization
    P = np.zeros(len(E)); p, pirr = 0.0, 0.0; ee_old = E[0]
    for i in range(1, len(E)):
        ee = E[i] + alpha * Pg
        pan = Ps * langevin(ee / a); dee = ee - ee_old
        move = (pan - pirr) * dee > 0
        pirr_new = np.where(move, pan + (pirr - pan) * np.exp(-np.abs(dee) / k), pirr)   # exact relaxation
        g = Pg - (c * pan + (1 - c) * pirr_new)            # g(P) = 0 is the new state
        s = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
        if len(s):
            cand = Pg[s] - g[s] * (Pg[s + 1] - Pg[s]) / (g[s + 1] - g[s])
            root = cand[np.argmin(np.abs(cand - p))]         # the root next to the previous state
        else:
            root = Pg[np.argmin(np.abs(g))]
        ee_r = E[i] + alpha * root; pan_r = Ps * langevin(ee_r / a); dd = ee_r - ee_old
        if (pan_r - pirr) * dd > 0:
            pirr = pan_r + (pirr - pan_r) * np.exp(-abs(dd) / k)
        p, ee_old = root, ee_r
        P[i] = p
    return P


def loop_metrics(E, P, n_cycle=200):
    """Remanent polarization, coercive field and loop area (J/m³ per cycle) of the last cycle (n_cycle steps)."""
    Ec_, Pc = E[-n_cycle - 1:], P[-n_cycle - 1:]
    dec = np.where((Ec_[:-1] > 0) & (Ec_[1:] <= 0))[0]
    Pr = np.interp(0, [Ec_[dec[0] + 1], Ec_[dec[0]]], [Pc[dec[0] + 1], Pc[dec[0]]]) if len(dec) else np.nan
    zc = np.where((Pc[:-1] > 0) & (Pc[1:] <= 0))[0]
    Ecoer = -np.interp(0, [Pc[zc[0] + 1], Pc[zc[0]]], [Ec_[zc[0] + 1], Ec_[zc[0]]]) if len(zc) else np.nan
    W = abs(np.sum(0.5 * (Pc[1:] + Pc[:-1]) * np.diff(Ec_)))
    return Pr, Ecoer, W


fe_cases = pd.read_csv(fetch("fe_cases.csv"))
fe = np.load(fetch("fe_loops.npz"))
t_fe = fe["t"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
print(f"{'Vmax':>6s} {'Pr COMSOL':>10s} {'Pr Python':>10s} {'Ec COMSOL':>10s} {'Ec Python':>10s} {'W COMSOL':>9s} {'W Python':>9s}")
for j, (cid, col) in enumerate(zip(["F00", "F01", "F02", "F03"], (BLUE, GREEN, RED, "#17becf"))):
    i = list(fe["cid"]).index(cid); Vmax = fe_cases.set_index("cid").loc[cid, "Vmax"]
    Ecs, Pcs = fe["E"][i].astype(float), fe["P"][i].astype(float)
    Epy = Vmax * np.sin(2 * np.pi * t_fe) / H0
    t0 = time.time(); Ppy = ja_loop(Epy, **PZT5A); t_ja = time.time() - t0
    ax[0].plot(Ecs / 1e6, Pcs, "o", color=col, ms=2, alpha=0.6)
    ax[0].plot(Epy / 1e6, Ppy, "-", color=col, lw=1, label=f"Vmax = {Vmax:.0f} V")
    mc, mp = loop_metrics(Ecs, Pcs), loop_metrics(Epy, Ppy)
    print(f"{Vmax:6.0f} {mc[0]:10.3f} {mp[0]:10.3f} {mc[1] / 1e6:10.2f} {mp[1] / 1e6:10.2f} {mc[2] / 1e6:9.2f} {mp[2] / 1e6:9.2f}")
    if cid == "F03":
        ax[1].plot(t_fe, Epy / 1e6 / 15, color=GREY, lw=0.8, label="E / 15 MV/m")
        ax[1].plot(t_fe, Pcs, "o", color=col, ms=2, label="P, COMSOL"); ax[1].plot(t_fe, Ppy, "-", color="k", lw=1, label="P, Python")
ax[0].set_xlabel("E (MV/m)"); ax[0].set_ylabel("P (C/m²)"); ax[0].legend(fontsize=8)
ax[0].set_title("points: COMSOL (centre of the disc), lines: Python Jiles–Atherton")
ax[1].set_xlabel("t (cycles)"); ax[1].legend(fontsize=8); ax[1].set_title("the first cycle starts from P = 0")
plt.tight_layout(); plt.show()
print(f"Python: {t_ja * 1e3:.0f} ms per run;  COMSOL: {fe_cases.solve_s.iloc[:4].mean():.1f} s per run "
      "(units: Pr C/m², Ec MV/m, W MJ/m³ per cycle)")

# %% [markdown]
# The few lines of Python reproduce COMSOL's loops: the remanent polarization within a few per cent, the coercive
# field within 10–30 % (the switching is an avalanche, and COMSOL integrates the same equations in a different
# discrete form, so the exact point where the branch jumps differs slightly). The loops are those of the centre of
# the disc; near its rim the field – and the polarization – differ.
#
# **What the loops tell an engineer:**
# * the **coercive field** of PZT is about 1 MV/m – a 0.25 mm actuator switches at about 250 V;
# * the **remanent polarization** grows with the amplitude until the loop saturates – a poled actuator keeps it,
#   which is what makes it piezoelectric;
# * the loop area $W = \oint E\,\mathrm dP$ is the energy lost per cycle and volume – a few MJ/m³, i.e. at 50 Hz
#   hundreds of MW/m³: driving a ferroelectric through its full loop heats it quickly; actuators and capacitors
#   operate on **minor loops**.
#
# ## 13 DC bias: why Class 2 ceramic capacitors lose capacitance
#
# **Predict:** a 10 µF X7R capacitor (BaTiO₃-based, $\varepsilon_r$ in the thousands) is used at its rated DC
# voltage. Does its small-signal capacitance stay 10 µF?
#
# The small-signal permittivity is the slope of a small **minor loop** around the bias point,
# $\varepsilon_{inc} = 1 + \frac{1}{\varepsilon_0}\frac{\Delta P}{\Delta E}$. With the Jiles–Atherton model we can
# measure it as an LCR meter does: apply the bias, then a small AC field.

# %%
def incremental_eps(Ebias_list, dE=0.05e6, **par):
    """Slope of the small minor loop (±dE) after ramping the field from 0 to each bias value (fresh sample)."""
    out = []
    for Eb in Ebias_list:
        ramp = np.linspace(0, Eb, 200)
        osc = Eb + dE * np.sin(2 * np.pi * np.linspace(0, 3, 300))
        P = ja_loop(np.r_[ramp, osc], **par)
        Po, Eo = P[-100:], osc[-100:]
        out.append(1 + (Po.max() - Po.min()) / (Eo.max() - Eo.min()) / EPS0)
    return np.array(out)


Eb = np.linspace(0, 4e6, 17)
eps_inc = incremental_eps(Eb, **PZT5A)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(Eb / 1e6, eps_inc / eps_inc[0], "o-", color=BLUE)
ax.set_xlabel("DC bias field (MV/m)"); ax.set_ylabel("ε_inc / ε_inc(0)")
ax.set_title("small-signal permittivity under DC bias (Jiles–Atherton PZT-5A)"); plt.tight_layout(); plt.show()
print(f"incremental permittivity at zero bias: {eps_inc[0]:.0f}, at 4 MV/m: {eps_inc[-1]:.0f}")

# %% [markdown]
# At small bias the permittivity first **rises**: near the coercive field the domain walls are most mobile (the
# “butterfly” maximum of a ferroelectric C–V curve). Beyond it the domains are pushed towards saturation and can no
# longer follow the small AC field: the permittivity – and the capacitance – drops several times. Data sheets of Class 2 capacitors (X7R, Y5V) show the
# same curve (often −50 to −80 % at the rated voltage); Class 1 (C0G, paraelectric) capacitors do not have it.
#
# ## 14 High-k gate dielectrics
#
# A MOSFET gate needs a large capacitance per area $C/A = \varepsilon_0\varepsilon_r/t$. Thinning SiO₂
# ($\varepsilon_r = 3.9$) below about 2 nm lets electrons **tunnel** through it; the tunnelling current falls
# exponentially with the thickness, $J \propto \exp(-2t\sqrt{2m^*\phi_B}/\hbar)$. A high-k material gives the same
# capacitance with a thicker layer: the **equivalent oxide thickness** is $\mathrm{EOT} = t\cdot3.9/\varepsilon_r$.

# %%
mstar, phiB = 0.4 * M_E, 3.1 * E_CH                         # effective mass and barrier height (SiO2-like)
kappa_t = 2 * np.sqrt(2 * mstar * phiB) / HBAR
for name, er_, phi in [("SiO2", 3.9, 3.1), ("HfO2", 22.0, 1.5)]:
    t_ = 1.0e-9 * er_ / 3.9                                 # physical thickness for EOT = 1 nm
    kap_ = 2 * np.sqrt(2 * mstar * phi * E_CH) / HBAR
    print(f"{name}: EOT 1 nm -> physical thickness {t_ * 1e9:4.1f} nm, C/A = {EPS0 * er_ / t_ * 1e2:.1f} µF/cm², "
          f"tunnelling factor exp(-2 t sqrt(2 m phi)/hbar) = {np.exp(-kap_ * t_):.1e}")

# %% [markdown]
# HfO₂ has a lower barrier, but five times the thickness wins by many orders of magnitude – the reason why every
# processor since 2007 has a hafnium-based gate dielectric. (Between the wires the opposite is needed: **low-k**
# insulation, $\varepsilon_r$ 2.5–3, reduces the RC delay and the crosstalk.)

# %% [markdown]
# # Part 5 – Measurement and AI
#
# ## 15 Which equivalent circuit? Fitting a measured spectrum
#
# **Predict:** an LCR meter measures a capacitor at one frequency and reports $C_p$ and $\tan\delta$. Can you tell
# from this measurement whether the loss comes from conduction or from a relaxation?
#
# An LCR meter or a dielectric spectrometer measures the complex admittance $Y(\omega)$ and fits it with an
# equivalent circuit:
# * **parallel RC** $\;Y = G + j\omega C$: $\tan\delta = 1/(\omega R_pC_p)$ – conduction loss;
# * **series RC** $\;Y = (R_s + 1/j\omega C_s)^{-1}$: $\tan\delta = \omega R_sC_s$ – electrode and lead resistance;
# * **Debye circuit** $\;Y = G + j\omega C_\infty + (R_r + 1/j\omega C_r)^{-1}$ – a relaxation plus conduction.
#
# Every circuit fits **any single** measurement exactly; only the frequency dependence separates them. We fit all
# three to a COMSOL spectrum of the Debye capacitor (`cap_debye.csv`) by least squares on $\log Y$.

# %%
from scipy.optimize import least_squares

d_ = cd_[cd_.cid == row.name]
w_ = 2 * np.pi * d_.f.values
Ym = d_.ReY.values + 1j * d_.ImY.values
models = {
    "parallel RC": (lambda p, w: 10**p[0] + 1j * w * 10**p[1], [-9, -10]),
    "series RC": (lambda p, w: 1 / (10**p[0] + 1 / (1j * w * 10**p[1])), [6, -10]),
    "Debye circuit": (lambda p, w: 10**p[0] + 1j * w * 10**p[1] + 1 / (10**p[2] + 1 / (1j * w * 10**p[3])),
                      [-12, -10, 6, -10]),
}
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].loglog(d_.f, d_.ImY / w_ * 1e12, "o", color="k", ms=4, label="COMSOL")
ax[1].loglog(d_.f, d_.ReY, "o", color="k", ms=4)
for (name, (Yf, p0)), col in zip(models.items(), (BLUE, ORANGE, GREEN)):
    res = least_squares(lambda p: np.r_[np.log(np.abs(Yf(p, w_) / Ym)), np.angle(Yf(p, w_) / Ym)], p0)
    Yfit = Yf(res.x, w_)
    rms = np.sqrt(np.mean(np.abs(np.log(Yfit / Ym))**2))
    ax[0].loglog(d_.f, Yfit.imag / w_ * 1e12, "-", color=col, label=f"{name} (rms error {rms:.1e})")
    ax[1].loglog(d_.f, Yfit.real, "-", color=col)
    if name == "Debye circuit":
        G_, Cinf, Rr, Cr = 10**res.x
        print(f"Debye-circuit fit: C_inf = {Cinf * 1e12:.1f} pF, C_r = {Cr * 1e12:.1f} pF, "
              f"tau = R_r C_r = {Rr * Cr * 1e3:.3f} ms (material: {row.tau * 1e3:.3f} ms), "
              f"(eps_s - eps_inf)/eps_inf = {Cr / Cinf:.2f} (material: {row.de / row.einf:.2f})")
ax[0].set_ylabel("C = Im Y / ω (pF)"); ax[1].set_ylabel("G = Re Y (S)")
for a in ax:
    a.set_xlabel("f (Hz)")
ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# Only the Debye circuit follows the whole spectrum, and its elements carry the physics: $R_rC_r$ is the relaxation
# time, $C_r/C_\infty$ the relaxation strength (the fringing field makes the capacitances, but not $\tau$, differ
# from the material values). Which circuit is right is decided by the **frequency dependence** – and even then not
# always uniquely: a conduction and a very slow relaxation look alike within a limited frequency window.
#
# ## 16 Neural-network surrogates of the COMSOL models
#
# **Predict:** one COMSOL run of the capacitor takes a few seconds, our own FEM a few hundredths of a second. How
# fast is a neural network trained on the COMSOL results – and how accurate?
#
# A **surrogate** is a cheap model trained on the results of an expensive simulation; it is used where the
# simulation must be repeated thousands of times (design optimization, parameter fitting, uncertainty studies,
# real-time control). We train small fully connected networks (PyTorch) on the COMSOL datasets of this notebook:
# 1. **two-layer insulation** (`cap_layers.csv`): layer thickness, permittivities, conductivities and frequency
#    → capacitance, conductance and the field ratio of the layers;
# 2. **ferroelectric actuator** (`fe_loops.npz`): the five Jiles–Atherton parameters and the voltage amplitude
#    → the whole steady hysteresis loop;
# 3. the **inverse** problem: a measured loop → the material parameters.
#
# The data are split **by case** (each COMSOL run belongs to the training, validation or test set as a whole), so
# the test measures how well the network generalizes to designs it has never seen.

# %%
import torch
torch.manual_seed(0); np.random.seed(0)


class MLP(torch.nn.Module):
    def __init__(self, n_in, n_out, width=64, depth=3):
        super().__init__()
        layers, n = [], n_in
        for _ in range(depth):
            layers += [torch.nn.Linear(n, width), torch.nn.Tanh()]; n = width
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(n, n_out))

    def forward(self, x):
        return self.net(x)


def train(X, Y, itr, iva, width=64, depth=3, epochs=3000, lr=3e-3, wd=1e-6):
    """Standardize inputs and outputs, train with Adam (full batch), keep the best validation state."""
    xm, xs = X[itr].mean(0), X[itr].std(0) + 1e-12
    ym, ys = Y[itr].mean(0), Y[itr].std(0) + 1e-12
    Xt = torch.tensor((X - xm) / xs, dtype=torch.float32); Yt = torch.tensor((Y - ym) / ys, dtype=torch.float32)
    net = MLP(X.shape[1], Y.shape[1], width, depth)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=200)
    best, state = np.inf, None
    for ep in range(epochs):
        opt.zero_grad()
        loss = ((net(Xt[itr]) - Yt[itr])**2).mean(); loss.backward(); opt.step()
        with torch.no_grad():
            lv = ((net(Xt[iva]) - Yt[iva])**2).mean().item()
        sched.step(lv)
        if lv < best:
            best, state = lv, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    predict = lambda Xn: net(torch.tensor((Xn - xm) / xs, dtype=torch.float32)).detach().numpy() * ys + ym
    return predict, net


def split_cases(cids, n_val, n_test, seed=1):
    u = np.array(sorted(set(cids))); rng = np.random.default_rng(seed); rng.shuffle(u)
    te, va = set(u[:n_test]), set(u[n_test:n_test + n_val])
    cids = np.asarray(cids)
    return (np.where([c not in te and c not in va for c in cids])[0], np.where([c in va for c in cids])[0],
            np.where([c in te for c in cids])[0])


# %% [markdown]
# ### 16.1 Two-layer insulation: pure network versus physics + network
#
# Besides a pure network we train a **hybrid**: the series-layer formula of section 9 provides the physics, the
# network learns only the correction (fringing field, edge effects) as the logarithm of the ratio COMSOL/formula.

# %%
cl = pd.read_csv(fetch("cap_layers.csv"))
d1 = cl.d1.values * CM; d2 = 3 * CM - d1; Ael = np.pi * 0.1**2; w_ = 2 * np.pi * cl.f.values
Yform = 1 / (1 / ((cl.sig1 + 1j * w_ * EPS0 * cl.eps1).values * Ael / d1) + 1 / ((cl.sig2 + 1j * w_ * EPS0 * cl.eps2).values * Ael / d2))
Ecom = cl.ImY.values / w_; Gcom = cl.ReY.values
ratio_c = (cl.E1_avg / cl.E2_avg).values
ratio_f = np.abs(cl.sig2 + 1j * w_ * EPS0 * cl.eps2).values / np.abs(cl.sig1 + 1j * w_ * EPS0 * cl.eps1).values
X = np.c_[cl.d1, cl.eps1, cl.eps2, np.log10(cl.sig1), np.log10(cl.sig2), np.log10(cl.f)]
Y_dnn = np.c_[np.log10(Ecom), np.log10(Gcom), np.log10(ratio_c)]
Y_hyb = np.c_[np.log10(Ecom / (Yform.imag / w_)), np.log10(Gcom / Yform.real), np.log10(ratio_c / ratio_f)]
itr, iva, ite = split_cases(cl.cid, 15, 20)
t0 = time.time()
pred_dnn, net_l = train(X, Y_dnn, itr, iva)
pred_hyb, _ = train(X, Y_hyb, itr, iva)
print(f"training: {time.time() - t0:.0f} s; {len(set(cl.cid[itr]))} training cases, {len(set(cl.cid[ite]))} test cases")
P_dnn = 10**pred_dnn(X[ite]); P_hyb = 10**pred_hyb(X[ite]) * np.c_[Yform.imag[ite] / w_[ite], Yform.real[ite], ratio_f[ite]]
truth = np.c_[Ecom[ite], Gcom[ite], ratio_c[ite]]
P_form = np.c_[Yform.imag[ite] / w_[ite], Yform.real[ite], ratio_f[ite]]
names = ["capacitance", "conductance", "field ratio E1/E2"]
print(f"{'median / max relative error (test cases)':42s}" + "".join(f"{n:>22s}" for n in names))
for lab, Pp in [("series-layer formula", P_form), ("DNN (COMSOL data only)", P_dnn), ("hybrid (formula + DNN)", P_hyb)]:
    err = np.abs(Pp / truth - 1) * 100
    print(f"{lab:42s}" + "".join(f"{np.median(e):10.2f} / {e.max():7.1f} %" for e in err.T))

# %%
# speed: COMSOL (stored solve times), own FEM and the network for one evaluation (one design, one frequency)
t_comsol = cl.groupby("cid").solve_s.first().mean() / cl.f.nunique()
c_ = Capacitor(extra_z=(1.0 * CM,)); c_.set_materials([(1 / 3, 2.2, 1e-12), (2 / 3, 6.0, 1e-8)])
t0 = time.time(); [c_.solve(50.0) for _ in range(5)]; t_fem = (time.time() - t0) / 5
Xb = np.repeat(X[:1], 10000, axis=0)
t0 = time.time(); pred_hyb(Xb); t_nn = (time.time() - t0) / 10000
print(f"COMSOL 3D: {t_comsol * 1e3:8.1f} ms   own 2D FEM: {t_fem * 1e3:8.2f} ms   DNN: {t_nn * 1e6:8.2f} µs per evaluation")

case = cl.cid.values[ite][0]
s = (cl.cid == case).values
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].loglog(cl.f[s], Ecom[s] * 1e12, "o", color="k", ms=4, label="COMSOL")
ax[0].loglog(cl.f[s], 10**pred_dnn(X[s])[:, 0] * 1e12, "-", color=ORANGE, label="DNN")
ax[0].loglog(cl.f[s], 10**pred_hyb(X[s])[:, 0] * Yform.imag[s] / w_[s] * 1e12, "--", color=BLUE, label="hybrid")
ax[0].set_ylabel("C = Im Y / ω (pF)")
ax[1].loglog(cl.f[s], ratio_c[s], "o", color="k", ms=4)
ax[1].loglog(cl.f[s], 10**pred_dnn(X[s])[:, 2], "-", color=ORANGE)
ax[1].loglog(cl.f[s], 10**pred_hyb(X[s])[:, 2] * ratio_f[s], "--", color=BLUE); ax[1].set_ylabel("E1 / E2")
for a in ax:
    a.set_xlabel("f (Hz)")
ax[0].legend(); ax[0].set_title(f"test case {case} (not seen in training)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 16.2 Ferroelectric actuator: the whole loop from six numbers
#
# Output of the network: the polarization at 101 points of the **last** cycle of COMSOL's field sweep (the steady
# loop), for the inputs $P_s$, $a$, $\alpha$, $c$, $k$ and $V_{max}$.

# %%
fe_cases = pd.read_csv(fetch("fe_cases.csv"))
fe = np.load(fetch("fe_loops.npz"))
n_last = int(round(1 / (fe["t"][1] - fe["t"][0])))
Pl = fe["P"][:, -n_last - 1::2].astype(float)             # last cycle, 101 points
El = fe["E"][:, -n_last - 1::2].astype(float)
par = ["Ps", "a", "alpha", "c", "k", "Vmax"]
Xf = fe_cases[par].values.astype(float)
Xf_n = np.c_[Xf[:, 0], Xf[:, 1] / 1e6, Xf[:, 2] / 1e6, Xf[:, 3], Xf[:, 4] / 1e6, Xf[:, 5] / 1e3]
cids = fe_cases.cid.values
bench = np.isin(cids, ["F00", "F01", "F02", "F03"])        # the four PZT-5A loops of the library model: test set
rest = np.where(~bench)[0]; rng = np.random.default_rng(2); rng.shuffle(rest)
ite_f = np.r_[np.where(bench)[0], rest[:20]]; iva_f = rest[20:40]; itr_f = rest[40:]
t0 = time.time()
pred_loop, _ = train(Xf_n, Pl, itr_f, iva_f, width=128, depth=3, epochs=4000)
print(f"training: {time.time() - t0:.0f} s on {len(itr_f)} COMSOL runs")
err = np.abs(pred_loop(Xf_n[ite_f]) - Pl[ite_f])
print(f"test loops: median |P error| = {np.median(err):.4f} C/m², max = {err.max():.3f} C/m² "
      f"(saturation ~0.3-0.6 C/m²)")
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
for a, j in zip(ax, ite_f[[0, 3, 5, 9]]):
    a.plot(El[j] / 1e6, Pl[j], "o", color="k", ms=2, label="COMSOL")
    a.plot(El[j] / 1e6, pred_loop(Xf_n[j:j + 1])[0], "-", color=ORANGE, label="DNN")
    a.set_title(f"{cids[j]}: Vmax = {Xf[j, 5]:.0f} V", fontsize=9); a.set_xlabel("E (MV/m)")
ax[0].set_ylabel("P (C/m²)"); ax[0].legend(fontsize=8); plt.tight_layout(); plt.show()
t0 = time.time(); pred_loop(np.repeat(Xf_n[:1], 1000, axis=0)); t_nnf = (time.time() - t0) / 1000
Ept = 1600 * np.sin(2 * np.pi * fe["t"]) / H0
t0 = time.time(); ja_loop(Ept, **PZT5A); t_jaf = time.time() - t0
print(f"one loop: COMSOL {fe_cases.solve_s.mean():.1f} s, Python Jiles–Atherton {t_jaf * 1e3:.0f} ms, DNN {t_nnf * 1e6:.0f} µs")

# %% [markdown]
# ### 16.3 The inverse problem: material parameters from a measured loop
#
# The parameters of PZT-5A in the COMSOL model were found by fitting measured loops (Smith & Ounaies 2000). A
# network can learn the inverse map directly: from the 101 loop values and $V_{max}$ to the five parameters. We
# check its answer by putting the predicted parameters back into the Python Jiles–Atherton model, and compare it
# with a classical least-squares fit that starts from the network's guess.

# %%
Xin = np.c_[Pl, Xf[:, 5] / 1e3]
Yout = Xf_n[:, :5]
pred_inv, _ = train(Xin, Yout, itr_f, iva_f, width=128, depth=3, epochs=4000)
scale = np.array([1, 1e6, 1e6, 1, 1e6])
print(f"{'case':6s}{'':10s}" + "".join(f"{p:>10s}" for p in par[:5]) + f"{'loop rms':>12s}")
for j in ite_f[[0, 3, 6, 9]]:
    p_nn = pred_inv(Xin[j:j + 1])[0] * scale
    Ej = Xf[j, 5] * np.sin(2 * np.pi * fe["t"]) / H0
    loop_nn = ja_loop(Ej, *p_nn)[-n_last - 1::2]

    def resid(q):
        return ja_loop(Ej, *(q * scale), ngrid=401)[-n_last - 1::2] - Pl[j]
    q0 = p_nn / scale
    lo, hi = np.array([0.1, 0.05, 0.1, 0.0, 0.1]), np.array([1.0, 2.0, 8.0, 0.9, 6.0])
    fit = least_squares(resid, np.clip(q0, lo + 1e-3, hi - 1e-3), bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
    rms_nn = np.sqrt(np.mean((loop_nn - Pl[j])**2)); rms_ls = np.sqrt(np.mean(fit.fun**2))
    print(f"{cids[j]:6s}{'true':10s}" + "".join(f"{v:10.3g}" for v in Xf[j, :5]))
    print(f"{'':6s}{'DNN':10s}" + "".join(f"{v:10.3g}" for v in p_nn) + f"{rms_nn:12.4f}")
    print(f"{'':6s}{'DNN + LSQ':10s}" + "".join(f"{v:10.3g}" for v in fit.x * scale) + f"{rms_ls:12.4f}")

# %% [markdown]
# The network gives a good first guess in microseconds; a least-squares fit started from it polishes the loop.
# Note that different parameter sets can produce almost the same loop (e.g. $\alpha$ and $a$ partly compensate
# each other): the loop error is small even where single parameters differ – the inverse problem is not unique,
# and a fitted parameter set is a *description*, not a measurement of the domain physics.
#
# ## 17 Discussion
#
# * **Two solvers, one answer.** For the capacitor our 50-line axisymmetric FEM reproduces the 3D COMSOL model to
#   0.2 % in capacitance and to a few per cent in local fields, twenty times faster; the rotational symmetry
#   makes the third dimension unnecessary. For the ferroelectric the single-point Jiles–Atherton model reproduces
#   COMSOL's loops at the centre of the disc; COMSOL adds the field distribution near the rim of the electrodes.
# * **Formulas and their limits.** The plate formula misses the fringing field (12 % here), the series-layer
#   formula of Maxwell–Wagner is exact in the middle but not near the edge, the void factor $\varepsilon_r$ holds for
#   flat voids only. Field solvers are needed where the geometry matters – exactly where insulation fails.
# * **Surrogates.** A network trained on about 140 COMSOL runs of the two-layer insulation interpolates the spectra
#   within a few per cent (median; outliers of tens of per cent); combined with the physics formula (hybrid) it is
#   ten times more accurate with the same data (0.1–0.2 %), because it only has to learn a small correction – the
#   fringing field. For the ferroelectric, 195 runs suffice to predict whole loops of unseen materials. It is millions of times faster than COMSOL, but it only interpolates: outside the trained
#   ranges of thickness, permittivity and conductivity it fails silently, and it inherits every simplification of
#   the COMSOL model it was trained on.
# * **Loss in practice.** $P = \omega CU^2\tan\delta$: losses that are negligible at 50 Hz (mW) heat a capacitor at
#   100 kHz (tens of W); moisture (Maxwell–Wagner), voids (partial discharges) and the temperature dependence of
#   $\sigma$ (thermal runaway) lead to the topics of the next lecture – breakdown and insulation design.
#
# ## Summary
#
# | Section | What we learned |
# |---|---|
# | 1–2 | $\mathbf D = \varepsilon_0\mathbf E + \mathbf P$; bound charge $\sigma_b = \mathbf P\cdot\hat{\mathbf n}$ weakens the field at constant charge or draws charge at constant voltage: $C = \varepsilon_rC_0$ |
# | 3 | the local field gives Clausius–Mossotti; $N\alpha/3\varepsilon_0 \to 1$ hints at spontaneous polarization |
# | 4 | the fringing field adds 12 % to the plate formula; the field peaks at the electrode edges; own FEM = COMSOL within 0.2 % |
# | 5–6 | electronic and ionic polarization resonate, orientational and interfacial relax; $\tau$ follows Arrhenius |
# | 7 | $\tan\delta = (\sigma + \omega\varepsilon_0\varepsilon'')/\omega\varepsilon_0\varepsilon'$, crossover $f_c = \sigma/2\pi\varepsilon_0\varepsilon_r$, $P = \omega CU^2\tan\delta$ |
# | 8 | Debye relaxation: loss peak at $\omega\tau = 1$, Cole–Cole semicircle, plateau of $\sigma_{ac}$; guard rings for measurement |
# | 9–10 | layers: AC field set by $\varepsilon$, DC field by $\sigma$, Maxwell–Wagner peak; flat voids carry $\varepsilon_r$ times the field |
# | 11–14 | ferroelectrics: Landau overestimates $E_c$ (domain walls!), Jiles–Atherton loops, capacitance falls with DC bias; high-k gates |
# | 15–16 | equivalent circuits are chosen by the frequency dependence; DNN surrogates interpolate COMSOL in microseconds, hybrids learn faster |
#
# ## Sources and further reading
#
# * COMSOL Application Library: *Frequency Domain Modeling of a Capacitor* and *Hysteresis in Ferroelectric
#   Material* (AC/DC Module), COMSOL Multiphysics 6.3 – the reference models.
# * R. C. Smith, Z. Ounaies, *A domain wall model for hysteresis in piezoelectric materials*, J. Intell. Mater.
#   Syst. Struct. 11, 62 (2000) – the PZT-5A parameters.
# * A. K. Jonscher, *Dielectric Relaxation in Solids*, Chelsea Dielectrics Press 1983; F. Kremer, A. Schönhals
#   (eds.), *Broadband Dielectric Spectroscopy*, Springer 2003 – relaxation and measurement.
# * A. von Hippel, *Dielectrics and Waves*, Wiley 1954 – mechanisms and materials.
