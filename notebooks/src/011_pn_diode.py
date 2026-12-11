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
# # Case study 1: the pn diode – from device physics to a neural-network surrogate
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/011_pn_diode.ipynb)
#
# *Teaching materials of the project “AI ve výuce – Elektrotechnologie”, CTU in Prague, FEE.*
# *Version 1 (October 2026). License: text CC BY 4.0, code MIT.*
#
# **What you will do**
#
# 1. Recall the physics of a silicon pn junction and the equations a device simulator solves.
# 2. Explore a dataset of 500 simulated diodes computed with **COMSOL Multiphysics** (provided by the teacher).
# 3. Simulate diodes yourself with the open-source simulator **DEVSIM** and check that it agrees with COMSOL.
# 4. Generate your own dataset of diodes with DEVSIM.
# 5. Use a **deep neural network (DNN)** that predicts the diode current from the design parameters –
#    a *surrogate model* that is thousands of times faster than the simulator. It was trained on the COMSOL
#    data; the trained weights are loaded from GitHub, and you can repeat the training yourself.
# 6. Test the network on your DEVSIM diodes and check whether it learned physically sensible behaviour.
#
# **This version: you draw the plots yourself.** All simulations and the network training run as in
# notebook 01, but the plots are not drawn automatically. Wherever a plot belongs, a text cell
# starting with **▶ Plot it yourself** contains the plotting code: add a new code cell below it,
# copy the code in and run it. (The figures computed in COMSOL are shown as images, as in 01.)
#
# **How to work with this notebook:** run the cells from top to bottom (`Shift+Enter`). The whole
# notebook runs in about 5–8 minutes on the free Colab CPU (most of it is the DEVSIM simulations); no GPU is
# needed.

# %% [markdown]
# ## 1 Physics of the pn junction
#
# We study an abrupt silicon pn junction of length $5\,\mu\mathrm{m}$: a p-type region with acceptor
# concentration $N_A$ next to an n-type region with donor concentration $N_D$, with ohmic metal contacts at
# both ends. A voltage $V$ is applied to the p-side (anode); $V>0$ is forward bias.
#
# ```
#   anode (V) |   p-type, N_A   |   n-type, N_D   | cathode (0 V)
#             0               2.5 µm            5 µm
# ```
#
# ### Drift–diffusion model
# The state of the semiconductor is described by the electrostatic potential $\psi$ and the electron and hole
# concentrations $n$ and $p$. In steady state they satisfy three coupled nonlinear equations:
#
# * **Poisson equation** (charge creates the electric field $\mathbf{E}=-\nabla\psi$):
#   $$\nabla\cdot(\varepsilon\nabla\psi) = -q\,(p - n + N_D - N_A)$$
# * **Continuity equations** (carriers are conserved except for recombination $R$):
#   $$\nabla\cdot\mathbf{J}_n = q\,R, \qquad \nabla\cdot\mathbf{J}_p = -q\,R$$
# * **Drift–diffusion current densities**:
#   $$\mathbf{J}_n = -q\mu_n n\,\nabla\psi + qD_n\nabla n, \qquad \mathbf{J}_p = -q\mu_p p\,\nabla\psi - qD_p\nabla p,
#   \qquad D = \mu\,\frac{k_BT}{q}\ \text{(Einstein relation)}$$
#
#   Both terms are driven by the gradient of a scalar field: the **drift** term by the gradient of the
#   potential $\psi$ (i.e. by the field $\mathbf E = -\nabla\psi$), the **diffusion** term by the gradient of
#   the carrier concentration.
#
# The total current density is $J = J_n + J_p$; in 1D steady state it is the same everywhere in the device.
#
# **Symbols used above**
#
# | symbol | meaning | unit |
# |---|---|---|
# | $\psi$ | electrostatic potential | V |
# | $\mathbf E$ | electric field, $\mathbf E = -\nabla\psi$ | V/cm |
# | $n,\ p$ | electron and hole concentrations | cm⁻³ |
# | $N_A,\ N_D$ | concentrations of ionized acceptors and donors (doping) | cm⁻³ |
# | $q$ | elementary charge, $1.602\times10^{-19}$ C | C |
# | $\varepsilon$ | permittivity of silicon, $\varepsilon = 11.8\,\varepsilon_0$ ($\varepsilon_0$ = vacuum permittivity) | F/cm |
# | $\mathbf J_n,\ \mathbf J_p$ | electron and hole current densities; $J$ = total current density | A/cm² |
# | $R$ | net recombination rate (recombination minus generation per volume and time) | cm⁻³ s⁻¹ |
# | $\mu_n,\ \mu_p$ | electron and hole mobilities | cm²/(V·s) |
# | $D_n,\ D_p$ | electron and hole diffusion coefficients | cm²/s |
# | $k_B$ | Boltzmann constant, $1.381\times10^{-23}$ J/K | J/K |
# | $T$ | temperature of the device | K |
# | $k_BT/q$ | thermal voltage, 25.9 mV at 300 K | V |
#
# ### Material models
# * **Intrinsic carrier density** $n_i$ – the electron (= hole) concentration of undoped silicon; it grows
#   extremely fast with temperature:
#   $$n_i(T) = \sqrt{N_c N_v}\,\exp\!\left(-\frac{E_g}{2k_BT}\right), \qquad N_{c,v}\propto T^{3/2},\quad E_g = 1.12\ \mathrm{eV}$$
#   Here $N_c$ and $N_v$ are the effective densities of states of the conduction and valence band
#   ($2.86\times10^{19}$ and $2.66\times10^{19}\ \mathrm{cm^{-3}}$ at 300 K) and $E_g$ is the band gap of silicon.
#   In equilibrium $np = n_i^2$ (mass-action law).
# * **Shockley–Read–Hall (SRH) recombination** through defects (traps) in the middle of the band gap, with
#   carrier lifetime $\tau$ (the same for electrons and holes):
#   $$R = \frac{np - n_i^2}{\tau\,(n + n_i) + \tau\,(p + n_i)}$$
#   ($R>0$: recombination in forward bias, where $np > n_i^2$; $R<0$: generation in reverse bias, where
#   $np < n_i^2$.)
# * **Mobility** $\mu_{n,p}(N_A+N_D,\,T)$ – decreases with doping (scattering on ionized dopants) and with
#   temperature (scattering on lattice vibrations). We use the same empirical formula as the COMSOL model.
#
# ### What to expect: the ideal diode
# For moderate forward bias the current follows the Shockley equation
# $$J = J_0\left[\exp\!\left(\frac{qV}{n_{\mathrm{id}}k_BT}\right)-1\right],$$
# with the saturation current density $J_0$ and the ideality factor $n_{\mathrm{id}}\approx 1$ when diffusion of minority carriers dominates and
# $n_{\mathrm{id}}\approx 2$ when recombination in the depletion region dominates (low bias, short lifetime).
# For our short diode (regions much shorter than the diffusion length $L = \sqrt{D\tau}$, the mean distance a
# minority carrier diffuses before it recombines) the saturation current density is
# $$J_0 \approx q\,n_i^2\left(\frac{D_n}{W_p N_A} + \frac{D_p}{W_n N_D}\right),$$
# where $W_p$ and $W_n$ are the widths of the neutral p and n regions (here a little less than 2.5 µm each).
# $J_0$ scales with $n_i^2$, i.e. very strongly with temperature. In reverse bias the current saturates at a
# small value given mainly by **generation** in the depletion region (the region around the junction that is
# emptied of mobile carriers), $J_{\mathrm{gen}}\approx q n_i W/(2\tau)$, where $W$ is the width of the depletion
# region; $W$ grows with the reverse voltage and is larger on the less doped side.
# At high forward bias, **high injection** and the **resistance** of the neutral regions bend the curve down.

# %% [markdown]
# ## 2 Numerical methods
#
# A device simulator turns the differential equations into a large system of nonlinear algebraic equations:
#
# 1. **Mesh** – the device is divided into small elements; the mesh is fine (1 nm) near the junction where the
#    concentrations change by many orders of magnitude, and coarser (20 nm) near the contacts.
# 2. **Finite-volume discretization with the Scharfetter–Gummel scheme** – the current between two mesh nodes is
#    computed from an exact solution of the 1D drift–diffusion equation along the edge. This keeps the
#    carrier concentrations positive and the discretization stable, which a naive finite-difference formula
#    would not. Both COMSOL (the “finite volume” study of its model) and DEVSIM use this scheme.
# 3. **Newton's method** solves the nonlinear system: each iteration solves a linear system with the Jacobian
#    matrix, until the update is negligible.
# 4. **Continuation (bias ramping)** – Newton's method needs a good starting guess. We first solve only the
#    Poisson equation in equilibrium, then add the carrier equations, and then increase the applied voltage in
#    small steps, using each solution as the starting point for the next one. If a step fails, it is halved.
#
# ### Surrogate model
# A simulation of one I–V curve takes seconds. A **surrogate model** is a function
# $$\hat J = f_\theta(N_A, N_D, \tau, T, V)$$
# that returns an estimate $\hat J$ of the current density, with parameters $\theta$ (the weights of the network) fitted to simulated examples. Here $f_\theta$ is a small fully connected neural
# network; once trained it evaluates thousands of I–V curves in milliseconds. The price: it is only as good as
# its training data, and only inside the parameter range it has seen.

# %% [markdown]
# ## 3 Setup

# %%
# Install DEVSIM (semiconductor device simulator) and Intel MKL (the linear-algebra library DEVSIM needs).
# %pip install -q devsim mkl

# %%
import os, sys, time, contextlib
# DEVSIM (via Intel MKL) and PyTorch each load an OpenMP runtime; on some systems (e.g. Windows) the
# second copy aborts the program unless this is set. It is harmless for this notebook.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from scipy.stats import qmc

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
rng = np.random.default_rng(1)
torch.manual_seed(1)

# %% [markdown]
# ## 4 The teacher's COMSOL dataset
#
# The dataset contains I–V curves of **500 diodes** simulated with COMSOL Multiphysics 6.3 (Semiconductor
# Module). The design parameters were sampled by *Latin hypercube sampling*, which spreads the samples evenly
# over the parameter space:
#
# | column | meaning | range |
# |---|---|---|
# | `Na_cm3`, `Nd_cm3` | acceptor / donor doping | $10^{15}$–$10^{18}\ \mathrm{cm^{-3}}$ (log scale) |
# | `tau_s` | carrier lifetime | $10^{-8}$–$10^{-5}$ s (log scale) |
# | `T_K` | temperature | 273–373 K |
# | `V_V` | applied voltage | −2 … +0.8 V (23 values) |
# | `J_A_cm2` | current density | A/cm² |

# %%
COMSOL_URL = ("https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/"
              "comsol_datasets/data/pn_diode/pn_diode_iv.csv")
comsol = pd.read_csv(os.environ.get("PPSR_DIODE_CSV", COMSOL_URL))
print(f"{comsol.device_id.nunique()} diodes, {len(comsol)} rows")
comsol.head()

# %%
first = comsol.groupby("device_id").first()  # design parameters, one row per diode


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, axes = plt.subplots(1, 4, figsize=(13, 2.6))
# for ax, col, log in zip(axes, ["Na_cm3", "Nd_cm3", "tau_s", "T_K"], [True, True, True, False]):
#     ax.hist(np.log10(first[col]) if log else first[col], bins=20, color="tab:blue")
#     ax.set_xlabel(f"log10 {col}" if log else col)
# fig.suptitle("Design parameters of the 500 COMSOL diodes")
# fig.tight_layout()
# ```

# %%
def plot_iv(ax, df, label=None, style="o-", **kw):
    """Plots |J| versus V on a log scale; reverse-bias points are drawn with open markers."""
    g = df.sort_values("V_V")
    ax.semilogy(g.V_V, np.abs(g.J_A_cm2), style, label=label, ms=3, **kw)
    ax.set_xlabel("V (V)")
    ax.set_ylabel("|J| (A/cm²)")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax, ax_lin) = plt.subplots(1, 2, figsize=(13, 4))
# for dev in ["d0001", "d0002", "d0003", "d0004", "d0005"]:
#     g = comsol[comsol.device_id == dev].sort_values("V_V")
#     p = g.iloc[0]
#     label = f"Na={p.Na_cm3:.0e}, Nd={p.Nd_cm3:.0e}, τ={p.tau_s:.0e} s, T={p.T_K:.0f} K"
#     plot_iv(ax, g, label)
#     ax_lin.plot(g.V_V, g.J_A_cm2, "o-", ms=3, label=label)
# ax.legend(fontsize=7)
# ax.set_title("COMSOL I–V curves of five diodes (log scale)")
# ax_lin.set(xlabel="V (V)", ylabel="J (A/cm²)", xlim=(-0.5, 0.85), title="The same curves on a linear scale")
# fig.tight_layout()
# ```

# %% [markdown]
# **Observe:** the current changes by more than ten orders of magnitude. In forward bias it first grows
# exponentially (a straight line in the log plot), then bends down at high current. In reverse bias it is tiny
# and almost constant. Diodes with a short lifetime or a high temperature have a much larger reverse current.
#
# The **linear plot** is the one known from circuit theory: practically no current in reverse bias and below a
# “threshold” of a few tenths of a volt, then a steep rise. The threshold is not a material constant – it is
# simply the voltage at which the exponential becomes large on the chosen current scale. The log plot shows
# what the linear plot hides: the reverse current and the exponential law at low forward bias.
#
# **Numerical resolution limit.** At the heavily doped contacts the current is the small difference of very
# large drift and diffusion currents of the majority carriers. In double-precision arithmetic such a difference
# cannot be resolved below roughly $10^{-9}$–$10^{-8}\ \mathrm{A/cm^2}$, so smaller currents in the dataset
# (some reverse-bias and near-zero-bias points) are numerical noise, not physics. We will keep this in mind
# when comparing simulators and when training the network.

# %% [markdown]
# ## 5 Simulating a diode with DEVSIM
#
# [DEVSIM](https://devsim.org) is an open-source device simulator. The function below builds the same diode
# as the COMSOL model: the same geometry, doping, $n_i(T)$, mobility formula, SRH recombination and ideal
# ohmic contacts. Read through it – every step corresponds to Section 2.

# %%
import devsim
from devsim.python_packages.simple_physics import (
    SetSiliconParameters, CreateSiliconPotentialOnly, CreateSiliconPotentialOnlyContact,
    CreateSiliconDriftDiffusion, CreateSiliconDriftDiffusionAtContact, GetContactBiasName)
from devsim.python_packages.model_create import CreateSolution, CreateNodeModel, CreateEdgeModel

Q = 1.602176634e-19      # elementary charge (C)
KB = 1.380649e-23        # Boltzmann constant (J/K)
EPS0 = 8.8541878128e-14  # vacuum permittivity (F/cm); DEVSIM works in cm
LENGTH = 5e-4            # device length 5 µm (in cm), junction in the middle


@contextlib.contextmanager
def quiet():
    """Silences DEVSIM's solver progress. Depending on the environment it is written to Python's
    sys.stdout (Jupyter, Colab) or directly to the process output (plain Python), so both are redirected."""
    sys.stdout.flush()
    saved = os.dup(1)
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        os.dup2(null.fileno(), 1)
        try:
            yield
        finally:
            sys.stdout.flush()
            os.dup2(saved, 1)
            os.close(saved)


def mobility(mu_lattice, a_i, b_i, T):
    """Doping- and temperature-dependent mobility (cm²/Vs) as an expression of Ntot = Na + Nd.
    Lattice scattering mu_l, ionized-impurity scattering mu_i, combined by an empirical formula."""
    mul = f"({mu_lattice}*({T}/300)^(-2.2))"
    mui = f"((({a_i})*({T})^1.5/Ntot)/(log(1+({b_i})*({T})^2/Ntot)-({b_i})*({T})^2/(Ntot+({b_i})*({T})^2)))"
    x = f"(6*{mul}/{mui})^0.5"
    return f"{mul}*(1.025/(1+({x}/1.68)^1.43)-0.025)"


_counter = [0]


def create_diode_device(h_junction=1e-7, h_contact=2e-6):
    """Creates the 1D mesh and the DEVSIM device; returns (device, region, mesh) names.
    The mesh spacing grows from h_junction at the junction to h_contact at the contacts."""
    _counter[0] += 1
    dev, reg, mesh = f"diode{_counter[0]}", "Si", f"mesh{_counter[0]}"
    devsim.create_1d_mesh(mesh=mesh)
    devsim.add_1d_mesh_line(mesh=mesh, pos=0.0, ps=h_contact, tag="anode")
    devsim.add_1d_mesh_line(mesh=mesh, pos=LENGTH / 2, ps=h_junction, tag="junction")
    devsim.add_1d_mesh_line(mesh=mesh, pos=LENGTH, ps=h_contact, tag="cathode")
    devsim.add_1d_contact(mesh=mesh, name="anode", tag="anode", material="metal")
    devsim.add_1d_contact(mesh=mesh, name="cathode", tag="cathode", material="metal")
    devsim.add_1d_region(mesh=mesh, material="Si", region=reg, tag1="anode", tag2="cathode")
    devsim.finalize_mesh(mesh=mesh)
    devsim.create_device(mesh=mesh, device=dev)
    return dev, reg, mesh


def simulate_diode(Na, Nd, tau, T, voltages, h_junction=1e-7, h_contact=2e-6, Eg=1.12, profiles=None):
    """Current density J (A/cm²) of the abrupt Si pn diode at the given anode voltages (V).
    Na, Nd in cm^-3, tau in s, T in K; h_junction, h_contact = mesh spacing (cm);
    Eg = band gap (eV), 1.12 eV for silicon (used in Section 5 to study other band gaps).
    profiles: optional dict; if given, the solution at each voltage is stored in it as
    profiles[V] = {"x": ..., "psi": ..., "n": ..., "p": ...} (x in cm, psi in V, n and p in cm^-3)."""
    with quiet():
        return _simulate_diode(Na, Nd, tau, T, voltages, h_junction, h_contact, Eg, profiles)


def _simulate_diode(Na, Nd, tau, T, voltages, h_junction, h_contact, Eg, profiles=None):
    dev, reg, mesh = create_diode_device(h_junction, h_contact)

    # --- material parameters
    SetSiliconParameters(dev, reg, T)
    ni = np.sqrt(2.86e19 * 2.66e19) * (T / 300) ** 1.5 * np.exp(-Eg * Q / (2 * KB * T))
    for name, value in [("Permittivity", 11.8 * EPS0), ("ElectronCharge", Q), ("n_i", ni),
                        ("n1", ni), ("p1", ni), ("taun", tau), ("taup", tau),
                        ("T", T), ("V_t", KB * T / Q), ("kT", KB * T)]:
        devsim.set_parameter(device=dev, region=reg, name=name, value=value)

    # --- doping and mobility (node values, averaged on the mesh edges)
    CreateNodeModel(dev, reg, "Acceptors", f"{Na}*step({LENGTH / 2}-x)")
    CreateNodeModel(dev, reg, "Donors", f"{Nd}*step(x-{LENGTH / 2})")
    CreateNodeModel(dev, reg, "NetDoping", "Donors-Acceptors")
    CreateNodeModel(dev, reg, "Ntot", "Donors+Acceptors")
    CreateNodeModel(dev, reg, "mu_n_node", mobility(1430, 4.61e17, 1.52e15, T))
    CreateNodeModel(dev, reg, "mu_p_node", mobility(495, 1e17, 6.25e14, T))
    for carrier in ("n", "p"):
        devsim.edge_from_node_model(device=dev, region=reg, node_model=f"mu_{carrier}_node")
        CreateEdgeModel(dev, reg, f"mu_{carrier}_edge", f"0.5*(mu_{carrier}_node@n0+mu_{carrier}_node@n1)")

    def solve():
        devsim.solve(type="dc", absolute_error=1e10, relative_error=1e-10, maximum_iterations=40)

    # --- step 1: equilibrium, Poisson equation only
    CreateSolution(dev, reg, "Potential")
    CreateSiliconPotentialOnly(dev, reg)
    for c in ("anode", "cathode"):
        CreateSiliconPotentialOnlyContact(dev, reg, c)
        devsim.set_parameter(device=dev, name=GetContactBiasName(c), value=0.0)
    devsim.solve(type="dc", absolute_error=1.0, relative_error=1e-12, maximum_iterations=40)

    # --- step 2: full drift-diffusion model, carriers initialised from equilibrium
    CreateSolution(dev, reg, "Electrons")
    CreateSolution(dev, reg, "Holes")
    devsim.set_node_values(device=dev, region=reg, name="Electrons", init_from="IntrinsicElectrons")
    devsim.set_node_values(device=dev, region=reg, name="Holes", init_from="IntrinsicHoles")
    CreateSiliconDriftDiffusion(dev, reg, "mu_n_edge", "mu_p_edge")
    for c in ("anode", "cathode"):
        CreateSiliconDriftDiffusionAtContact(dev, reg, c)
    solve()

    # --- step 3: ramp the bias from 0 V, separately into forward and reverse direction
    J = {}
    for branch in (sorted(v for v in voltages if v >= 0), sorted((v for v in voltages if v < 0), reverse=True)):
        v_now = 0.0
        devsim.set_parameter(device=dev, name=GetContactBiasName("anode"), value=0.0)
        solve()
        for v in branch:
            step = v - v_now
            while abs(v - v_now) > 1e-12:
                v_try = v_now + step if abs(step) < abs(v - v_now) else v
                devsim.set_parameter(device=dev, name=GetContactBiasName("anode"), value=v_try)
                try:
                    solve()
                    v_now = v_try
                except devsim.error:
                    step /= 2  # Newton did not converge: halve the bias step
                    if abs(step) < 1e-4:
                        raise
            J[v] = sum(devsim.get_contact_current(device=dev, contact="anode", equation=eq)
                       for eq in ("ElectronContinuityEquation", "HoleContinuityEquation"))
            if profiles is not None:
                profiles[v] = {name: np.array(devsim.get_node_model_values(device=dev, region=reg, name=model))
                               for name, model in [("x", "x"), ("psi", "Potential"), ("n", "Electrons"),
                                                   ("p", "Holes")]}
    devsim.delete_device(device=dev)
    devsim.delete_mesh(mesh=mesh)
    return np.array([J[v] for v in voltages])


# %% [markdown]
# ### The DEVSIM mesh and the doping profile
# The diode is a 5 µm long silicon bar with an abrupt junction in the middle: acceptors $N_A$ on the left
# (p side, anode), donors $N_D$ on the right (n side, cathode). Near the junction the carrier densities change
# by many orders of magnitude within a few tens of nanometres, so the mesh is fine there (1 nm) and its spacing
# grows towards the contacts (20 nm). Every dot below is one mesh node – one unknown for each of the three
# equations (potential, electrons, holes).

# %%
with quiet():
    _dev, _reg, _mesh = create_diode_device()
    x_nodes = np.array(devsim.get_node_model_values(device=_dev, region=_reg, name="x"))
    devsim.delete_device(device=_dev)
    devsim.delete_mesh(mesh=_mesh)
x_um = x_nodes * 1e4
Na_ex, Nd_ex = 1e17, 1e16
net = np.where(x_nodes < LENGTH / 2, -Na_ex, Nd_ex)

print(f"{len(x_um)} nodes, spacing {np.diff(x_nodes).min() * 1e7:.2f}–{np.diff(x_nodes).max() * 1e7:.1f} nm")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
# ax1.step(x_um, net, where="mid", color="k", lw=1)
# ax1.fill_between(x_um, net, 0, where=net < 0, step="mid", color="tab:blue", alpha=0.3, label="p side: −N_A")
# ax1.fill_between(x_um, net, 0, where=net > 0, step="mid", color="tab:red", alpha=0.3, label="n side: +N_D")
# ax1.plot(x_um, np.zeros_like(x_um), "|", color="0.3", ms=8, label=f"mesh nodes ({len(x_um)})")
# ax1.set(ylabel="N_D − N_A (cm⁻³)", ylim=(-3e17, 3e17),
#         title=f"Net doping of an example diode (N_A = {Na_ex:.0e}, N_D = {Nd_ex:.0e} cm⁻³) and the DEVSIM mesh")
# ax1.set_yscale("symlog", linthresh=1e14)
# ax1.legend(fontsize=8, loc="upper left")
# ax2.semilogy(0.5 * (x_um[1:] + x_um[:-1]), np.diff(x_nodes) * 1e7, "o", ms=2)
# ax2.set(xlabel="x (µm)", ylabel="mesh spacing (nm)", title="Mesh spacing: 1 nm at the junction, 20 nm at the contacts")
# fig.tight_layout()
#
# # inset: zoom into the junction to see the individual nodes
# fig, ax = plt.subplots(figsize=(10, 1.6))
# zoom = np.abs(x_um - LENGTH * 1e4 / 2) < 0.05
# ax.plot(x_um[zoom], np.zeros(zoom.sum()), "|", color="k", ms=12)
# ax.axvline(LENGTH * 1e4 / 2, color="r", lw=1, label="junction")
# ax.set(xlabel="x (µm)", yticks=[], title="Zoom: ±50 nm around the junction")
# ax.legend(fontsize=8)
# fig.tight_layout()
# ```

# %%
# --- helpers used in the rest of the notebook
VOLTAGES = np.sort(comsol.V_V.unique())  # the 23 voltages of the COMSOL dataset
J_MIN = 1e-7  # A/cm²: smaller currents are below the numerical resolution of the simulators


def devsim_like(df_device):
    """Simulates the diode of one COMSOL device with DEVSIM; returns a DataFrame in the same format."""
    p = df_device.iloc[0]
    J = simulate_diode(p.Na_cm3, p.Nd_cm3, p.tau_s, p.T_K, VOLTAGES)
    out = pd.DataFrame({"V_V": VOLTAGES, "J_A_cm2": J})
    for col in ["device_id", "Na_cm3", "Nd_cm3", "tau_s", "T_K"]:
        out[col] = p[col]
    return out


def curve(Na, Nd, tau, T, V):
    """Input table of one diode (or a parameter sweep) for the neural network."""
    return pd.DataFrame({"Na_cm3": Na, "Nd_cm3": Nd, "tau_s": tau, "T_K": T, "V_V": V})


# %% [markdown]
# ### Band diagram and the depletion region
# The COMSOL tutorial model shows the **energy band diagram** of the diode in equilibrium:
#
# ![Equilibrium band diagram of the pn junction computed in COMSOL](https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/notebooks/figures/pn_diode_bands_comsol.png)
#
# *Conduction band edge $E_c$, valence band edge $E_v$ and the quasi-Fermi levels $E_{fn}$, $E_{fp}$ in equilibrium
# (the Fermi level is the zero of energy), computed with the finite-element (FE) and the finite-volume (FV)
# discretization. Figure: plotted in **COMSOL Multiphysics® 6.3**, Semiconductor Module, from the Application
# Library model of the 1D pn junction (COMSOL AB); COMSOL Multiphysics is a registered trademark of COMSOL AB.*
#
# We draw the same diagram from DEVSIM, now also under bias. The energies (in eV) follow from the solution
# $\psi$, $n$, $p$:
# $$E_i = -q\psi,\qquad E_c \approx E_i + \tfrac{1}{2}E_g,\qquad E_v \approx E_i - \tfrac{1}{2}E_g,\qquad
#   E_{fn} = E_i + k_BT\ln\frac{n}{n_i},\qquad E_{fp} = E_i - k_BT\ln\frac{p}{n_i},$$
# where $E_i$ is the intrinsic level (the middle of the gap, up to a correction of ~1 meV) and $E_{fn}$, $E_{fp}$
# are the **quasi-Fermi levels** of electrons and holes. In equilibrium both equal the Fermi level; under a bias
# $V$ they split by $qV$ in the depletion region.
#
# Around the junction the mobile carriers are swept out by the field and only the ionized dopants remain – the
# **depletion region** (space-charge region). In the depletion approximation its width is
# $$W = x_p + x_n = \sqrt{\frac{2\varepsilon\,(V_{bi} - V)}{q}\,\frac{N_A + N_D}{N_A N_D}},\qquad
#   V_{bi} = \frac{k_BT}{q}\ln\frac{N_A N_D}{n_i^2},\qquad x_n = W\frac{N_A}{N_A+N_D},\quad x_p = W\frac{N_D}{N_A+N_D},$$
# where $V_{bi}$ is the **built-in voltage** (the band bending in equilibrium) and $x_p$, $x_n$ are the parts of
# the depletion region on the p and n side. The region extends mostly into the **less doped** side, because the
# charge on both sides must be equal: $qN_Ax_p = qN_Dx_n$. Reverse bias ($V<0$) widens it, forward bias narrows it.
#
# From the simulation we take the edge of the depletion region where the majority-carrier concentration has
# dropped to half of the doping ($p = N_A/2$ on the p side, $n = N_D/2$ on the n side).

# %%
Na_b, Nd_b, tau_b, T_b = 1e17, 1e16, 1e-6, 300.0
Vt_b = KB * T_b / Q
ni_b = np.sqrt(2.86e19 * 2.66e19) * (T_b / 300) ** 1.5 * np.exp(-1.12 / (2 * Vt_b))  # n_i, as in the simulator
V_band = np.round(np.arange(-2.0, 0.401, 0.1), 2)
prof = {}
simulate_diode(Na_b, Nd_b, tau_b, T_b, V_band, profiles=prof)


def depletion_edges(pr):
    """Edges of the depletion region (cm): p = NA/2 on the p side, n = ND/2 on the n side."""
    x = pr["x"]
    left, right = x < LENGTH / 2, x > LENGTH / 2
    x_left = np.interp(Na_b / 2, pr["p"][left][::-1], x[left][::-1])   # p falls towards the junction
    x_right = np.interp(Nd_b / 2, pr["n"][right], x[right])            # n rises away from the junction
    return x_left, x_right


# depletion width: simulation versus depletion approximation
eps_si = 11.8 * EPS0
Vbi = Vt_b * np.log(Na_b * Nd_b / ni_b ** 2)
edges = np.array([depletion_edges(prof[v]) for v in V_band])
x_p_sim, x_n_sim = (LENGTH / 2 - edges[:, 0]) * 1e4, (edges[:, 1] - LENGTH / 2) * 1e4
V_th = np.linspace(-2, 0.45, 200)
W_th = np.sqrt(2 * eps_si * (Vbi - V_th) / Q * (Na_b + Nd_b) / (Na_b * Nd_b)) * 1e4

print(f"V_bi = {Vbi:.3f} V; at V = 0: W = {x_p_sim[V_band == 0][0] + x_n_sim[V_band == 0][0]:.3f} µm (DEVSIM), "
      f"{np.interp(0, V_th, W_th):.3f} µm (depletion approximation)")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
# for ax, v in zip(axes, [-2.0, 0.0, 0.4]):
#     pr = prof[v]
#     xu = (pr["x"] - LENGTH / 2) * 1e4  # µm, junction at 0 as in the COMSOL figure
#     Ei = -pr["psi"]
#     ax.plot(xu, Ei + 0.56, "b-", label="E_c")
#     ax.plot(xu, Ei - 0.56, "r-", label="E_v")
#     ax.plot(xu, Ei + Vt_b * np.log(pr["n"] / ni_b), "c--", label="E_fn")
#     ax.plot(xu, Ei - Vt_b * np.log(pr["p"] / ni_b), "m--", label="E_fp")
#     xl, xr = depletion_edges(pr)
#     ax.axvspan((xl - LENGTH / 2) * 1e4, (xr - LENGTH / 2) * 1e4, color="0.9", label="depletion region")
#     ax.set(xlabel="x (µm)", title=f"V = {v:+.1f} V")
# axes[0].set_ylabel("energy (eV)")
# axes[0].legend(fontsize=8, loc="lower left")
# fig.suptitle(f"DEVSIM band diagram: N_A = {Na_b:.0e} cm⁻³ (p, left), N_D = {Nd_b:.0e} cm⁻³ (n, right)")
# fig.tight_layout()
# ```

# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, ax = plt.subplots(figsize=(7, 4))
# ax.plot(V_th, W_th, "k-", label="W, depletion approximation")
# ax.plot(V_th, W_th * Na_b / (Na_b + Nd_b), "b--", lw=1, label="x_n (n side)")
# ax.plot(V_th, W_th * Nd_b / (Na_b + Nd_b), "r--", lw=1, label="x_p (p side)")
# ax.plot(V_band, x_p_sim + x_n_sim, "ko", label="W, DEVSIM")
# ax.plot(V_band, x_n_sim, "bs", ms=4, label="x_n, DEVSIM")
# ax.plot(V_band, x_p_sim, "r^", ms=4, label="x_p, DEVSIM")
# ax.set(xlabel="V (V)", ylabel="width (µm)", title=f"Depletion region width (V_bi = {Vbi:.2f} V)")
# ax.legend(fontsize=8)
# fig.tight_layout()
# ```

# %% [markdown]
# **Observe:** in equilibrium the Fermi level is flat and the bands bend by $qV_{bi}$; under bias the
# quasi-Fermi levels split by $qV$ and the band bending changes to $q(V_{bi}-V)$. The depletion region lies
# almost entirely on the lightly doped n side and follows $W\propto\sqrt{V_{bi}-V}$ closely. The simulated width
# is about 5 % smaller: the depletion approximation assumes an abrupt edge, while in reality the majority
# carriers spill a few Debye lengths into the depletion region. A more accurate formula replaces $V_{bi}-V$ by
# $V_{bi}-V-2k_BT/q$. Near and above $V_{bi}$ in forward bias the depletion approximation breaks down – the
# region is flooded with injected carriers.
#
# Note the energy scale: the applied voltage moves the Fermi level of the anode contact to $-qV$, so in reverse
# bias the bands of the p side are lifted, in forward bias they are lowered.

# %% [markdown]
# ### Does DEVSIM agree with COMSOL?
# We simulate the first COMSOL diode with exactly the same parameters and voltages.

# %%
g = comsol[comsol.device_id == "d0001"].sort_values("V_V")
t0 = time.time()
d = devsim_like(g)
print(f"DEVSIM simulation of one I–V curve: {time.time() - t0:.1f} s")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
# plot_iv(ax1, g, "COMSOL", "o", color="tab:blue")
# plot_iv(ax1, d, "DEVSIM", "-", color="tab:red")
# ax1.legend()
# ax1.set_title("Diode d0001")
# ax2.plot(g.V_V, d.J_A_cm2.values / g.J_A_cm2.values, "o-")
# ax2.set_xlabel("V (V)")
# ax2.set_ylabel("J_DEVSIM / J_COMSOL")
# ax2.set_title("Ratio of the two simulators")
# fig.tight_layout()
# ```

# %% [markdown]
# Now the same for 10 randomly chosen COMSOL diodes. We look at the ratio $J_\mathrm{DEVSIM}/J_\mathrm{COMSOL}$
# separately in forward bias ($V>0$) and in reverse bias ($V<0$), using only currents above the resolution
# limit, $|J|\ge J_\mathrm{min}=10^{-7}\ \mathrm{A/cm^2}$.

# %%
check_ids = rng.choice(comsol.device_id.unique(), 10, replace=False)
rows = []
for dev in check_ids:
    g = comsol[comsol.device_id == dev].sort_values("V_V")
    J_c, V_c = g.J_A_cm2.values, g.V_V.values
    ratio = devsim_like(g).J_A_cm2.values / J_c
    ok = np.abs(J_c) >= J_MIN
    fwd, rev = ok & (V_c > 0), ok & (V_c < 0)
    rows.append({"device_id": dev,
                 "forward: max |ratio-1|": np.max(np.abs(ratio[fwd] - 1)) if fwd.any() else np.nan,
                 "reverse: max |ratio-1|": np.max(np.abs(ratio[rev] - 1)) if rev.any() else np.nan,
                 "reverse points resolved": f"{rev.sum()}/{(V_c < 0).sum()}"})
pd.DataFrame(rows).round(4)

# %% [markdown]
# Two independent simulators solving the same model agree very well wherever the current is above the
# resolution limit (`NaN` = no reverse-bias point of that diode is above $J_\mathrm{min}$). Reverse currents
# are large enough only for short lifetimes or high temperatures – as the generation current
# $J_{\mathrm{gen}}\approx q n_i W/(2\tau)$ predicts.

# %% [markdown]
# ### Comparison with the Shockley equation: the ideality factor
# Do the simulated curves follow the Shockley equation of Section 1? In forward bias, a few $k_BT/q$ above
# zero, the “−1” can be neglected and
# $$\ln J = \ln J_0 + \frac{q}{n_{\mathrm{id}}k_BT}\,V ,$$
# a straight line in the log plot. A linear fit of $\ln J$ versus $V$ therefore gives the ideality factor
# $n_{\mathrm{id}}$ from the slope and the saturation current density $J_0$ from the intercept. We fit only the
# straight part of the curve: $10^{-6} < J < 10^{-1}\ \mathrm{A/cm^2}$ (above the resolution limit and below the
# high-injection region).
#
# We also compute $J_0$ from the formula of Section 1 (short diode, $W_p = W_n = 2.5\ \mu$m, the diffusion
# coefficients $D = \mu k_BT/q$ of the minority carriers from the same mobility formula as the simulators) and
# draw the **ideal** Shockley curve with $n_{\mathrm{id}} = 1$.

# %%
def mobility_np(mu_lattice, a_i, b_i, T, Ntot):
    """The mobility formula of the simulators (see `mobility` above), evaluated with NumPy."""
    mul = mu_lattice * (T / 300) ** -2.2
    mui = (a_i * T ** 1.5 / Ntot) / (np.log(1 + b_i * T ** 2 / Ntot) - b_i * T ** 2 / (Ntot + b_i * T ** 2))
    x = np.sqrt(6 * mul / mui)
    return mul * (1.025 / (1 + (x / 1.68) ** 1.43) - 0.025)


def n_intrinsic(T, Eg=1.12):
    return np.sqrt(2.86e19 * 2.66e19) * (T / 300) ** 1.5 * np.exp(-Eg * Q / (2 * KB * T))


def J0_shockley(Na, Nd, T, W=LENGTH / 2):
    """Saturation current density (A/cm²) of the short diode, J0 = q ni² (Dn/(Wp NA) + Dp/(Wn ND))."""
    Vt = KB * T / Q
    Dn = mobility_np(1430, 4.61e17, 1.52e15, T, Na) * Vt  # electrons are minority carriers on the p side
    Dp = mobility_np(495, 1e17, 6.25e14, T, Nd) * Vt      # holes are minority carriers on the n side
    return Q * n_intrinsic(T) ** 2 * (Dn / (W * Na) + Dp / (W * Nd))


def fit_shockley(V, J, T, J_lo=1e-6, J_hi=1e-1):
    """Fits ln J = ln J0 + qV/(n_id kB T) to the forward points with J_lo < J < J_hi; returns (n_id, J0)."""
    V, J = np.asarray(V), np.asarray(J)
    m = (V > 0) & (J > J_lo) & (J < J_hi)
    if m.sum() < 3:
        return np.nan, np.nan
    slope, intercept = np.polyfit(V[m], np.log(J[m]), 1)
    return Q / (KB * T * slope), np.exp(intercept)


# two COMSOL diodes near room temperature: the longest and the shortest lifetime
room = first[(first.T_K > 285) & (first.T_K < 315)]
examples = [room.tau_s.idxmax(), room.tau_s.idxmin()]
V_fine = np.linspace(0.02, 0.8, 79)

shockley_examples = []  # results for the two example diodes, plotted below
for dev in examples:
    p = first.loc[dev]
    g = comsol[comsol.device_id == dev].sort_values("V_V")
    g = g[g.V_V > 0]
    n_fit, J0_fit = fit_shockley(g.V_V, g.J_A_cm2, p.T_K)
    J0_th = J0_shockley(p.Na_cm3, p.Nd_cm3, p.T_K)
    J_dev = simulate_diode(p.Na_cm3, p.Nd_cm3, p.tau_s, p.T_K, V_fine)
    shockley_examples.append(dict(dev=dev, p=p, g=g, n_fit=n_fit, J0_fit=J0_fit, J0_th=J0_th, J_dev=J_dev))
    print(f"{dev}: NA = {p.Na_cm3:.1e}, ND = {p.Nd_cm3:.1e} cm⁻³, τ = {p.tau_s:.1e} s, T = {p.T_K:.0f} K → "
          f"n_id = {n_fit:.2f}, J0 fit = {J0_fit:.2e}, J0 formula = {J0_th:.2e} A/cm²")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
# for r, color in zip(shockley_examples, ["tab:blue", "tab:red"]):
#     p, g, n_fit, J0_fit, J0_th, J_dev = r["p"], r["g"], r["n_fit"], r["J0_fit"], r["J0_th"], r["J_dev"]
#     Vt = KB * p.T_K / Q
#     label = f"τ = {p.tau_s:.0e} s"
#     ax1.semilogy(g.V_V, g.J_A_cm2, "o", color=color, ms=5, label=f"COMSOL, {label}")
#     ax1.semilogy(V_fine, J_dev, "-", color=color, lw=1, label=f"DEVSIM, {label}")
#     ax1.semilogy(V_fine, J0_fit * np.exp(V_fine / (n_fit * Vt)), "--", color=color,
#                  label=f"fit: n_id = {n_fit:.2f}, J0 = {J0_fit:.1e} A/cm²")
#     ax1.semilogy(V_fine, J0_th * np.expm1(V_fine / Vt), ":", color="k", lw=1.5,
#                  label=f"ideal Shockley: n_id = 1, J0 = {J0_th:.1e} A/cm²" if r is shockley_examples[0] else None)
#     ax2.plot(V_fine, 1 / (Vt * np.gradient(np.log(J_dev), V_fine)), "-", color=color, label=f"DEVSIM, {label}")
# ax1.axhspan(1e-6, 1e-1, color="0.93", zorder=0, label="fitting window")
# ax1.set(xlabel="V (V)", ylabel="J (A/cm²)", ylim=(1e-12, 1e4), title="Forward bias: simulation and Shockley equation")
# ax1.legend(fontsize=7, loc="upper left")
# ax2.axhline(1, color="k", lw=0.5)
# ax2.axhline(2, color="k", lw=0.5)
# ax2.set(xlabel="V (V)", ylabel="n_id(V) = (q/k_BT) / (d ln J/dV)", ylim=(0.8, 2.5),
#         title="Local ideality factor along the curve")
# ax2.legend(fontsize=8)
# fig.tight_layout()
# ```

# %% [markdown]
# The ideal Shockley curve (black dotted) belongs to the first diode. The local ideality factor on the right is
# the slope of the log plot expressed as $n_{\mathrm{id}}$: it is 1 where the straight line has the ideal slope
# $q/k_BT$ (one decade per ~60 mV at 300 K) and larger where the curve is flatter.
#
# Now we fit all 500 COMSOL diodes.

# %%
fits = []
for dev, g in comsol.groupby("device_id"):
    p = g.iloc[0]
    n_fit, J0_fit = fit_shockley(g.V_V, g.J_A_cm2, p.T_K)
    fits.append({"device_id": dev, "tau_s": p.tau_s, "T_K": p.T_K, "n_id": n_fit, "J0_fit": J0_fit,
                 "J0_formula": J0_shockley(p.Na_cm3, p.Nd_cm3, p.T_K)})
fits = pd.DataFrame(fits)

ideal = fits.n_id < 1.05
print(f"diodes with n_id < 1.05: {ideal.sum()}; for them J0_fit / J0_formula = "
      f"{(fits.J0_fit / fits.J0_formula)[ideal].median():.2f} (median)")


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
# sc = ax1.scatter(fits.tau_s, fits.n_id, c=fits.T_K, s=10, cmap="coolwarm")
# ax1.set(xscale="log", xlabel="τ (s)", ylabel="fitted n_id", title="Ideality factor of the 500 COMSOL diodes")
# fig.colorbar(sc, ax=ax1, label="T (K)")
# sc = ax2.scatter(fits.J0_formula, fits.J0_fit, c=fits.n_id, s=10, cmap="viridis", vmin=1, vmax=1.5)
# lims = [fits[["J0_formula", "J0_fit"]].min().min() / 3, fits[["J0_formula", "J0_fit"]].max().max() * 3]
# ax2.plot(lims, lims, "k--", lw=1, label="fit = formula")
# ax2.set(xscale="log", yscale="log", xlim=lims, ylim=lims, xlabel="J0 from the formula (A/cm²)",
#         ylabel="J0 from the fit (A/cm²)", title="Saturation current density")
# ax2.legend(fontsize=8)
# fig.colorbar(sc, ax=ax2, label="fitted n_id")
# fig.tight_layout()
# ```

# %% [markdown]
# **Observe:**
# * Diodes with a **long lifetime** ($\tau \gtrsim 1\ \mu$s) have $n_{\mathrm{id}} \approx 1$: the current is the
#   diffusion of minority carriers, as the Shockley equation assumes, and the fitted $J_0$ is close to the
#   formula. The remaining difference comes mostly from the neutral regions being shorter than 2.5 µm – part of
#   each side is taken by the depletion region.
# * With a **short lifetime** the slope is smaller: many carriers recombine inside the depletion region before
#   they can diffuse, and this recombination current grows only as $\exp(qV/2k_BT)$. The local ideality factor
#   of the short-lifetime diode approaches 2 at low bias and falls back towards 1 at higher bias, where the
#   diffusion current takes over. A single fit over the whole window averages the two and gives values between
#   1 and ~1.6. The Shockley equation with $n_{\mathrm{id}} = 1$ does not describe these diodes; the fitted $J_0$
#   then has no simple physical meaning and lies far above the formula.
# * At a **higher temperature** $n_{\mathrm{id}}$ is closer to 1 for the same lifetime: the diffusion current grows
#   with $n_i^2$, the recombination current only with $n_i$, so diffusion wins at high $T$.
# * The local ideality factor also rises at high forward bias (high injection and the resistance of the neutral
#   regions) – the reason why the fitting window ends at $10^{-1}\ \mathrm{A/cm^2}$.
#
# **Try it:** change the fitting window `J_lo`, `J_hi` of `fit_shockley` and see how the fitted $n_{\mathrm{id}}$
# depends on it.

# %% [markdown]
# ### The band gap and the threshold voltage
# The whole notebook uses silicon, $E_g = 1.12$ eV. A silicon diode “opens” at about 0.6–0.7 V, a GaAs LED
# ($E_g = 1.42$ eV) at about 1 V, a blue GaN LED or a SiC power diode ($E_g \approx 3.3$ eV) at about 2.5–3 V. Why?
#
# In the Shockley equation the band gap enters only through $J_0\propto n_i^2 = N_cN_v\exp(-E_g/k_BT)$. Write
# $J_0 = q\,N_cN_v\,S\,\exp(-E_g/k_BT)$ with $S = D_n/(W_pN_A) + D_p/(W_nN_D)$ from Section 1, and ask at which
# voltage $V_{\mathrm{on}}$ the current reaches a chosen “on” current density $J_{\mathrm{on}}$ (here 10 A/cm²):
# $$V_{\mathrm{on}} = \frac{k_BT}{q}\ln\frac{J_{\mathrm{on}}}{J_0}
#   = \frac{E_g}{q} - \frac{k_BT}{q}\ln\frac{q\,N_cN_v\,S}{J_{\mathrm{on}}} .$$
# The second term does not depend on $E_g$, so **$V_{\mathrm{on}}$ grows one-to-one with the band gap**: 1 eV more
# gap means 1 V more threshold voltage.
#
# We test this with DEVSIM by changing only $E_g$ in $n_i(T)$ and keeping everything else of silicon
# ($N_c$, $N_v$, mobility, permittivity). This is a *thought experiment* – “silicon with a different band gap” –
# not a model of GaAs or SiC, which also differ in these other properties. Each sweep stops at $E_g - 0.2$ V,
# where the current is already above $10^3\ \mathrm{A/cm^2}$.

# %%
EG_VALUES = [1.12, 1.42, 2.0, 2.5, 3.0]  # eV
J_ON = 10.0  # A/cm², the "on" current that defines the threshold voltage
p_eg = dict(Na=1e16, Nd=1e16, tau=1e-6, T=300.0)
Vt = KB * p_eg["T"] / Q

eg_curves = []  # (V, J) of each band gap, plotted below
V_on_sim, V_on_formula = [], []
for Eg in EG_VALUES:
    V_eg = np.round(np.arange(0.02, Eg - 0.2 + 1e-9, 0.02), 3)
    J_eg = simulate_diode(p_eg["Na"], p_eg["Nd"], p_eg["tau"], p_eg["T"], V_eg, Eg=Eg)
    eg_curves.append((V_eg, J_eg))
    V_on_sim.append(np.interp(np.log(J_ON), np.log(J_eg), V_eg))
    J0 = J0_shockley(p_eg["Na"], p_eg["Nd"], p_eg["T"]) * (n_intrinsic(p_eg["T"], Eg) / n_intrinsic(p_eg["T"])) ** 2
    V_on_formula.append(Vt * np.log(J_ON / J0))
print(pd.DataFrame({"E_g (eV)": EG_VALUES, "V_on DEVSIM (V)": V_on_sim, "V_on formula (V)": V_on_formula,
                    "E_g/q - V_on (V)": np.array(EG_VALUES) - np.array(V_on_sim)}).round(3).to_string(index=False))


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.3))
# colors = plt.cm.viridis(np.linspace(0, 0.9, len(EG_VALUES)))
# for Eg, (V_eg, J_eg), color in zip(EG_VALUES, eg_curves, colors):
#     ax1.plot(V_eg, J_eg, "-", color=color, lw=2, label=f"E_g = {Eg} eV")
# ax1.axhline(J_ON, color="k", ls=":", lw=1, label=f"J_on = {J_ON:g} A/cm²")
# ax1.set(xlabel="V (V)", ylabel="J (A/cm²)", ylim=(-2, 60), title="DEVSIM I–V curves, linear scale")
# ax1.legend(fontsize=8)
# ax2.plot(EG_VALUES, V_on_sim, "o", ms=8, label="DEVSIM")
# ax2.plot(EG_VALUES, V_on_formula, "k--", label="Shockley formula")
# ax2.set(xlabel="E_g (eV)", ylabel="V_on (V)", title=f"Threshold voltage at J = {J_ON:g} A/cm²")
# ax2.legend()
# fig.tight_layout()
# ```

# %% [markdown]
# **Observe:** the curves have the same shape and are only shifted along the voltage axis; $E_g/q - V_{\mathrm{on}}$
# is the same for all band gaps. The “threshold voltage” of a diode is therefore mostly a property of the
# **material** (its band gap), while doping, lifetime and temperature change it only by tens or hundreds of
# millivolts – through the logarithm. This is why the forward voltage of an LED tells you its colour: the photon
# energy $h\nu\approx E_g$ and $V_{\mathrm{on}}\approx E_g/q$ minus a few tenths of a volt.
#
# **Try it:** repeat the experiment at $T = 350$ K, or for a short lifetime $\tau = 10$ ns. Does the shift with
# $E_g$ stay one-to-one?

# %% [markdown]
# ## 6 Your own DEVSIM dataset
#
# We sample `N_DIODES` new diodes by Latin hypercube sampling in the same parameter ranges and simulate them.
# This takes a few minutes (about 2–3 s per diode). In Section 8 these diodes test the network on data from a
# second simulator; the same code would also produce a training dataset if you had no COMSOL.

# %%
N_DIODES = 80
sampler = qmc.LatinHypercube(d=4, seed=7)
u = sampler.random(N_DIODES)
params = pd.DataFrame({
    "Na_cm3": 10 ** (15 + 3 * u[:, 0]),
    "Nd_cm3": 10 ** (15 + 3 * u[:, 1]),
    "tau_s": 10 ** (-8 + 3 * u[:, 2]),
    "T_K": 273.15 + 100 * u[:, 3],
})
params["device_id"] = [f"s{i + 1:04d}" for i in range(N_DIODES)]

t0 = time.time()
curves = []
for i, p in params.iterrows():
    try:
        J = simulate_diode(p.Na_cm3, p.Nd_cm3, p.tau_s, p.T_K, VOLTAGES)
    except Exception as err:  # keep going if a diode does not converge
        print(f"{p.device_id} failed: {err}")
        continue
    curves.append(pd.DataFrame({"device_id": p.device_id, "Na_cm3": p.Na_cm3, "Nd_cm3": p.Nd_cm3,
                                "tau_s": p.tau_s, "T_K": p.T_K, "V_V": VOLTAGES, "J_A_cm2": J}))
    if (i + 1) % 20 == 0:
        print(f"{i + 1}/{N_DIODES} diodes, {time.time() - t0:.0f} s")
devsim_data = pd.concat(curves, ignore_index=True)
devsim_data.to_csv("devsim_diodes.csv", index=False)
print(f"{devsim_data.device_id.nunique()} diodes simulated in {time.time() - t0:.0f} s, saved to devsim_diodes.csv")

# %% [markdown]
# ## 7 Training a neural-network surrogate
#
# ### Inputs and output
# * **Inputs** $x$: $\log_{10}N_A$, $\log_{10}N_D$, $\log_{10}\tau$, $T/300\,\mathrm{K}$, $V$ and $qV/k_BT$.
#   Doping and lifetime span orders of magnitude, so we use their logarithms. The last input carries no new
#   information – it is computed from $V$ and $T$ – but the diode current depends on exactly this combination,
#   $J\propto\exp(qV/n_{\mathrm{id}}k_BT)$. Giving it to the network directly (*physics-informed feature
#   engineering*) makes learning easier. All inputs are standardized to zero mean and unit variance.
# * **Output** $y$: the current density spans >10 orders of magnitude and changes sign. Training directly on
#   $J$ would make the network ignore all small currents. We use the transformation
#   $$y = \operatorname{asinh}\!\left(\frac{J}{J_s}\right),\qquad J_s = 10^{-8}\ \mathrm{A/cm^2}\ \text{(scale current density)},$$
#   which behaves like $\ln(2J/J_s)$ for large positive $J$, like $-\ln(2|J|/J_s)$ for large negative $J$, and is
#   smooth around zero. The scale $J_s$ is chosen near the numerical resolution limit: currents much smaller
#   than $J_s$ are mapped close to $y=0$, so the network does not waste effort on fitting numerical noise.
# * **Error measure**: the relative error of $J$, evaluated only where $|J|\ge J_\mathrm{min}=10^{-7}\ \mathrm{A/cm^2}$.
#
# ### Train / validation / test split
# The split is done **by diode**, not by row: the test diodes are never seen during training, so the test
# error tells how well the network generalizes to *new designs*.
#
# ### Network
# A fully connected network with 4 hidden layers of 128 neurons and the SiLU activation, trained with the Adam
# optimizer on the mean squared error of $y$ (full-batch gradient steps, learning rate decreasing along a
# cosine curve). We keep the weights with the lowest validation error.
#
# Training takes about 4 minutes on a laptop and 10 minutes on the Colab CPU. To save time in class, the notebook
# **loads the trained weights** of exactly this network from GitHub; they were obtained by running
# `train_surrogate` below with the same data split and random seed. Set `TRAIN_MODEL_A = True` in the next
# code cell to repeat the training yourself – the result is the same network.

# %%
J_SCALE = 1e-8  # A/cm², scale of the asinh target transformation


def make_inputs(df):
    V_thermal = KB * df.T_K / Q  # thermal voltage kT/q (V)
    return np.column_stack([np.log10(df.Na_cm3), np.log10(df.Nd_cm3), np.log10(df.tau_s),
                            df.T_K / 300.0, df.V_V, df.V_V / V_thermal]).astype(np.float32)


def to_target(J):
    return np.arcsinh(J / J_SCALE).astype(np.float32)


def from_target(y):
    return np.sinh(y) * J_SCALE


def split_by_device(df, fractions=(0.7, 0.15, 0.15), seed=0):
    ids = np.random.default_rng(seed).permutation(df.device_id.unique())
    n1 = int(fractions[0] * len(ids))
    n2 = n1 + int(fractions[1] * len(ids))
    parts = ids[:n1], ids[n1:n2], ids[n2:]
    return [df[df.device_id.isin(p)].reset_index(drop=True) for p in parts]


class Surrogate(torch.nn.Module):
    def __init__(self, x_train, width=128, depth=4):
        super().__init__()
        self.register_buffer("x_mean", torch.tensor(x_train.mean(0)))
        self.register_buffer("x_std", torch.tensor(x_train.std(0)))
        layers, n_in = [], x_train.shape[1]
        for _ in range(depth):
            layers += [torch.nn.Linear(n_in, width), torch.nn.SiLU()]
            n_in = width
        layers.append(torch.nn.Linear(n_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net((x - self.x_mean) / self.x_std).squeeze(-1)

    def predict_J(self, df):
        with torch.no_grad():
            y = self(torch.tensor(make_inputs(df))).numpy()
        return from_target(y)


def train_surrogate(train_df, val_df, epochs=4000, lr=3e-3, seed=0, verbose=True):
    torch.manual_seed(seed)
    x_tr, y_tr = torch.tensor(make_inputs(train_df)), torch.tensor(to_target(train_df.J_A_cm2.values))
    x_va, y_va = torch.tensor(make_inputs(val_df)), torch.tensor(to_target(val_df.J_A_cm2.values))
    model = Surrogate(x_tr.numpy())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, best, best_state = [], np.inf, None
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(x_tr) - y_tr) ** 2)  # full-batch gradient step
        loss.backward()
        opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            val = torch.mean((model(x_va) - y_va) ** 2).item()
        history.append((loss.item(), val))
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (epoch + 1) % 1000 == 0:
            print(f"epoch {epoch + 1}: train MSE {loss.item():.4f}, validation MSE {val:.4f}")
    model.load_state_dict(best_state)
    if verbose:
        print(f"training time {time.time() - t0:.0f} s, best validation MSE {best:.4f}")
    return model, np.array(history)


def errors(model, df):
    """Relative error of the predicted current for |J| >= J_MIN, separately in forward and reverse bias."""
    ok = np.abs(df.J_A_cm2.values) >= J_MIN
    J_true, J_pred, V = df.J_A_cm2.values[ok], model.predict_J(df[ok]), df.V_V.values[ok]
    rel = np.abs(J_pred / J_true - 1)
    fwd, rev = V > 0, V < 0
    return {"forward: median rel. error": np.median(rel[fwd]),
            "forward: 95th percentile": np.percentile(rel[fwd], 95),
            "reverse: median rel. error": np.median(rel[rev]),
            "reverse: 95th percentile": np.percentile(rel[rev], 95)}


# %% [markdown]
# ### Model A: trained on the COMSOL data

# %%
TRAIN_MODEL_A = False  # True: train the network yourself (about 4 min on a laptop, 10 min in Colab)
MODEL_A_URL = "https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/notebooks/models/pn_diode_model_A.pt"

c_train, c_val, c_test = split_by_device(comsol)
print(f"COMSOL diodes: {c_train.device_id.nunique()} train, {c_val.device_id.nunique()} validation, "
      f"{c_test.device_id.nunique()} test")
if TRAIN_MODEL_A:
    model_A, hist_A = train_surrogate(c_train, c_val)
else:
    import urllib.request
    path = os.environ.get("PPSR_MODEL_A", MODEL_A_URL)
    if path.startswith("http"):
        path, _ = urllib.request.urlretrieve(path, "pn_diode_model_A.pt")
    saved = torch.load(path)  # the weights and the training history
    model_A = Surrogate(make_inputs(c_train))
    model_A.load_state_dict(saved["state_dict"])
    hist_A = saved["history"].numpy()
    print("trained weights loaded from", "GitHub" if path == "pn_diode_model_A.pt" else path)


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, ax = plt.subplots(figsize=(6, 3.5))
# ax.semilogy(hist_A[:, 0], label="training")
# ax.semilogy(hist_A[:, 1], label="validation")
# ax.set_xlabel("epoch")
# ax.set_ylabel("MSE of asinh(J/J_s)")
# ax.legend()
# ax.set_title("Training history, model A")
# ```

# %% [markdown]
# ### How good is model A on the test diodes?

# %%
pd.Series(errors(model_A, c_test)).to_frame("model A on COMSOL test diodes").style.format("{:.2%}")

# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
# J_pred = model_A.predict_J(c_test)
# sc = ax1.scatter(np.abs(c_test.J_A_cm2), np.abs(J_pred), c=c_test.V_V, s=6, cmap="coolwarm")
# lims = [1e-12, 1e4]
# ax1.plot(lims, lims, "k--", lw=1)
# ax1.set(xscale="log", yscale="log", xlim=lims, ylim=lims, xlabel="|J| COMSOL (A/cm²)",
#         ylabel="|J| DNN (A/cm²)", title="Test diodes: prediction vs. simulation")
# fig.colorbar(sc, ax=ax1, label="V (V)")
#
# v_fine = np.linspace(-2, 0.8, 200)
# for dev, color in zip(c_test.device_id.unique()[:3], ["tab:blue", "tab:green", "tab:red"]):
#     g = c_test[c_test.device_id == dev]
#     plot_iv(ax2, g, f"{dev} COMSOL", "o", color=color)
#     fine = pd.DataFrame({c: g.iloc[0][c] for c in ["Na_cm3", "Nd_cm3", "tau_s", "T_K"]}, index=range(len(v_fine)))
#     fine["V_V"] = v_fine
#     ax2.semilogy(v_fine, np.abs(model_A.predict_J(fine)), "-", color=color, label=f"{dev} DNN")
# ax2.legend(fontsize=7)
# ax2.set_title("Three test diodes: simulation points and DNN curves")
# fig.tight_layout()
# ```

# %% [markdown]
# The network also predicts the current **between** the simulated voltages (solid lines) – it has learned a
# smooth function of $V$, not just the 23 training voltages. Near $V=0$ the current crosses zero and is below
# the resolution limit; the relative error there is not meaningful, which is why the error table uses only
# $|J|\ge J_\mathrm{min}$.

# %% [markdown]
# ## 8 COMSOL data versus your DEVSIM data
#
# Model A has never seen a DEVSIM diode, so all your diodes from Section 6 can serve as test diodes. We compare
# its errors on the COMSOL test diodes and on the DEVSIM diodes.

# %%
table = pd.DataFrame({
    "model A → COMSOL test diodes": errors(model_A, c_test),
    "model A → your DEVSIM diodes": errors(model_A, devsim_data),
}).T
table.style.format("{:.2%}")

# %% [markdown]
# **Things to notice:**
# * Both simulators solve the same physical model, so a network trained on one should work on the other.
#   If the error on the DEVSIM diodes is similar to the error on the COMSOL test diodes, the difference between
#   the simulators is smaller than the error of the network itself.

# %% [markdown]
# ## 9 Speed: simulator versus surrogate

# %%
n_curves = 1000
batch = pd.DataFrame({
    "Na_cm3": np.repeat(10 ** rng.uniform(15, 18, n_curves), len(VOLTAGES)),
    "Nd_cm3": np.repeat(10 ** rng.uniform(15, 18, n_curves), len(VOLTAGES)),
    "tau_s": np.repeat(10 ** rng.uniform(-8, -5, n_curves), len(VOLTAGES)),
    "T_K": np.repeat(rng.uniform(273, 373, n_curves), len(VOLTAGES)),
    "V_V": np.tile(VOLTAGES, n_curves)})
t0 = time.time()
model_A.predict_J(batch)
t_dnn = (time.time() - t0) / n_curves
t0 = time.time()
simulate_diode(1e16, 1e16, 1e-6, 300.0, VOLTAGES)
t_sim = time.time() - t0
print(f"DEVSIM: {t_sim * 1e3:.0f} ms per I–V curve, DNN: {t_dnn * 1e6:.1f} µs per I–V curve "
      f"→ about {t_sim / t_dnn:,.0f}× faster")

# %% [markdown]
# ## 10 Did the network learn physics?
#
# A small prediction error does not guarantee physically sensible behaviour. We test two predictions of
# Section 1 on a diode with $N_A=N_D=10^{16}\ \mathrm{cm^{-3}}$ and $\tau=1\ \mu\mathrm{s}$.
#
# **(a) Ideality factor.** From $J\propto\exp(qV/n_{\mathrm{id}}k_BT)$:
# $\;n_{\mathrm{id}}(V) = \dfrac{q}{k_BT}\left(\dfrac{d\ln J}{dV}\right)^{-1}$.
# We expect values between 1 and 2 in moderate forward bias, and a rise at high current.
#
# **(b) Temperature dependence.** At fixed forward voltage the current rises steeply with temperature,
# because $J_0\propto n_i^2\propto T^3\exp(-E_g/k_BT)$.

# %%
V = np.linspace(0.1, 0.8, 71)
T = 300.0
J_dnn = model_A.predict_J(curve(1e16, 1e16, 1e-6, T, V))
J_sim = simulate_diode(1e16, 1e16, 1e-6, T, V)
n_id = lambda J: Q / (KB * T) / np.gradient(np.log(J), V)

temps = np.array([275.0, 300.0, 325.0, 350.0, 370.0])
J_T_sim = np.array([simulate_diode(1e16, 1e16, 1e-6, t, [0.4])[0] for t in temps])
t_fine = np.linspace(273, 373, 50)
J_T_dnn = model_A.predict_J(curve(1e16, 1e16, 1e-6, t_fine, 0.4))


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
# ax1.plot(V, n_id(J_sim), "k-", label="DEVSIM")
# ax1.plot(V, n_id(J_dnn), "r--", label="DNN (model A)")
# ax1.set(xlabel="V (V)", ylabel="ideality factor", ylim=(0.5, 4), title="(a) Ideality factor at 300 K")
# ax1.legend()
# ax2.semilogy(temps, J_T_sim, "ko", label="DEVSIM")
# ax2.semilogy(t_fine, J_T_dnn, "r-", label="DNN (model A)")
# ax2.set(xlabel="T (K)", ylabel="J at V = 0.4 V (A/cm²)", title="(b) Temperature dependence")
# ax2.legend()
# fig.tight_layout()
# ```

# %% [markdown]
# The ideality factor is a *derivative* of the learned function. Derivatives are much more sensitive to small
# errors of the network than the function values themselves – compare the two curves in (a).

# %% [markdown]
# ### Try it: explore the diode with the surrogate
# Because the network answers in microseconds, it can redraw the I–V curve while you move a slider – something
# the simulator could not do. Change the doping $N_A$, $N_D$, the lifetime $\tau$ and the temperature $T$ and
# watch both plots. The grey dashed curve is the reference diode ($N_A=N_D=10^{16}\ \mathrm{cm^{-3}}$,
# $\tau=1\ \mu\mathrm{s}$, 300 K). The button **Check with DEVSIM** simulates the current diode (a few seconds)
# and adds the simulated points, so you can see where the network is right and where it is not.
#
# The sliders cover only the range of the training data: outside it the network would extrapolate.
#
# **Predict first, then check:**
# 1. Which parameter shifts the forward “threshold” voltage in the linear plot the most? In which direction?
# 2. How does the reverse current change when $\tau$ is ten times shorter? And when $T$ rises by 50 K?
# 3. What happens to the current when you raise $N_A$ from $10^{16}$ to $10^{18}\ \mathrm{cm^{-3}}$ while keeping
#    $N_D=10^{16}$? Which side of the junction then controls the current, according to the formula for $J_0$?

# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# The code is longer than the others: it creates the sliders, the button and the function that redraws the two plots. Copy all of it into one code cell.
#
# ```python
# import ipywidgets as widgets
# from IPython.display import display
#
# V_EXPLORE = np.linspace(-2, 0.8, 281)
# REF = dict(Na=1e16, Nd=1e16, tau=1e-6, T=300.0)
# J_REF = model_A.predict_J(curve(REF["Na"], REF["Nd"], REF["tau"], REF["T"], V_EXPLORE))
#
# sl_Na = widgets.FloatLogSlider(value=1e16, base=10, min=15, max=18, step=0.05, description="N_A (cm⁻³)",
#                                readout_format=".1e", continuous_update=False)
# sl_Nd = widgets.FloatLogSlider(value=1e16, base=10, min=15, max=18, step=0.05, description="N_D (cm⁻³)",
#                                readout_format=".1e", continuous_update=False)
# sl_tau = widgets.FloatLogSlider(value=1e-6, base=10, min=-8, max=-5, step=0.05, description="τ (s)",
#                                 readout_format=".1e", continuous_update=False)
# sl_T = widgets.FloatSlider(value=300, min=273, max=373, step=1, description="T (K)", continuous_update=False)
# sl_Vmax = widgets.FloatSlider(value=0.8, min=0.4, max=0.8, step=0.05, description="linear: V max",
#                               continuous_update=False)
# btn_check = widgets.Button(description="Check with DEVSIM", icon="check")
# for w in (sl_Na, sl_Nd, sl_tau, sl_T, sl_Vmax):
#     w.style.description_width = "90px"
#     w.layout.width = "330px"
# explorer_out = widgets.Output()
# devsim_points = {}  # parameters → simulated J at VOLTAGES, filled by the button
#
#
# def draw_explorer(*_):
#     p = (sl_Na.value, sl_Nd.value, sl_tau.value, sl_T.value)
#     J = model_A.predict_J(curve(*p, V_EXPLORE))
#     with explorer_out:
#         explorer_out.clear_output(wait=True)
#         fig, (ax_log, ax_lin) = plt.subplots(1, 2, figsize=(12, 4))
#         ax_log.semilogy(V_EXPLORE, np.abs(J_REF), "--", color="0.6", label="reference diode")
#         ax_log.semilogy(V_EXPLORE, np.abs(J), "r-", lw=2, label="DNN")
#         lin = (V_EXPLORE >= -0.5) & (V_EXPLORE <= sl_Vmax.value + 1e-9)
#         j_top = J[lin].max()
#         ax_lin.plot(V_EXPLORE[lin], J_REF[lin], "--", color="0.6", label="reference diode")
#         ax_lin.plot(V_EXPLORE[lin], J[lin], "r-", lw=2, label="DNN")
#         if p in devsim_points:
#             Js = devsim_points[p]
#             ax_log.semilogy(VOLTAGES, np.abs(Js), "ko", ms=4, label="DEVSIM")
#             sel = (VOLTAGES >= -0.5) & (VOLTAGES <= sl_Vmax.value + 1e-9)
#             ax_lin.plot(VOLTAGES[sel], Js[sel], "ko", ms=4, label="DEVSIM")
#             j_top = max(j_top, Js[sel].max())
#         ax_log.axhspan(1e-14, J_MIN, color="0.9", zorder=0, label="below resolution")
#         ax_log.set(xlabel="V (V)", ylabel="|J| (A/cm²)", ylim=(1e-12, 1e4), title="log scale")
#         ax_lin.axhline(0, color="k", lw=0.5)
#         ax_lin.set(xlabel="V (V)", ylabel="J (A/cm²)", title="linear scale")
#         ax_lin.set_ylim(top=1.1 * max(j_top, 1e-12))
#         for a in (ax_log, ax_lin):
#             a.legend(fontsize=8, loc="upper left")
#         fig.suptitle(f"N_A = {p[0]:.1e} cm⁻³, N_D = {p[1]:.1e} cm⁻³, τ = {p[2]:.1e} s, T = {p[3]:.0f} K",
#                      fontsize=10)
#         fig.tight_layout()
#         plt.show()
#
#
# def check_with_devsim(_):
#     p = (sl_Na.value, sl_Nd.value, sl_tau.value, sl_T.value)
#     btn_check.disabled, btn_check.description = True, "simulating …"
#     try:
#         devsim_points[p] = np.asarray(simulate_diode(*p, VOLTAGES))
#     finally:
#         btn_check.disabled, btn_check.description = False, "Check with DEVSIM"
#     draw_explorer()
#
#
# for w in (sl_Na, sl_Nd, sl_tau, sl_T, sl_Vmax):
#     w.observe(draw_explorer, names="value")
# btn_check.on_click(check_with_devsim)
# display(widgets.VBox([widgets.HBox([widgets.VBox([sl_Na, sl_Nd, sl_tau]), widgets.VBox([sl_T, sl_Vmax, btn_check])]),
#                       explorer_out]))
# draw_explorer()
# ```

# %% [markdown]
# ## 11 Summary and questions
#
# * A device simulator solves the drift–diffusion equations with finite volumes, Newton's method and bias
#   ramping. Two independent simulators (COMSOL and DEVSIM) solving the same model agree closely.
# * A small neural network trained on a few hundred simulated diodes predicts their I–V curves with an error
#   of a few percent and is many orders of magnitude faster than the simulator.
# * The choice of the target transformation (asinh), the split by device and the check of physical behaviour
#   are as important as the network itself.
#
# **Questions**
# 1. Why does the reverse current depend strongly on the lifetime $\tau$, while the forward current at
#    0.6 V depends on it much less? (Hint: Section 1 and the plot in Section 4.)
# 2. Which input parameter range would you extend if you wanted to use the surrogate for power diodes?
#    What would you have to check in the simulator first?
# 3. How much do the errors of model A change when you train it on half of the COMSOL training diodes?
#    (Set `TRAIN_MODEL_A = True` and pass a smaller `c_train` to `train_surrogate`.)
# 4. What happens to the prediction for a temperature outside the training range, e.g. 450 K? Try it with
#    `model_A.predict_J(curve(1e16, 1e16, 1e-6, 450.0, V))` and explain the result.


# %% [markdown]
# ## 12 Tasks
# Work in your own copy of the notebook (*File → Save a copy in Drive*). Write the code with the help of
# **Gemini in Colab** – but check every result against the physics of this notebook: a plausible-looking plot
# is not yet a correct one. Hand in the notebook with your code, plots and short answers.
#
# ### Task 1: characterize one diode
# Diode: $N_A = 2\times10^{17}\ \mathrm{cm^{-3}}$, $N_D = 5\times10^{15}\ \mathrm{cm^{-3}}$, $\tau = 0.3\ \mu$s, $T = 330$ K.
#
# 1. Simulate the I–V curve with DEVSIM from −2 to 0.8 V and plot it on a log and a linear scale.
# 2. Predict the same curve with the surrogate (model A) and plot the ratio $J_\mathrm{DNN}/J_\mathrm{DEVSIM}$.
# 3. Determine:
#    * the current density at 0.6 V;
#    * the threshold voltage $V_\mathrm{on}$ at $J_\mathrm{on} = 10\ \mathrm{A/cm^2}$;
#    * the ideality factor $n_\mathrm{id}$ and $J_0$ from the Shockley fit (Section 5);
#    * the reverse current density at −2 V – is it above the resolution limit $J_\mathrm{min}$?
#    * the built-in voltage $V_{bi}$ and the depletion width at 0 V and at −2 V.
# 4. Which side of the junction determines $J_0$ and which side holds most of the depletion region? Explain
#    with the formulas of Sections 1 and 5.
#
# ### Task 2: the breakdown voltage of a power diode
# **Motivation.** Every rectifier and power diode is rated by the reverse voltage it can block. Above the
# **breakdown voltage** $V_{BR}$ the reverse current rises steeply by **avalanche multiplication**: in the strong
# field of the depletion region electrons and holes gain enough energy between collisions to ionize silicon
# atoms and create new electron–hole pairs, which are accelerated in turn. The designer of a power diode
# chooses the doping and the thickness of the lightly doped (“drift”) region so that $V_{BR}$ is high enough –
# but a lightly doped, thick region also has a high resistance in forward bias. You will compute $V_{BR}$ the
# way device engineers do it, with the **ionization integral**.
#
# **Impact ionization coefficients.** The number of electron–hole pairs created by one electron (hole) per unit
# length of its path depends very strongly on the electric field $E$ (Chynoweth law):
# $$\alpha_n(E) = a_n\exp\!\left(-\frac{b_n}{|E|}\right),\qquad \alpha_p(E) = a_p\exp\!\left(-\frac{b_p}{|E|}\right).$$
# For silicon (van Overstraeten and de Man, valid for $1.75\times10^5 < |E| < 6\times10^5$ V/cm):
#
# | carrier | $a$ (cm⁻¹) | $b$ (V/cm) |
# |---|---|---|
# | electrons, all fields | $7.03\times10^5$ | $1.231\times10^6$ |
# | holes, $\lvert E\rvert < 4\times10^5$ V/cm | $1.582\times10^6$ | $2.036\times10^6$ |
# | holes, $\lvert E\rvert > 4\times10^5$ V/cm | $6.71\times10^5$ | $1.693\times10^6$ |
#
# **Breakdown condition.** Let the depletion region extend from $x = 0$ (p side) to $x = W$ (n side). A carrier
# crossing it creates on average $\int\alpha\,dx$ new pairs; the multiplication diverges – avalanche breakdown –
# when
# $$\int_0^W \alpha_n(x)\,\exp\!\left(-\int_x^W\bigl[\alpha_n(x') - \alpha_p(x')\bigr]\,dx'\right)dx = 1 .$$
# (For equal coefficients $\alpha_n = \alpha_p = \alpha$ this reduces to $\int_0^W\alpha\,dx = 1$: one new pair per
# carrier crossing the region.) The drift–diffusion model of this notebook does **not** contain impact
# ionization, so the simulated current does not show the breakdown. Instead we compute the field $E(x)$ with
# DEVSIM at a given reverse bias and evaluate the integral as a post-processing step; $V_{BR}$ is the reverse
# voltage at which the integral reaches 1.
#
# **Analytic reference.** For a one-sided abrupt p⁺n junction the depletion approximation gives a triangular
# field with the maximum $E_{max} = \sqrt{2qN_D(V_{bi}-V)/\varepsilon}$ at the junction, and an empirical rule
# (Sze) gives
# $$V_{BR} \approx 60\left(\frac{E_g}{1.1\ \mathrm{eV}}\right)^{3/2}\left(\frac{N_D}{10^{16}\ \mathrm{cm^{-3}}}\right)^{-3/4}\ \mathrm{V}.$$
#
# **Multiplication and the reverse current.** Below breakdown the reverse current is multiplied by the factor
# $$M = \frac{1}{1 - I_{ion}},$$
# where $I_{ion}$ is the left-hand side of the breakdown condition (the ionization integral). $M$ grows without
# limit as $I_{ion}\to 1$; multiplying the simulated reverse current by $M$ gives the I–V curve with the
# avalanche breakdown.
#
# **Worked example: one diode.** The code below does the whole analysis for a p⁺n diode with
# $N_A = 10^{18}\ \mathrm{cm^{-3}}$, $N_D = 10^{16}\ \mathrm{cm^{-3}}$ and an n region of width $w_n = 5\ \mu$m:
# 1. it builds a longer device (the junction in the middle, so the total length is $2w_n$) with a mesh that
#    is still fine at the junction, and ramps the reverse bias up to `V_max` in `n_steps` steps, storing the
#    potential $\psi(x)$ at every step;
# 2. computes the field $E = -d\psi/dx$ and the ionization integral at every bias;
# 3. finds $V_{BR}$ by interpolating $\ln I_{ion}$ to zero, i.e. $I_{ion} = 1$.

# %%
# --- impact ionization coefficients of silicon (van Overstraeten and de Man), E in V/cm
def alpha_n(E):
    E = np.maximum(np.abs(E), 1.0)
    return 7.03e5 * np.exp(-1.231e6 / E)


def alpha_p(E):
    E = np.maximum(np.abs(E), 1.0)
    return np.where(E < 4e5, 1.582e6 * np.exp(-2.036e6 / E), 6.71e5 * np.exp(-1.693e6 / E))


def ionization_integral(x, E):
    """Breakdown integral  ∫ αn exp(-∫_x^W (αn - αp) dx') dx  over the whole device (x in cm, E in V/cm).
    Outside the depletion region α ≈ 0, so integrating over the whole device is the same as over 0…W."""
    an, ap = alpha_n(E), alpha_p(E)
    d = an - ap
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(x))])  # ∫_0^x (αn - αp)
    inner = cum[-1] - cum                                                           # ∫_x^W (αn - αp)
    return np.trapezoid(an * np.exp(-inner), x)


def breakdown_analysis(Na, Nd, w_n, V_max, n_steps=40, tau=1e-6, T=300.0):
    """Reverse-bias sweep of a p+n diode with an n region of width w_n (cm) up to V_max (V).
    Returns a dict with the reverse voltages, current densities, ionization integrals, field profiles
    and the breakdown voltage (where the integral reaches 1)."""
    global LENGTH
    length_saved = LENGTH
    LENGTH = 2 * w_n  # create_diode_device puts the junction in the middle
    try:
        V_rev = np.linspace(V_max / n_steps, V_max, n_steps)
        prof_bd = {}
        J = simulate_diode(Na, Nd, tau, T, -V_rev, h_contact=w_n / 200, profiles=prof_bd)
    finally:
        LENGTH = length_saved
    fields, I_ion, J_gen = [], [], []
    ni = n_intrinsic(T)
    for v in -V_rev:
        x, psi, n, p = (prof_bd[v][k] for k in ("x", "psi", "n", "p"))
        E = -np.gradient(psi, x)
        fields.append((x - w_n, E))  # x measured from the junction
        I_ion.append(ionization_integral(x, E))
        # reverse current = generation in the device, q ∫ (-R) dx with the SRH rate of Section 1
        R = (n * p - ni ** 2) / (tau * (n + ni) + tau * (p + ni))
        J_gen.append(-Q * np.trapezoid(R, x))
    I_ion, J_gen = np.array(I_ion), np.array(J_gen)
    if I_ion[-1] < 1:
        raise ValueError(f"no breakdown up to {V_max} V – increase V_max")
    k = np.argmax(I_ion >= 1)
    V_BR = np.interp(0.0, np.log([I_ion[k - 1], I_ion[k]]), [V_rev[k - 1], V_rev[k]])
    return {"Na": Na, "Nd": Nd, "w_n": w_n, "V_rev": V_rev, "J": -J, "J_gen": J_gen, "I_ion": I_ion, "fields": fields,
            "V_BR": V_BR, "k_BR": k}


def summarize(r):
    """Breakdown voltage, maximum field and depletion width at breakdown (interpolated between the bias steps)."""
    E_max = np.array([np.abs(E).max() for _, E in r["fields"]])
    W = np.array([np.ptp(x[np.abs(E) > 0.01 * np.abs(E).max()]) for x, E in r["fields"]])
    return {"V_BR (V)": r["V_BR"], "E_max at V_BR (V/cm)": np.interp(r["V_BR"], r["V_rev"], E_max),
            "W at V_BR (µm)": np.interp(r["V_BR"], r["V_rev"], W) * 1e4}


t0 = time.time()
diode_A = breakdown_analysis(Na=1e18, Nd=1e16, w_n=5e-4, V_max=70.0)
print(f"simulation: {time.time() - t0:.0f} s")
print({k: f"{v:.3g}" for k, v in summarize(diode_A).items()})


# %% [markdown]
# **▶ Plot it yourself.** Add a new code cell below this text cell (move the mouse just below this cell and click **+ Code**, or use *Insert → Code cell*), copy the code below into it and run it with `Shift+Enter`.
#
# ```python
# r = diode_A
# fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.2))
# for i in range(4, len(r["V_rev"]), 5):
#     x, E = r["fields"][i]
#     ax1.plot(x * 1e4, np.abs(E), label=f"{r['V_rev'][i]:.0f} V")
# ax1.set(xlabel="x from the junction (µm)", ylabel="|E| (V/cm)", xlim=(-0.5, 4), title="Field profile at reverse bias")
# ax1.legend(fontsize=7)
# ax2.semilogy(r["V_rev"], r["I_ion"], "o-", ms=3)
# ax2.axhline(1, color="k", lw=0.8)
# ax2.axvline(r["V_BR"], color="r", ls="--", label=f"V_BR = {r['V_BR']:.1f} V")
# ax2.set(xlabel="reverse voltage (V)", ylabel="ionization integral", title="Breakdown condition")
# ax2.legend()
# below = r["I_ion"] < 0.99
# ax3.semilogy(r["V_rev"], r["J_gen"], "k--", label="generation current q∫G dx (no impact ionization)")
# ax3.semilogy(r["V_rev"][below], r["J_gen"][below] / (1 - r["I_ion"][below]), "r-", label="× M = 1/(1 − I_ion)")
# ax3.axvline(r["V_BR"], color="r", ls=":")
# ax3.set(xlabel="reverse voltage (V)", ylabel="|J| (A/cm²)", title="Reverse I–V with avalanche multiplication")
# ax3.legend(fontsize=8)
# fig.suptitle("Diode A: N_A = 1e18 cm⁻³, N_D = 1e16 cm⁻³, w_n = 5 µm")
# fig.tight_layout()
# ```

# %% [markdown]
# **Check:** the result agrees with the rule of thumb above within ~10 %, and the depletion region at breakdown
# is narrower than the n region – no punch-through.
#
# **Why the reverse current is computed from the generation rate.** The reverse current of this diode is
# about $10^{-7}\ \mathrm{A/cm^2}$ – right at the resolution limit of the contact current (Section 4), which
# therefore comes out as a noisy staircase. Because in steady state every generated electron–hole pair leaves
# through the contacts, the same current can be computed accurately as the integral of the generation rate over
# the device,
# $J = q\int(-R)\,dx$; the dictionary entry `J` (the contact current) is kept only for comparison. The
# generation current grows as $\sqrt{V}$, like the depletion width – as $J_{\mathrm{gen}}\approx qn_iW/(2\tau)$ predicts.
#
# **What to do**
# 1. **Diode B:** repeat the analysis for $N_D = 10^{15}\ \mathrm{cm^{-3}}$ and an n region of $w_n = 25\ \mu$m.
#    Before you run it, estimate $V_{BR}$ from the rule of thumb and the depletion width at breakdown, and
#    choose `V_max` so that the sweep goes a little beyond breakdown. (The simulation takes about a minute.)
# 2. Report $V_{BR}$, the maximum field $E_{max}$ and the depletion width $W$ at breakdown for both diodes, and
#    compare $V_{BR}$ with the rule of thumb.
# 3. Make **one figure comparing the two diodes**: (a) the reverse I–V curves including the avalanche
#    multiplication, (b) the field profiles $|E(x)|$ at breakdown, plotted against the position from the junction.
# 4. Diode B breaks down at a **lower** maximum field than diode A. Explain why, using the ionization integral:
#    what does a wider depletion region do to $\int\alpha\,dx$? Why can't a power diode simply be designed for
#    the field of diode A over a long distance?
# 5. *Bonus – punch-through:* shorten the n region of diode B to $w_n = 10\ \mu$m. How do the field profile and
#    $V_{BR}$ change? Why are real high-voltage diodes nevertheless often built this way? (Hint: forward-bias
#    resistance of the n region.)
#
# **Things to watch:** keep the reverse-bias step small enough that $V_{BR}$ does not change when you double
# `n_steps`, and remember that the voltage is applied to the anode – reverse bias is a *negative* anode voltage
# (`breakdown_analysis` takes care of the sign for you).

# %% [markdown]
# ## Useful links and literature
# * P. Hadley: *Physics of Semiconductor Devices* – online lecture notes, TU Graz:
#   <https://lampz.tugraz.at/~hadley/psd/outline/outline.php>
# * C. Honsberg, S. Bowden: *PVEducation* – formation of a pn junction:
#   <https://www.pveducation.org/pvcdrom/pn-junctions/formation-of-a-pn-junction>
