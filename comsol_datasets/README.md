# COMSOL datasets for DNN training

Training data for the teaching project *AI ve výuce – Elektrotechnologie* (CTU FEL).
All data were generated with **COMSOL Multiphysics 6.3** (Semiconductor Module, AC/DC Module) in batch mode,
starting from models of the COMSOL Application Library. The CSV files are meant to be put on
GitHub and loaded directly into Google Colab.

| Case study | Model | Inputs | Output |
|---|---|---|---|
| 1. pn diode (1D) | `pn_junction_1d` | Na, Nd, carrier lifetime, temperature, bias V | current I, current density J |
| 2. Silicon solar cell (1D) | `si_solar_cell_1d` | base/emitter doping, emitter depth, thickness, lifetime, irradiance, temperature, voltage V | current density J (+ Jsc, Voc, FF, η per cell) |
| 3. MOSFET (2D) | `mosfet` | Vg, Vd (tier 1); + NA, tox, Lg, junction depth, temperature (tier 2) | drain current Id |
| 4. Bipolar transistor with self-heating (2D) | `bipolar_transistor_thermal` | ambient temperature, thermal resistance (cooling), base and epi doping; base voltage and collector voltage (Gummel) or base current and collector voltage (output characteristics) | emitter/base/collector currents, V_BE, maximum temperature |
| 5. Permanent-magnet generator (2D) | `generator_2d` (AC/DC Module) | permeability scaling of the iron B(H) curve, iron conductivity, lamination thickness | EMF, losses in stator, rotor, magnets; iron loss split into hysteresis, classical eddy and excess loss |
| 6. E-core transformer (3D, transient) | `ecore_transformer` (AC/DC Module) | source amplitude, frequency, load resistance | secondary voltage, primary current, core loss, load and copper power, flux density; waveforms |

The models are from the COMSOL Application Library (Semiconductor Module, AC/DC Module). The `.mph` files are
licensed under the COMSOL Software License Agreement and are **not** included in this repository;
`scripts/setup_models.sh` copies them from your own COMSOL installation.

## Contents of the current version (v8, COMSOL 6.3, ~55 h on 12 CPU cores + ~5 h on 20 cores for the fine-mesh subset)

| File | Rows | Contents |
|---|---|---|
| `mosfet/mosfet_tier1_grid.csv` | 336 | 21 Vg × 16 Vd |
| `mosfet/mosfet_tier1_idvg.csv` | 51 | Vg = 0…5 V, step 0.1 V |
| `mosfet/mosfet_tier2.csv` | 7 854 | 154 devices × (11 Id–Vg + 40 grid points) |
| `mosfet/mosfet_tier2_devices.csv` | 156 | 154 `ok`, 2 `failed` (see below) |
| `mosfet/mosfet_tier2_idvg_fine.csv` | 4 580 | 154 devices × 25–32 Vg points (dense near the threshold) |
| `pn_diode/pn_diode_iv.csv` | 11 500 | 500 diodes × 23 voltages |
| `solar_cell/solar_cell_jv.csv` | 11 700 | 450 cells × 26 voltages |
| `solar_cell/solar_cell_summary.csv` | 450 | one row per cell |
| `bjt_thermal/bjt_thermal_gummel.csv` | 8 773 | 400 samples × (11 isothermal + 11 self-heating Gummel points), 27 missing |
| `bjt_thermal/bjt_thermal_samples.csv` | 400 | 395 `ok`, 5 `partial` (see below) |
| `bjt_thermal/bjt_thermal_gummel_finemesh.csv` | 1 540 | samples `b0001`–`b0070` of the Gummel data recomputed on a 4× finer mesh (more accurate at high current, see below) |
| `bjt_thermal/bjt_thermal_finemesh_samples.csv` | 70 | 70 `ok` |
| `bjt_thermal/bjt_thermal_devsim.csv` | 450 | 23 samples of the Gummel data recomputed with DEVSIM (V_B ≥ 0.5 V), the reference for the accuracy check |
| `bjt_thermal/bjt_thermal_mesh_study.csv` | 174 | library device on 8 COMSOL meshes + DEVSIM, V_B ≥ 0.5 V |
| `bjt_thermal/bjt_thermal_output.csv` | 22 643 | 397 samples × 3 base currents × 10 collector voltages × 2 (isothermal, self-heating), 1 177 missing |
| `bjt_thermal/bjt_thermal_output_samples.csv` | 400 | 337 `ok`, 60 `partial`, 3 `failed` (see below) |

Known gaps:
* MOSFET devices `m0055` and `m0067` (NA ≈ 2.6e17 cm⁻³ at T ≈ 282–286 K) did not converge at the first
  bias point and have no data, so the corner *high doping + low temperature* is slightly under-sampled.
* Tier 2 consists of the 150-device Latin hypercube (`m0001`–`m0150`) plus the first 6 devices of a
  second hypercube (`m0151`–`m0156`); the second batch was cut by the time budget.
* The solar cells are the first 450 of a 600-cell Latin hypercube (cut by the time budget; because
  the sample order is random, the 450 cells still cover the whole parameter space).
* Bipolar transistor, Gummel plots: all 400 samples were computed. 5 samples are incomplete: `b0013`
  and `b0019` have no self-heating points (the coupled study did not converge), `b0022`, `b0148` and
  `b0308` miss the top 1–2 isothermal points.
* Bipolar transistor, output characteristics: `b0022`, `b0148` and `b0308` failed in the initialization
  (the same samples are incomplete in the Gummel data). The job of `b0312` hit the time limit during
  its last curve (self-heating, 1 mA), 3 points are missing. In 59 other samples one or two curves are missing – almost always the whole curve of one base
  current, 100 µA or 1 mA, isothermal and therefore also self-heating (the self-heating sweep starts
  from the isothermal one). These failures are more frequent at low T0 and high collector voltage of
  the starting point, so **high base current at low ambient temperature is under-sampled**.

### Version history
* **v1:** in the pn diode and solar cell data the `tau_s` column had **no
  effect** – the COMSOL recombination features took the lifetime from the material, so the value set by
  the generator was ignored (diode: τ = 1 µs, solar cell: τ = 10 µs for all devices). In the diode data
  nᵢ was also independent of temperature, so currents *decreased* with T. Found when comparing COMSOL
  with DEVSIM; both datasets were regenerated.
* **v2:** lifetime and nᵢ(T) corrected. But in ~60 % of the diode curves one
  reverse-bias point (and in ~1 % of the solar J–V curves one low-voltage point) was wrong: COMSOL's
  default convergence test checks only the size of the Newton update, and accepted iterations that had
  stalled with a large residual – without any warning. Found by checking the curves for smoothness.
* **v3:** pn diode and solar cell data regenerated with `termonres = on` (the residual must
  be small, too) for all nonlinear solvers. Reverse currents now agree with DEVSIM to ~4 digits above
  ~1e-7 A/cm². All 500 diode I–V curves are monotonic. In 13 solar J–V curves J rises by < 3e-5
  (relative) between neighbouring points on the flat plateau below the maximum power point – solver
  tolerance, not an error. The MOSFET data were checked (all Id(Vd) and Id(Vg) curves monotonic) and
  not regenerated.
* **v4:** added `mosfet_tier2_idvg_fine.csv` (dense Id–Vg sweeps of all tier 2
  devices, agree with the 0.5 V points of `mosfet_tier2.csv` to 2e-5 relative) and a 2D diode with self-heating
  (removed in v7). Existing files unchanged.
* **v5:** added the bipolar transistor with self-heating (`bjt_thermal/`), computed
  with the studies of the Application Library model *bipolar_transistor_thermal*. Existing files unchanged.
* **v6:** bipolar transistor: the remaining 124 Gummel samples (`b0277`–`b0400`), and the
  output characteristics (`bjt_thermal_output.csv`) of the same 400 samples. The Gummel parser now keeps
  only the 11 grid points of V_B (two partial curves had contained points of a failed step-size
  reduction).
* **v7:** removed the diode with self-heating (`thermal_diode/`, lumped thermal model); the bipolar
  transistor is the self-heating case study.
* **v8:** bipolar transistor: mesh study at high current and a fine-mesh subset
  (`bjt_thermal_gummel_finemesh.csv`, the first 70 Gummel samples on a 48 000-element mesh). With the
  fine mesh COMSOL agrees with DEVSIM to a few % up to V_B = 1.1 V. The fine-mesh file is **deliberately
  incomplete** (the full rerun would take ~20 h more): together with `bjt_thermal_devsim.csv` and
  `bjt_thermal_mesh_study.csv` it shows where the main dataset is inaccurate (notebook `03_bjt_thermal`,
  Section 6.4). The DEVSIM model is in `devsim/`. Existing files unchanged.

## Files

```
data/
  mosfet/
    mosfet_tier1_grid.csv       reference device, dense Vg x Vd grid
    mosfet_tier1_idvg.csv       reference device, Id-Vg at Vd = 10 mV (threshold region, fine Vg steps)
    mosfet_tier2.csv            many devices (Latin hypercube), Id-Vg at Vd = 10 mV + Vg x Vd grid
    mosfet_tier2_devices.csv    one row per device: parameters, status, number of points, runtime
    mosfet_tier2_idvg_fine.csv  tier 2 devices, Id-Vg at Vd = 10 mV with non-uniform Vg steps
  pn_diode/
    pn_diode_iv.csv             I-V curves, -2 V ... +0.8 V
  solar_cell/
    solar_cell_jv.csv           J-V curves under illumination, 0 ... 0.77 V
    solar_cell_summary.csv      per cell: Jsc, Voc, Pmax, FF, efficiency (computed from the J-V curve)
  bjt_thermal/
    bjt_thermal_gummel.csv      Gummel plots (V_B sweep at fixed V_C), isothermal and with self-heating
    bjt_thermal_samples.csv     one row per sample: status, number of points, runtime
    bjt_thermal_gummel_finemesh.csv  the first 70 Gummel samples on a finer mesh (same columns)
    bjt_thermal_finemesh_samples.csv one row per fine-mesh sample
    bjt_thermal_devsim.csv      DEVSIM (independent simulator) Gummel data of 23 samples
    bjt_thermal_mesh_study.csv  library device on 8 meshes and DEVSIM
    bjt_thermal_output.csv      output characteristics I_C(V_C) at fixed base current, isothermal and self-heating
    bjt_thermal_output_samples.csv  one row per sample of the output characteristics
  generator_2d/
    generator_losses.csv        losses per (kmu, conductivity, lamination thickness)
    generator_field_cases.csv   one row per permeability scaling kmu: flux density, EMF
    generator_emf.csv           EMF waveforms
  transformer_3d/
    transformer_cases.csv       one row per run (source amplitude, frequency, load): voltages, currents, powers, B
    transformer_waveforms.npz   one period of the primary/secondary voltage and current and of the mean |B| per run
  magnetism/                    reference results of the magnetism notebook (iron ribbon: COMSOL; iron prisms: magnum.np)
    ribbon_wall_width_comsol.*  relaxed domain walls for 3 anisotropies x 3 exchange constants
    ribbon_switching_comsol.*   field held for 20 ns: rotation vs wall propagation
    prism_loop_w<w>nm.csv, prism_snap_w40nm.npz, prism_states.csv, prism_state_*.npz   prisms of growing size
  dielectrics/                  COMSOL datasets of the dielectrics notebook (capacitor and ferroelectric actuator)
    cap_uniform.csv, cap_debye.csv, cap_layers.csv, cap_void.csv   capacitor admittance spectra, losses, fields
    fe_cases.csv, fe_loops.npz  Jiles-Atherton hysteresis loops of a PZT disc
scripts/                        generators, job queue, parser (see "Regenerating the data")
devsim/                         DEVSIM model of the bipolar transistor with self-heating (reference data)
logs/comsol_job_logs.tar.gz     raw COMSOL job logs + Latin hypercube samples of this run (progress, memory, clock-time and machine lines removed; run directory shown as `<RUN>`; `runner.log` times relative to the start)
```

All CSV files have one header row, comma separators and units in the column names.

### MOSFET (2D)
Base model: *DC Characteristics of a MOS Transistor* (Application Library
`Semiconductor_Module/Transistors/mosfet`): n-channel MOSFET, 3 µm × 0.7 µm silicon, p-substrate,
Gaussian n+ source/drain, gate represented by the *Thin Insulator Gate* boundary condition
(εr = 4.5), drift–diffusion with Fermi–Dirac statistics, SRH recombination, Jain–Roulston band gap
narrowing.

* `Id_A_per_um` – drain current in A for **1 µm channel width** (the out-of-plane thickness of the
  2D model).
* Tier 1 device = the Application Library device: NA = 1e17 cm⁻³, tox = 30 nm, Lg = 1.6 µm,
  junction depth 0.25 µm (vertical) / 0.2 µm (lateral), T = 293.15 K.
* Tier 2 parameters (Latin hypercube, random order):

  | Column | Meaning | Range |
  |---|---|---|
  | `NA_cm3` | substrate (channel) acceptor doping | 1e16 – 3e17 cm⁻³ (log) |
  | `tox_nm` | gate oxide thickness | 10 – 40 nm |
  | `Lg_um` | gate length (source/drain implants move with the gate edges) | 0.8 – 2.0 µm |
  | `xj_um` | source/drain junction depth (lateral spread = 0.8 × xj) | 0.15 – 0.35 µm |
  | `T_K` | temperature | 273 – 373 K |

  `sweep` = `idvg` (Vg = 0…5 V in 0.5 V steps at Vd = 10 mV) or `grid` (Vg ∈ {1,2,3,4,5} V ×
  Vd ∈ {0, 0.1, 0.25, 0.5, 1, 2, 3.5, 5} V).
* `mosfet_tier2_idvg_fine.csv`: the same 154 devices at Vd = 10 mV, Vg = 0…5 V in 0.1 V steps within
  ±0.6 V of the analytic long-channel threshold voltage
  V_th = V_FB + 2φ_F + √(2ε_Si·q·N_A·2φ_F)/C_ox, with V_FB = Φ_M − (χ + E_g − kT·ln(N_v/N_A)),
  Φ_M = 4.1 V, χ = 4.05 eV, E_g = 1.12 eV, N_v = 1.04e19·(T/300)^1.5 cm⁻³ (constants of the model),
  and 0.25 V steps elsewhere. This formula agrees with the COMSOL threshold voltage to 41 ± 36 mV.
  The sampling is therefore dense where Id changes fastest (subthreshold → strong inversion).

### pn diode (1D)
Base model: *P–N Junction 1D* (`Semiconductor_Module/Verification_Examples/pn_junction_1d`), finite
volume formulation (Scharfetter–Gummel, the same discretization as DEVSIM). Abrupt silicon junction,
5 µm long, doping-dependent and temperature-dependent mobility, SRH recombination.
Two changes against the Application Library model: the SRH lifetime is set through the model parameter
`taun_param` (the recombination feature takes its lifetime from the material), and the effective
densities of states scale as `Nc, Nv ∝ (T/300 K)^1.5` (the library model keeps nᵢ = 1.25e10 cm⁻³ at every
temperature). A DEVSIM implementation of the same model (notebook `01_pn_diode`) agrees within ~0.1 % in
forward bias.

| Column | Meaning | Range |
|---|---|---|
| `Na_cm3`, `Nd_cm3` | acceptor / donor doping | 1e15 – 1e18 cm⁻³ (log) |
| `tau_s` | electron = hole SRH lifetime | 1e-8 – 1e-5 s (log) |
| `T_K` | temperature | 273 – 373 K |
| `V_V` | applied voltage (positive = forward) | −2 … +0.8 V |
| `I_A` | current for the model's cross-section 4 µm² | |
| `J_A_cm2` | current density = I / 4e-8 cm² | |

### Silicon solar cell (1D)
Base model: *Si Solar Cell 1D* (`Semiconductor_Module/Photonic_Devices_and_Sensors/si_solar_cell_1d`):
n-type base, Gaussian p+ emitter at the illuminated front, generation from the AM1.5 spectrum and the
Si absorption coefficient (250–1300 nm), SRH recombination. Area 1 cm². The SRH lifetime is switched
from the material value (10 µs) to the user-defined value `tau_s`.

| Column | Meaning | Range |
|---|---|---|
| `Nbase_cm3` | n-type base doping | 1e15 – 1e17 cm⁻³ (log) |
| `Nemit_cm3` | p+ emitter peak doping | 1e18 – 1e20 cm⁻³ (log) |
| `xj_um` | emitter junction depth | 0.1 – 1 µm |
| `W_um` | cell thickness | 50 – 300 µm |
| `tau_s` | SRH lifetime | 1e-6 – 1e-3 s (log) |
| `suns` | irradiance relative to AM1.5 (1 sun = 100 mW/cm²) | 0.1 – 1 |
| `T_K` | temperature | 273 – 353 K |
| `V_V` | terminal voltage | 0 … 0.77 V |
| `J_mA_cm2` | current density (positive = generated current) | |

`solar_cell_summary.csv`: `Jsc_mA_cm2` = J(0); `Voc_V` from linear interpolation of the J = 0 crossing;
`Pmax_mW_cm2` = max(V·J) over the sampled voltages (so it slightly underestimates the true maximum);
`FF` = Pmax / (Voc·Jsc); `eta` = Pmax / (100 mW/cm² × suns).

### Bipolar transistor with self-heating (2D)
Base model: *Bipolar Transistor with Self-Heating* (Application Library
`Semiconductor_Module/Transistors/bipolar_transistor_thermal`), **used unchanged** except for the
five sample parameters. npn transistor 2.5 µm wide, out-of-plane length `l_BJT` = 3 µm; emitter
N_E = 2e20, base N_B, n-epi collector N_epi, n+ buried collector N_C = 8e19 cm⁻³; incomplete
ionization; the semiconductor is coupled to *Heat Transfer in Solids* (Joule and recombination heat).
Heat leaves through the emitter, base and collector contacts with the convective condition
q = h0·(T0 − T), where **h0 = 1 / (R · A_contacts)** and A_contacts = (w_cE + w_cB + w_cC) · l_BJT is the
total contact area. `R` (K/W) is therefore the thermal resistance between the device and the ambient:
small R means efficient cooling, large R means poor cooling.

The library model has three chained studies; each sample runs them in the original order:
* Study 5 – incomplete ionization, V_B = 0, V_C ramped to the sample value (initialization, not in the
  data).
* Study 6 → `sweep = isothermal`: Gummel sweep V_B = 0.4, 0.5, 0.6, 0.7, 0.8, 0.85 … 1.1 V at fixed V_C,
  heat transfer off, the device stays at T0.
* Study 7 → `sweep = selfheating`: the same sweep, semiconductor and heat transfer fully coupled.

Batch-mode notes: the Application Library file contains no solutions, and study 1 (the start of the
chain) does not converge from the default initial values in batch mode, although it does in the GUI.
The generator therefore needs the model **saved after computing all studies in the GUI** (see
`setup_models.sh`, `BJT_SOLVED`) and never reruns studies 1–4. Jumping directly from the library
device to other T0 or doping values also diverges, so study 5 is solved as a continuation in one
auxiliary parameter p = 0 … 2 with automatic step control: for p = 0 … 1 T0, N_B and N_epi move from
the library values to the sample values (the doping geometrically); for p = 1 … 2 V_C ramps from 0.5 V
to the sample value. When study 7 does not converge from the V_B = 0 solution (about 1 sample in 6), it
is restarted from the first isothermal point (V_B = 0.4 V), which rescued all but 2 samples. For the
library device the batch run reproduces the stored GUI result (Tmax = 347.51 K at V_B = 1.1 V).

| Column | Meaning | Range |
|---|---|---|
| `T0_K` | ambient temperature (initial and heat sink temperature) | 273 – 343 K |
| `R_K_W` | thermal resistance to the ambient (cooling efficiency, see above; library value 100) | 30 – 300 K/W (log) |
| `VC_V` | collector voltage (emitter grounded; library value 3) | 1 – 5 V |
| `NB_cm3` | base doping (library value 9e17) | 6e17 – 1.4e18 cm⁻³ (log) |
| `Nepi_cm3` | epitaxial collector doping (library value 2e16) | 1e16 – 4e16 cm⁻³ (log) |
| `sweep` | `isothermal` (study 6) or `selfheating` (study 7) | |
| `VB_V` | base voltage | 0.4 … 1.1 V (11 points) |
| `IE_A`, `IB_A`, `IC_A` | terminal currents **into** the contacts (so I_E < 0) for the 3 µm long device | I_C up to 57 mA |
| `Tmax_K` | maximum temperature in the device (= T0 for `isothermal`) | up to 563 K |

Checks done on the data:
* no NaN; Tmax ≥ T0 everywhere;
* at 0.5 V ≤ V_B ≤ 0.8 V the self-heating currents agree with the isothermal ones (median difference
  < 0.5 %);
* at V_B = 1.1 V self-heating raises I_C by 3–56 % (median 14 %) and heats the device by 12–221 K
  (median 58 K); the heating correlates with R · I_C · V_C (r = 0.79);
* all curves are monotonic in V_B from 0.5 V up; I_E + I_B + I_C = 0 to 6e-5 (relative) for
  V_B ≥ 0.6 V and to 5e-3 at V_B = 0.5 V.

**The V_B = 0.4 V points are at the numerical noise floor** (I_C ≈ 1e-11 … 1e-7 A). There
I_E + I_B + I_C deviates from 0 by more than 1 % in 24 % of the isothermal and 51 % of the self-heating
rows, and in 59 self-heating curves I_C(0.4 V) > I_C(0.5 V). Drop V_B = 0.4 V for training (or use it
only with a large current floor).

**Accuracy at high current (cross-check with DEVSIM).** The Gummel data were recomputed with DEVSIM
(2D, same geometry, doping and physics, with self-heating solved by a finite-volume heat equation on
the same mesh – note that the base and buried-collector Gaussian tails of the library model fall to
N_epi, not to the 1e15 cm⁻³ shown in the doping features, because their background doping is taken
from the existing doping). At low current the two agree within 2 % in I_C (V_B ≤ 0.85 V), and the
thermal resistance (Tmax − T0)/P within 4 %. **At high current the library mesh (12 000 elements) is
too coarse**, mainly in the depth direction (the distribution of 100 elements along the vertical edges).
Library device, V_B = 1.1 V, V_C = 3 V:

| Mesh | Elements | I_C isothermal | I_C self-heating | Tmax |
|---|---|---|---|---|
| library | 12 000 | 23.06 mA | 26.09 mA | 347.5 K |
| 200 elements in depth | 24 000 | 20.91 mA | 23.56 mA | 341.9 K |
| 400 elements in depth (`finemesh`) | 48 000 | 19.78 mA | 22.29 mA | 339.0 K |
| extrapolated (Richardson) | ∞ | ≈ 18.5 mA | ≈ 21.0 mA | ≈ 336 K |
| DEVSIM (mesh-converged) | – | 18.84 mA | 20.47 mA | 335.0 K |

Refining in the lateral direction barely changes the result; a less graded or uniform depth mesh is
worse. The first 70 samples were therefore recomputed with 400 elements in depth
(`bjt_thermal_gummel_finemesh.csv`). Over these 70 samples the library mesh gives, relative to the fine
mesh, +12 % I_C at V_B = 1.1 V (median; up to +33 %, most at low T0), +8 % at 1.0 V, < 1 % at
V_B ≤ 0.85 V, and 5–8 % *less* I_B at V_B = 0.8–0.95 V; Tmax − T0 changes like I_C. Against DEVSIM
(16 samples), the library mesh is off by +16 % in I_C at 1.1 V (median, up to +49 %) and by −11 % in
I_B at 0.9 V (up to −25 %); the fine mesh by +3 % (up to +12 %) and −3 % (up to −8 %). With self-heating
the fine mesh is +6 % (up to +13 %) in I_C and +5 % in Tmax − T0 at 1.1 V: the self-heating gain
I_C(self-heating)/I_C(isothermal) is the same on both COMSOL meshes (1.14 at 1.1 V, median) but
smaller in DEVSIM (≈ 1.09) – a remaining model difference that was not resolved. Sample `b0013`, which
has no self-heating points in the main data, converged on the fine mesh.

`bjt_thermal_devsim.csv` holds the DEVSIM results (columns as the Gummel file without `IE_A`;
samples `b0001`, `b0002`, `b0006`, `b0008`, … – 16 of them also in the fine-mesh file, 7 chosen at the
extremes of the parameter space). `bjt_thermal_mesh_study.csv` holds the library device on the meshes
`library` (12k elements), `library_ratio10` (weaker depth grading, 12k), `lateral80` (2× lateral, 24k),
`depth200` (24k), `depth200_ratio20` (24k, weaker grading), `depth400` (= the fine mesh, 48k),
`uniform_x2` (48k), `uniform_x4` (192k), and `devsim`; columns `mesh, elements, sweep, VB_V, IE_A, IB_A,
IC_A, Tmax_K`. DEVSIM code: `devsim/devsim_bjt.py` (isothermal), `devsim/devsim_bjt_thermal.py`
(self-heating: own finite-volume heat solver, fixed-point coupling), `devsim/devsim_gummel.py` (driver,
~40 min per sample on one core).

For training a surrogate this hardly matters (the main data are smooth and consistent); for device
physics, or to see how the discretization affects a model, compare the files. The comparison is a
teaching example of training data that look perfect but are systematically wrong at high current. In the output
characteristics (library mesh only) DEVSIM gives 7–15 % less I_C at the same base current (checked for
`b0001`).

Ideas for students: learn I_C(V_B, V_C, T0, R, doping) and compare the isothermal and self-heating
predictions; predict Tmax; find the cooling (R) needed to keep Tmax below a limit; look at the current
gain β = I_C / I_B vs. base doping and temperature. Notebook `03_bjt_thermal` does this.

The self-heating is much larger than R · P: a straight-line fit gives (Tmax − T0)/P ≈ 620 K/W + 0.94 · R
at V_B = 1.0 V (r = 0.94). The intercept is the thermal resistance of the silicon itself.

**Output characteristics** (`bjt_thermal_output.csv`): the same 400 samples, common emitter, the base
contact driven by a current. The base contact feature *Base Current* of the library model (used by its
studies 3 and 4, inactive in studies 5–7) is switched on, and V_C is swept from the sample's own V_C
(`VC0_V`; the starting solution is the point of the isothermal Gummel sweep with the closest base
current) down to 0 V and up to 5 V, first with heat transfer off (study `sto1`, `isothermal`) and then
fully coupled, starting from the first isothermal point (study `sto2`, `selfheating`). The studies are
new, with default solvers: the stored solver sequences of studies 3 and 4 belong to the isothermal
library model and do not converge here. The library studies 1–4 themselves cannot be used in batch mode
(they start from T = 0 K, see above).

| Column | Meaning | Range |
|---|---|---|
| `T0_K`, `R_K_W`, `NB_cm3`, `Nepi_cm3` | as in the Gummel data | |
| `VC0_V` | the sample's collector voltage = starting point of the two V_C sweeps (it should not influence the result) | 1 – 5 V |
| `sweep` | `isothermal` or `selfheating` | |
| `IB_A` | applied base current | 10 µA, 100 µA, 1 mA |
| `VC_V` | collector voltage | 0, 0.1, 0.2, 0.5, 1, 2, 3, 4, 5 V and `VC0_V` |
| `IE_A`, `IC_A` | emitter and collector currents into the contacts | I_C up to 34 mA |
| `VBE_V` | base voltage needed for `IB_A` | |
| `Tmax_K` | maximum temperature in the device | up to 482 K (heating up to 145 K) |

Checks done on the data:
* no NaN; I_E + I_B + I_C = 0 to 1e-2 (relative) everywhere and to 1e-3 except for 46 self-heating
  points; isothermal Tmax = T0 exactly;
* at V_C = 0 the transistor is in saturation and I_C < 0 in all curves;
* self-heating raises I_C at V_C ≥ 0.5 V by a median of 0.3 % at 10 µA, 1.5 % at 100 µA and 4 % at
  1 mA (up to 22 %); the temperature rise reaches 7 K, 40 K and 145 K;
* I_C is monotonic in V_C from 0.5 V up (one step of 1e-3 relative at 4.99 → 5 V excepted);
* at V_C = 0 the self-heating Tmax can be up to 5 mK *below* T0 (net cooling by recombination and the
  thermoelectric terms), not an error.

A sweep that fails at its first step leaves a single meaningless point in the log (I_E = I_C = 0 or
NaN); the parser drops these.

### Permanent-magnet generator (2D, AC/DC Module)
Base model: *Generator in 2D* (Application Library `ACDC_Module/Devices,_Motors_and_Generators/generator_2d`):
8-pole rotor with surface-mounted N50 Nd-Fe-B magnets, slotted stator with 100-turn coils, length 0.4 m,
60 rpm (4 Hz electrical), one electrical period (0–0.25 s, 51 time steps), nonlinear B(H) curve of the
iron, conducting magnets (eddy currents in the magnets are part of the field solution). The iron losses
are computed after the field solution with the Bertotti model of the library model (hysteresis
k_h = 1000, β = 1.5; classical eddy loss from conductivity σ and lamination thickness d; excess loss
V0 = 0.5, S = 1e-3 m²) and averaged over the period (study *Time to Frequency Losses*, 6 harmonics).

Two properties of the iron (stator, rotor yoke and shaft together) are varied:
* **Permeability:** the B(H) curve is scaled along the H axis, B_new(H) = B(kmu·H), so that the initial
  permeability changes by the factor `kmu` while the saturation (≈ 2 T) stays. 21 values, kmu = 1 and
  0.01–3 log spaced. `mur_stator_mean` is the resulting relative permeability B/(µ0H) of the stator iron,
  averaged over the area and the period (≈ 1160 for the original curve).
* **Conductivity and lamination:** σ = 0, 1, 2, 3, 5, 7.5, 10, 12.5 MS/m and d = 0.1, 0.2, 0.35, 0.5, 1 mm
  (σ = 0 only with d = 0.35 mm, where d has no effect). As in the library model, the laminated iron has
  zero conductivity in the field solution, so σ and d change only the losses, not the field or the EMF.

| File | Rows | Contents |
|---|---|---|
| `generator_2d/generator_losses.csv` | 756 | 21 kmu × 36 (σ, d): EMF peak; losses in stator, rotor yoke, shaft, magnets; iron loss split into hysteresis, classical eddy and excess loss |
| `generator_2d/generator_field_cases.csv` | 21 | one row per kmu: mean µr, peak and mean B in the stator, peak B in the rotor yoke, EMF peak and RMS, solve time |
| `generator_2d/generator_emf.csv` | 1 071 | 21 kmu × 51 time steps: induced coil voltage |
| `generator_2d/generator_yoke_losses.png` | – | overview figure |

The loss split is exact: a run with σ = 0 gives the hysteresis loss, a run with d = 1e-6 mm adds the
excess loss (which does not depend on d), the rest is the classical eddy loss.

What the data show:
* reference (kmu = 1, σ = 10 MS/m, d = 0.35 mm): EMF peak 767 V, iron loss 443 W (hysteresis 309 W,
  excess 133 W, classical 2.5 W), magnets 54 W;
* at 4 Hz the conductivity acts almost only through the **excess loss** (∝ √σ): the iron loss grows from
  309 W (σ = 0) to 459 W (σ = 12.5 MS/m). The classical eddy loss (∝ σ d² f²) stays below 7 W for
  d ≤ 0.5 mm and reaches 25 W at d = 1 mm;
* a lower permeability lowers the flux: EMF peak 406 V and iron loss 182 W at µr ≈ 12. Above µr ≈ 500 the
  air gap and the magnets dominate the magnetic circuit and EMF and losses change by less than 4 %.
  Lower losses at low µr therefore come with a weaker machine; compare e.g. loss per EMF².

Limits: one speed (the classical eddy loss would grow with f², i.e. by ~2500× at 3000 rpm), all iron
parts change together, no hysteresis in the field solution (losses are post-processed), 2D without end
effects.

### E-core transformer (3D, transient, AC/DC Module)
Base model: *E-Core Transformer* (Application Library `ACDC_Module/Devices,_Motors_and_Generators/ecore_transformer`),
case 1 of the model: two E-cores of soft iron (nonlinear B(H) curve, laminated, no eddy currents in the field
solution), primary and secondary coil with 300 turns each on the centre leg, sinusoidal source
v = Vac·sin(2πft) with R_p = 100 Ω in series on the primary side, load resistance R_s on the secondary side.
The time-dependent study runs 2.5 periods from rest (time step T/40); the core loss is the Steinmetz loss of the
library model (k_h = 1000, α = 1, β = 1.5), averaged over one period by the study *Time to Frequency Losses*.

Three inputs are varied over 48 quasi-random (Sobol, seed 7) points, log-uniform: Vac = 5–100 V, f = 25–200 Hz,
R_s = 13 Ω – 93 kΩ (`scripts/transformer/transformer_cases.json`).

| File | Rows | Contents |
|---|---|---|
| `transformer_3d/transformer_cases.csv` | 48 | inputs; rms of the primary/secondary coil voltage and current over the last period (1.5–2.5 T); powers: load, core (cycle average), copper (coil resistances 0.557 / 0.684 Ω), source resistance; efficiency P_load/(P_load + P_core + P_copper); peak of the maximum and of the volume average of \|B\| in the core; peak of the average \|H\|; solve time |
| `transformer_3d/transformer_waveforms.npz` | – | per run `<id>_t` (t/T, 40 points of the last period), `<id>_V1`, `_I1`, `_V2`, `_I2` (coil voltages and currents, COMSOL sign convention), `_B` (volume average of \|B\| in the core) |

What the data show: the ratio V2_rms/(Vac/√2) ranges from 0.12 to 0.97 (median 0.61) – the drop across R_p
dominates at heavy load (R_s ≈ 13–20 Ω gives V2 ≈ 0.12–0.17·Vac/√2) and grows with the magnetizing current
(low frequency, saturation); the core loss ranges from
0.01 to 7.5 W and the peak flux density from 0.04 to 2 T (ten runs above 1.2 T, where the core starts to
saturate and the primary current becomes peaked). The efficiency is low (median 15 %) because R_p = 100 Ω is part
of the library model. Each run takes 2–6 min (3.7 h in total, two batch processes with 4 cores each).
Cross-check (notebook `04_magnetism`, step 9): a nonlinear magnetic-circuit model coupled to the two circuits
reproduces V2, I1, P_core and P_load with median errors of 2–7 %; it overestimates the core loss of the weakly
magnetized runs by up to ~40 % (no leakage flux, uniform B).

Limits: one geometry and one material, no eddy currents in the core (laminated), losses post-processed (no
hysteresis in the field solution), start from rest (the evaluated period 1.5–2.5 T is close to periodic: the
mean of the secondary voltage is below 3 % of its peak in the most saturated runs).

Regenerating: the library file contains no solution, and the batch class starts from the stored solutions. Open
`ecore_transformer.mph` in the COMSOL GUI, compute all studies and save it (~250 MB); then
`TR_MPH=<that file> python scripts/transformer/gen_transformer.py TrS scripts/transformer/transformer_cases.json`
writes and compiles the batch class, `comsolbatch -inputfile TrS.class -np 4 -nosave > trs.out` runs it, and
`python scripts/transformer/convert_transformer.py data/transformer_3d trs.out [more logs]` builds the files (the
logs of several batch processes over parts of the case list can be merged).

### Magnetism notebook: iron ribbon (COMSOL) and iron prisms (magnum.np)
Reference results for `notebooks/04_magnetism.ipynb`, folder `data/magnetism/`.

**Iron ribbon (COMSOL Multiphysics 6.3 with the *Micromagnetics Module* plugin of Fudan University, V2.13).**
A ribbon of 300 × 5 × 1 nm, easy axis along the length x, no stray field (the plugin solves the LLG equation with
exchange, uniaxial anisotropy and the applied field only), Ms = 1.71 MA/m, A = 1.96e-11 A·m and H_K = 43.7 kA/m in
the field units of the plugin (A = 2.1e-11 J/m and K = 4.7e4 J/m³), γ = 2.21e5 m/(A·s). The ends of the ribbon are
free surfaces (natural boundary condition ∂m/∂n = 0). The plugin itself is not part of COMSOL and not of this
repository.

| File | Contents |
|---|---|
| `ribbon_wall_width_comsol.csv` | 9 relaxed walls: H_K = 21.85 / 43.7 / 87.4 kA/m × A = 0.5 / 1 / 2 × 1.96e-11 A·m; theoretical and fitted wall parameter Δ (tanh fit of m_x), error of \|m\| |
| `ribbon_wall_width_comsol.npz` | the same: `x_nm` and, per case `w<iK><iA>`, m(t, x, 3) during the relaxation (3 ns, α = 1, start with a 30 nm wide tanh wall) and `<case>_t_ns` |
| `ribbon_switching_comsol.csv` | 75 runs with a field held constant for 20 ns (α = 1): **rotation** (uniform ribbon, m along −x tilted by 1°, H = 0.9–1.1 H_K for H_K = 30 / 43.7 / 60 kA/m), **nucleation** (the same with pinning ε = 0.4, H = 0.5–1.0 H_K) and **wall** (pinning K(x) = K0[1 − ε cos(2π(x − 150 nm)/64 nm)], 30 nm long ends with 20 K0 ("harder iron"); the wall is nucleated at the left end – left end along +x, seed along +y on 30–40 nm, iron along −x – and relaxes for 5 ns at H = 0, then the field is held for 20 ns; H = 1–17 kA/m for (H_K, ε) = (43.7, 0.4), (43.7, 0.2), (30, 0.4), (60, 0.4)). Columns: time when the field is switched on, <m_x> in the iron (30–270 nm) at that time and at the end, `switched`, switching time (from switching on the field), error of \|m\| after the first 0.5 ns |
| `ribbon_switching_comsol.npz` | <m_x>(t) of the iron for every run (`<case>_t_ns`, `<case>_mx_iron`; the wall runs include the relaxation), and m(t, x, 3) for the reference iron (`<case>_m`, cases `e0..`, `h1.`, `n.`), `x_nm` |

Results: the fitted wall parameter equals √(A/K) to 0.1 % (1 % for the widest wall, which feels the ends). The
rotation switches between 1.02 and 1.05 H_K within 20 ns (Stoner–Wohlfarth: H_K). During the relaxation at H = 0 the
nucleated wall settles in the first pinning site (86 nm); a field above the depinning field drives it through the
iron until the right harder-iron end stops it. The wall depins at 2–3 kA/m for (H_K, ε) = (43.7, 0.2) and (30, 0.4),
4–5 kA/m for (43.7, 0.4) and 7–8 kA/m for (60, 0.4), roughly ∝ ε·H_K. The nucleation runs (pinning, no wall) do not
switch up to H_K. All 75 runs converged; after the first 0.5 ns the error of |m| is below 2e-2.

**Iron prisms (magnum.np 2.2, computed on a CPU).** 1 : 1 : 4 prisms (w × w × 4w, long axis z), Ms = 1.71 MA/m,
A = 2.1e-11 J/m, no crystal anisotropy, stray field and exchange; energy minimization (`MinimizerBB`).

| File | Contents |
|---|---|
| `prism_loop_w<w>nm.csv` | descending branch of the loop, field 0.5° from z in steps of 10 kA/m, w = 5, 10, 20, 40, 80 nm (cells 1, 1.25, 2, 2.5, 3.3 nm); columns H, <m>, stray-field and exchange energy (J) |
| `prism_snap_w40nm.npz` | m (nx, ny, nz, 3) of the 40 nm prism in the last field step before the switch |
| `prism_states.csv` | energy density (J/m³) of the stray field, exchange and total after relaxing from a uniform, a two-domain and a vortex state at zero field, w = 10–100 nm (cells ≤ 2.5 nm up to 40 nm, 4 nm above), and <m> after the relaxation |
| `prism_state_<kind>_w<w>nm.npz` | the relaxed magnetization of these states for w = 40 and 100 nm |

Regenerating: COMSOL batch classes are generated by `scripts/magnetism/gen_ribbon.py` from the JSON case lists
(`ribbon_cases_*.json`); `convert_ribbon_*.py` builds the files from the batch logs; `prism_magnumnp.py` computes
the prism data.

**STT-MRAM free layer (magnum.np 2.2, computed on a CPU).** Disc of 40 nm diameter and 1.3 nm thickness
(CoFeB-like: Ms = 1 MA/m, A = 15 pJ/m, α = 0.01, bulk Ku = K_eff + µ0Ms²/2 with K_eff = 0.2 MJ/m³), cells of
2.5 × 2.5 × 1.3 nm, exchange, uniaxial anisotropy, full stray field and the Slonczewski spin-transfer torque
(P = 0.6, Λ = 1, no field-like term, reference layer p = +z). The free layer starts antiparallel (m along −z,
tilted by 0.05 rad) and the current density J = f · J_c0 is held for 15 ns, with the macrospin critical current
J_c0 = 2.63 MA/cm².

| File | Contents |
|---|---|
| `stt_disc_J<f>.npz`, f = 1.5, 2.0, 3.0, 4.0 | `t` (s, every 10 ps), `m` (average magnetization of the disc, 3 components), `mz_snap` (m_z of every cell every 50 ps), `mask` (cells of the disc), `J`, `Jc0`, `dx`, `dt_snap` |

Results: the disc switches (first <m_z> > 0) after 1.9 / 2.9 / 7.0 ns at f = 4 / 3 / 2 and not within 15 ns at f = 1.5
(macrospin: 1.7 / 2.4 / 4.6 / 8.4 ns); the end of the reversal proceeds by a domain nucleated at the edge. Computed by
`scripts/magnetism/stt_disc_magnumnp.py` (5–25 min per run).

### Dielectrics notebook: disc capacitor and ferroelectric actuator (AC/DC Module)
Reference data for `notebooks/05_dielectrics.ipynb`, folder `data/dielectrics/`, computed with two models of the COMSOL
Application Library (COMSOL Multiphysics 6.3, AC/DC Module), modified in batch by `scripts/dielectrics/gen_capacitor.py`
and `gen_ferro.py`; `convert_dielectrics.py` builds the files from the batch logs. The models themselves are not part
of this repository.

**Capacitor** (*Frequency Domain Modeling of a Capacitor*, `capacitor_ac.mph`): 3D, Electric Currents in the frequency
domain, length unit cm. Two copper discs (radius 10 cm, 0.5 cm thick, lead wires of radius 0.75 cm) with 3 cm of
dielectric between them, in an air cylinder (radius and height 20 cm, insulating surface); terminal 10 kV, the other
electrode grounded. The library model (quartz glass, εr = 4.2, σ = 1e-14 S/m) gives C = 43.443 pF and Re Y =
1.0478e-14 S at all frequencies. Domains are selected by coordinates in the batch class, so that the geometry can be
modified. All runs at 25 frequencies 1 Hz – 1 MHz (voids: 50 Hz and 1 kHz).

| File | Cases | Varied | Columns |
|---|---|---|---|
| `cap_uniform.csv` | 41 | εr 2–10, σ 1e-12 – 1e-6 S/m (case U00: the library model) | cid, eps, sig, f, ReY, ImY (S), P_glass (W, time average at 10 kV amplitude), solve_s |
| `cap_debye.csv` | 32 | εr = ε∞ + Δε/(1 + jωτ): ε∞ 2–5, Δε 1–20, τ 10 µs – 0.1 s, σ 1e-13 – 1e-9 S/m | cid, einf, de, tau, sig, f, ReY, ImY, P_glass, solve_s |
| `cap_layers.csv` | 177 | two layers in the gap: lower layer thickness d1 0.3–2.7 cm, ε1, ε2 2–8, σ1, σ2 1e-12 – 1e-6 S/m | cid, d1 (cm), eps1, sig1, eps2, sig2, f, ReY, ImY, P_glass, E1_avg, E2_avg (mean \|E\| in the lower / upper layer, V/m), E1_max, solve_s |
| `cap_void.csv` | 25 | coin-shaped air void on the axis in the middle of the gap: radius rv 0.2–3 cm, height hv 0.05–1 cm, εr of the glass 2–10 | cid, rv, hv (cm), eps, sig, f, ReY, ImY, P_glass, E1_avg (mean \|E\| in the void), E2_avg (glass), E1_max, solve_s |

**Ferroelectric actuator** (*Hysteresis in Ferroelectric Material*, `ferroelectric_hysteresis.mph`): PZT disc (radius
12.7 mm, thickness 0.254 mm) in air, 2D axisymmetric electrostatics, Jiles–Atherton ferroelectric model; voltage
V0 = Vmax sin(2π t) stepped in t = 0 … 3 (step 0.005, three cycles from the unpolarized state). Cases F00–F03: the library
parameters of PZT-5A (Ps 0.49 C/m², a 4.4e5 V/m, α 3.6e6 m/F, c 0.18, k 1.9e6 V/m) at Vmax = 600, 800, 1000, 1600 V;
the others: Sobol samples of Ps 0.3–0.6 C/m², a 2–8e5 V/m, α 1–4e6 m/F, c 0.05–0.4, k 0.8–3e6 V/m, Vmax 600–1600 V.

| File | Contents |
|---|---|
| `fe_cases.csv` | one row per converged run (239 of 260; 21 parameter sets with very strong coupling did not converge): cid, Ps, a, alpha, c, k, Vmax, solve_s |
| `fe_loops.npz` | `t` (601 steps), `E`, `P` (runs × steps, field and polarization z-component at the centre of the disc), `cid` |

Results and checks: the own axisymmetric finite-element code of the notebook reproduces the library capacitor within
0.13 % (C) and 0.04 % (Re Y); the two-layer runs agree with the series-layer formula in the middle of the gap, the
fringing field adds 5–16 % to the capacitance. The single-point Jiles–Atherton model reproduces the PZT-5A loops of
COMSOL (remanent polarization within 3 %, coercive field within 10–30 %). Solve times: capacitor 10–45 s per case
(25 frequencies, 34 000–44 000 elements), ferroelectric 5–15 s per case.
Regenerating: `python gen_capacitor.py <Class> <cases.json>` / `python gen_ferro.py <Class> <cases.json>` (CAP_MPH,
FE_MPH: paths of the library models without non-ASCII characters), `comsolbatch -inputfile <Class>.class -nosave >
<Class>.out`, then `python convert_dielectrics.py data/dielectrics <run_dir>`.

## Notes for training

* **Currents span many orders of magnitude** (MOSFET subthreshold ~1e-13 A vs. saturation ~1e-4 A;
  diode reverse vs. forward). Train on a transformed target, e.g. `log10(|I| + I_floor)` or
  `asinh(I / I_scale)`, otherwise the network ignores the small currents.
* **Numerical noise floor:** MOSFET currents below ~1e-12 A/µm (and at Vd = 0) are numerical noise
  and can have either sign. Diode current densities below ~1e-8 A/cm² (V ≈ 0, reverse bias of
  long-lifetime diodes) are below the resolution of the simulators: at the heavily doped contacts the
  current is a tiny difference of huge drift and diffusion terms.
* **Solar cell beyond Voc:** points with V > Voc have large negative J (forward diode current). Keep
  them for full J–V learning, or drop rows with `J_mA_cm2 < 0` when learning the power-producing part.
* **Latin hypercube & random order:** any subset of devices is still a reasonable sample. Split
  train/test **by device** (`device_id`), not by row, to test generalization to unseen devices.
* Physics checks for the trained network: MOSFET threshold voltage vs. NA and tox (analytic formula
  in the COMSOL model documentation), diode ideality and saturation current vs. T, solar cell
  Voc temperature coefficient (≈ −2 mV/K) and Jsc ∝ irradiance.

## Loading in Google Colab

```python
import pandas as pd
base = "https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/comsol_datasets/data"
mos = pd.read_csv(f"{base}/mosfet/mosfet_tier2.csv")
diode = pd.read_csv(f"{base}/pn_diode/pn_diode_iv.csv")
solar = pd.read_csv(f"{base}/solar_cell/solar_cell_summary.csv")
bjt = pd.read_csv(f"{base}/bjt_thermal/bjt_thermal_gummel.csv")
bjt = bjt[bjt.VB_V >= 0.5]   # V_B = 0.4 V is at the numerical noise floor
bjt_out = pd.read_csv(f"{base}/bjt_thermal/bjt_thermal_output.csv")
gen = pd.read_csv(f"{base}/generator_2d/generator_losses.csv")
tr = pd.read_csv(f"{base}/transformer_3d/transformer_cases.csv")
```

## Regenerating the data

Requires COMSOL 6.3 with the Semiconductor Module (AC/DC Module for the generator) and a bash shell (Git Bash on Windows).
COMSOL batch Java code cannot write files, so each job prints its results to stdout and
`parse_results.sh` collects them from the logs.

0. `setup_models.sh` – copies the base models from your COMSOL Application Library (and the solved
   bipolar transistor model, see above) into the run directory.
1. `prepare_mosfet.sh`, `prepare_diode.sh`, `prepare_solar.sh`, `prepare_bjt.sh` (and
   `prepare_mosfet_fine.sh` for the dense Id–Vg sweeps; `MAKE=make_bjt_out_job.sh SEC=1200 GROUP=71
   TAG=bjto bash prepare_bjt.sh` for the bipolar output characteristics; `MESH_Y=400 PER_JOB=2 SEC=1500
   GROUP=72 TAG=bjtf COUNT=200 bash prepare_bjt.sh` for the fine-mesh Gummel samples, run with
   `MAXJOBS=5 NP=4`) – sample the device parameters
   (`lhs.awk`, fixed random seeds), write and compile one COMSOL Java class per job
   (`make_*_job.sh`) and put the jobs into the queue directory.
2. `run_queue.sh` – runs up to 4 COMSOL batch processes in parallel (3 cores each), in job-name
   order, with a time limit per job and optional launch deadlines per job group.
3. `parse_results.sh` – builds the CSV files in `data/` from the job logs.

4. Generator: `generator/run_generator.sh` (one COMSOL batch process, about 30 min) runs the sweep and
   writes the CSV files and the figure (`convert_generator.py`, `plot_generator.py`).

Run directory (logs, queue): `comsol_runs` in your home directory (set `RUN=...` to change it).
