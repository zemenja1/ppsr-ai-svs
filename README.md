# ppsr-ai-svs
Training DNN to model semiconductor and magnetic devices.

Teaching materials of the project *AI ve výuce – Elektrotechnologie* (Czech Technical University in
Prague, Faculty of Electrical Engineering). Students train deep neural networks as fast surrogate
models of semiconductor and magnetic device simulations and compare them with COMSOL Multiphysics' built-in DNN
surrogates.

## Case studies

| # | Device | Data | Training |
|---|---|---|---|
| 1 | pn diode (1D) | COMSOL dataset (teacher) + students' own DEVSIM simulations | I–V curves from doping, lifetime, temperature |
| 2 | Silicon solar cell (1D) | COMSOL dataset | J–V curves and Jsc, Voc, FF, efficiency from cell design and operating conditions |
| 3 | MOSFET (2D) | COMSOL dataset | Id(Vg, Vd) of one device (tier 1) and of many device designs (tier 2) |
| 4 | Bipolar transistor with self-heating (2D) | COMSOL dataset | Gummel plots and output characteristics, isothermal and self-heating, from design, ambient temperature and cooling |
| 5 | Permanent-magnet generator (2D) | COMSOL dataset | EMF and losses (hysteresis, eddy, excess, magnets) from the permeability, conductivity and lamination thickness of the iron |

## Repository layout

```
comsol_datasets/   COMSOL training data (CSV), generation scripts, documentation
notebooks/         Google Colab notebooks (notebooks/src: the same notebooks as plain Python, jupytext format)
```

## Notebooks

| Notebook | Content | |
|---|---|---|
| `01_pn_diode.ipynb` | pn diode: physics, DEVSIM simulation, DNN surrogate trained on COMSOL and DEVSIM data | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/01_pn_diode.ipynb) |
| `011_pn_diode.ipynb` | the same as 01, but the plots are not drawn automatically: all simulations and the training run, and the students paste the plotting code (given in text cells) into new code cells themselves | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/011_pn_diode.ipynb) |
| `02_mosfet.ipynb` | MOSFET: physics, threshold voltage and square-law model, DNN for one transistor (tier 1) and for many designs (tier 2), physics checks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/02_mosfet.ipynb) |
| `03_bjt_thermal.ipynb` | bipolar transistor with self-heating: physics, thermal resistance from the data, DNN for the Gummel and output characteristics (isothermal and self-heating), physics checks, quality of the training data (mesh convergence, DEVSIM cross-check), safe operating voltage | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/03_bjt_thermal.ipynb) |
| `04_magnetism.ipynb` (draft) | study material of the two lectures on magnetic materials. Part I: B, H, M, demagnetizing field, χ(T) and types of magnetic order (with a video of paramagnetic liquid O₂), exchange and mean-field M(T). Part II: demagnetizing factors, Stoner–Wohlfarth loops and astroid, shape vs crystal anisotropy, micromagnetics with magnum.np (single-domain size, wall width, wall motion), coercivity by rotation vs wall depinning (COMSOL reference data), hysteresis loss; devices: transformer (COMSOL 3D vs magnetic circuit) and PM generator (COMSOL vs own 2D FEM), DNN surrogates and their accuracy; core losses, permanent magnets, materials in numbers; recording (superparamagnetic limit), GMR/TMR and STT-MRAM switching (macrospin LLGS and magnum.np) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/04_magnetism.ipynb) |
| `05_dielectrics.ipynb` (draft) | dielectric materials: polarization and bound charge, C = εr·C0, Clausius–Mossotti, fringing field of a real capacitor (own axisymmetric FEM vs COMSOL 3D), polarization mechanisms (Lorentz, Debye, Drude), temperature, losses (tan δ, conduction vs displacement), Debye relaxation and Cole–Cole plot, Maxwell–Wagner two-layer insulation, voids, ferroelectrics (Landau, Jiles–Atherton loops vs COMSOL, DC bias), high-k; equivalent-circuit fits, DNN surrogates (forward and inverse) trained on COMSOL datasets | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zemenja1/ppsr-ai-svs/blob/main/notebooks/05_dielectrics.ipynb) |

See [comsol_datasets/README.md](comsol_datasets/README.md) for the description of all datasets.

## Using the data in Google Colab

```python
import pandas as pd
base = "https://raw.githubusercontent.com/zemenja1/ppsr-ai-svs/main/comsol_datasets/data"
diode = pd.read_csv(f"{base}/pn_diode/pn_diode_iv.csv")
solar = pd.read_csv(f"{base}/solar_cell/solar_cell_summary.csv")
mosfet = pd.read_csv(f"{base}/mosfet/mosfet_tier2.csv")
generator = pd.read_csv(f"{base}/generator_2d/generator_losses.csv")
```

## License

* Source code (scripts, notebook code): [MIT](LICENSE)
* Datasets and teaching materials: [CC BY 4.0](LICENSE-DATA)

COMSOL model files (`.mph`) are not included: they are licensed under the COMSOL Software License
Agreement. The scripts copy them from your own COMSOL installation
(`comsol_datasets/scripts/setup_models.sh`).
