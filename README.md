# EVMDOT — Energetic Variational Method for Dynamic Optimal Transport

Learning the energy landscapes of dynamical systems via **E**nergetic **V**ariational **M**ethod for **D**ynamic **O**ptimal **T**ransport, under data quantity–quality trade-offs.

This repository contains the code and data accompanying the paper:

> S. Wang, C. Liu, and W. Hao. *Learning the Energy Landscapes of Dynamical Systems via Energetic Variational Optimal Transport under Data Quantity–Quality Trade-offs.*

---

## Overview

Dynamic optimal transport (DOT) is conventionally posed as a constrained optimization that must explicitly satisfy the continuity equation, which limits modeling flexibility and makes it hard to reconstruct the underlying dynamics directly from data.

**EVMDOT** reformulates DOT within an **energetic variational framework** by combining three ingredients:

- the **flow map**, which recasts the constrained problem as an *unconstrained* one by automatically enforcing the continuity equation `ρ(x,t) = ρ(X,0)/det F(X,t)`;
- the **least action principle (LAP)**, which yields the conservative force from the free energy;
- the **maximum dissipation principle (MDP)**, which yields the dissipative force from the dissipation functional.

Balancing the conservative and dissipative forces (Newton's third law) determines the velocity field and recovers the Hamilton–Jacobi structure of optimal transport from a force-balance perspective:

```
u(x,t) = ∇ϕ(x,t),      ∂ₜϕ + ½|∇ϕ|² = 0
```

Applied to the **Fokker–Planck equation**, EVMDOT reconstructs the **energy landscape** and the **Waddington landscape** directly from time-series density data, with the potential `ψ(x)` parameterized by a small neural network. A key finding is an intrinsic **balance between data quantity and data quality**: sufficient data quantity (multiple trajectories) compensates for limited data quality (a poor observation window), making the reconstruction robust.

The method is then applied to the **ADNI** dataset to infer the potential landscape of amyloid-β (Aβ) and tau, revealing two wells (cognitively normal and Alzheimer's disease stages) and the transition pathway between them.

---

## Method in brief

For the Fokker–Planck system with drift constrained by the fluctuation–dissipation relation, the free energy and dissipation are

```
F(ρ, ψ) = ∫ ρ ln ρ + ψ ρ dx
D(u, ρ) = ½ ∫ (ρ / (σ²/2)) ‖u‖² dx
```

Force balance gives the velocity field

```
u(x,t) = −(σ²/2) ∇ln ρ − (σ²/2) ∇ψ
```

which, substituted into the continuity equation, recovers the Fokker–Planck equation. The potential network `ψ_nn(x; θ)` is trained by minimizing the squared residual of the **energy-dissipation law** over each observed trajectory (integrated with the composite trapezoidal rule in space and time):

```
L⁽ᵐ⁾ = ( F⁽ᵐ⁾(t_K) − F⁽ᵐ⁾(t_1) + Σ_k (σ²/4) Δt_k [ D⁽ᵐ⁾(t_k) + D⁽ᵐ⁾(t_{k+1}) ] )²
D⁽ᵐ⁾(t) = ∫ ρ⁽ᵐ⁾ ‖∇ln ρ⁽ᵐ⁾ + ∇ψ_nn‖² dx
```

The total loss sums over all trajectories. For the ADNI case, an additional density-anchoring regularization (Eq. 3.5) softly enforces the stationary relation `ψ ≈ −ln ρ + const`.

**Default configuration** (all examples): potential parameterized by a fully connected network with **3 hidden layers × 32 nodes, GeLU** activation; optimizer **AdamW**, learning rate **3 × 10⁻⁴**; constant trajectory weights `λ⁽ᵐ⁾ ≡ 1`.

---

## Repository structure

```
EVMDOT/
├── Energy Landscape/                     # §3.1, Fig. 1 — 3-well benchmark
│   ├── 2D_energy_PDE.ipynb               #   generate FP density data (Eq. 2.26 + benchmark Eq. 3.1)
│   └── EnergyOT_2D_energy_PDE.ipynb      #   EVMDOT reconstruction of the energy landscape
│
├── Waddington Landscape/                 # §3.2, Figs. 2–3 — gene-regulatory motifs
│   ├── 2D_stable_PDE.ipynb               #   generate FP data for the 2-gene motif (Eq. 3.2)
│   ├── 3DNumerical_PDE.ipynb             #   generate FP data for the 3-gene motif (Eq. 3.3)
│   ├── EnergyOT_2D_stable_PDE.ipynb      #   EVMDOT reconstruction (2-gene, Fig. 2)
│   └── EnergyOT_3Dexample.ipynb          #   EVMDOT reconstruction (3-gene, projection potential, Fig. 3)
│
└── AD Potential Landscape/               # §3.3, Fig. 4 — Aβ / tau from ADNI
    ├── data_preprocessing.ipynb          #   .mat → time-binned 2D-KDE density (Eq. 3.4)
    ├── EnergyOT_2D_AD.ipynb              #   EVMDOT inference with density-anchor regularization (Eq. 3.5)
    ├── CN_data/                          #   cognitively normal participants (.mat)
    ├── LMCI_data/                        #   late mild cognitive impairment participants (.mat)
    └── AD_data/                          #   Alzheimer's disease participants (.mat)
        └── checkpoints_stable/           #   saved best potential network (best_model_stable.pth)
```

### Shared components (in the `EnergyOT_*` notebooks)

| Component | Role |
|---|---|
| `MLP` | Potential network `ψ_nn(x; θ)` (3 hidden layers × 32, GeLU) |
| `discreteEnergy_density` | Discrete free energy `F(t_k)` on the grid (Eq. 2.37) |
| `LossFunc_potential_density` | Energy-dissipation loss `L⁽ᵐ⁾` (Eq. 2.39) |
| `density_PairDataset` / `collect_*` | Assemble time-series density trajectories and their spatial gradients |
| `boltzmann_anchor_loss` *(AD only)* | Density-anchoring regularizer (Eq. 3.5) |

---

## Requirements

The code is written in Python and runs from Jupyter notebooks. A GPU is optional but recommended for training.

- `python >= 3.9`
- `torch`
- `numpy`
- `scipy`
- `matplotlib`
- `h5py` *(ADNI `.mat` v7.3 files)*

Install with:

```bash
pip install torch numpy scipy matplotlib h5py jupyter
```

---

## Reproducing the results

Each experiment follows the same two-step workflow: **(1) generate / preprocess the time-series density data**, then **(2) train the potential network with EVMDOT**.

### 1. Energy landscape — 3-well benchmark (Fig. 1)

```
Energy Landscape/2D_energy_PDE.ipynb          # solves the FP equation on a grid to produce density trajectories
Energy Landscape/EnergyOT_2D_energy_PDE.ipynb # trains ψ_nn and reconstructs the energy landscape
```

Demonstrates that a single high-quality trajectory (initialized over all three wells) reconstructs the landscape, and that combining several individually-insufficient trajectories (high data quantity) reproduces the benchmark almost perfectly. `σ² = 0.2`.

### 2. Waddington landscape — gene-regulatory motifs (Figs. 2–3)

```
# 2-gene positive-feedback motif (Fig. 2)
Waddington Landscape/2D_stable_PDE.ipynb
Waddington Landscape/EnergyOT_2D_stable_PDE.ipynb

# 3-gene motif with projection potential Ψ(x1,x2) = min_x3 Ψ (Fig. 3)
Waddington Landscape/3DNumerical_PDE.ipynb
Waddington Landscape/EnergyOT_3Dexample.ipynb
```

Uses **early-phase (non-stationary)** density snapshots and shows that increasing data quantity compensates for the low quality induced by the temporal window. `σ² = 0.2` (2-gene), `σ² = 0.02` (3-gene).

### 3. Aβ / tau potential landscape from ADNI (Fig. 4)

```
AD Potential Landscape/data_preprocessing.ipynb   # .mat → 12 time intervals × 2D-KDE density
AD Potential Landscape/EnergyOT_2D_AD.ipynb       # EVMDOT inference of the Aβ–tau potential
```

The longitudinal ADNI measurements are pooled into 12 time intervals (`N_m = 80` points each) and converted to density via 2D Gaussian KDE (Scott's rule). Training adds the density-anchor regularizer (weight `λ = 0.1`) to guide the optimization toward the stationary relation. The inferred landscape shows two wells (CN and AD) separated by a low barrier, with participant trajectories crossing the saddle point. `σ² = 1.0`.

> **Note.** The ADNI-based case is purely data-driven; as discussed in the paper, the inferred landscape can show a gradient inconsistent with known tau dynamics, so mechanism-informed constraints are a natural next step.

---

## Data availability

The ADNI datasets were obtained from the ADNI database: http://adni.loni.usc.edu/. Preprocessed per-participant measurement files are provided under `AD Potential Landscape/{CN,LMCI,AD}_data/`. All simulation data used in the Energy and Waddington landscape experiments are generated by the corresponding `*_PDE.ipynb` notebooks.

---

## Citation

If you use this code, please cite:

```bibtex
@article{wang_evmdot,
  title   = {Learning the Energy Landscapes of Dynamical Systems via Energetic
             Variational Optimal Transport under Data Quantity--Quality Trade-offs},
  author  = {Wang, Shun and Liu, Chun and Hao, Wenrui},
  year    = {2026}
}
```

---

## Contact

- Shun Wang — `spw5793@psu.edu` (Penn State University)
- Chun Liu — `cliu124@illinoistech.edu` (Illinois Institute of Technology)
- Wenrui Hao — `wxh64@psu.edu` (Penn State University)
