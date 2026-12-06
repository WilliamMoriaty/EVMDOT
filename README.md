# EVMDOT: Energetic Variational Method for Dynamic Optimal Transport

Code accompanying the paper

> S. Wang, C. Liu, and W. Hao. *Learning the Energy Landscapes of Dynamical Systems via Energetic Variational Optimal Transport.* Submitted, 2026.

EVMDOT learns the potential (energy) landscape of a stochastic dynamical system from a few snapshots of its population, given either as densities on a grid or as unpaired particle clouds. The notebooks reproduce the three applications in the paper:

- a three-well energy landscape (benchmark);
- the Waddington landscapes of two gene-regulatory motifs;
- the Aβ–p-tau landscape of Alzheimer's disease, learned from ADNI data.

---

## Idea

The Wasserstein distance plays two roles: it is the length of the shortest path in Benamou–Brenier optimal transport, and it measures dissipation in Wasserstein gradient flows. EVMDOT derives both from a single force balance.

The dynamics are written on the flow map $x(X,t)$, so the continuity equation holds automatically. The **least action principle** gives the conservative force and the **maximum dissipation principle** gives the dissipative force. Their balance yields one equation of motion with two limits:

- **Conservative limit (dynamic optimal transport).** With no dissipation, the particles feel no force and move along straight lines at constant speed. The Eulerian form of this motion is the Hamilton–Jacobi equation

$$
u=\nabla\phi,\qquad \partial_t\phi+\tfrac12|\nabla\phi|^2=0 .
$$

- **Dissipative limit (Wasserstein gradient flow).** With no inertia, $\gamma u=-\nabla\frac{\delta\mathcal F}{\delta\rho}$.

The paper relates the two limits in three ways:

- The total dissipation of a gradient flow is bounded below by $\gamma W_2^2(\rho_0,\rho_T)/T$.
- The gradient flow minimizes a dynamic optimal transport problem once a running cost depending on the free energy is added; it then satisfies a Hamilton–Jacobi equation with a source term.
- A time-dependent external potential attains the bound, which gives the minimum work for finite-time driving.

## Learning the potential of a Fokker–Planck equation

For the Fokker–Planck equation

$$
\partial_t\rho+\nabla\cdot(a\rho)=\tfrac12\nabla\cdot(\sigma^2\nabla\rho),\qquad a=-\tfrac{\sigma^2}{2}\nabla\psi ,
$$

with known noise intensity $\sigma$, the potential is the minimizer of

$$
\mathcal J[\psi]=\mathcal F(\rho_T,\psi)-\mathcal F(\rho_0,\psi)+\int_0^T\Psi^{\ast}(\rho_t,\psi)\ dt ,
$$

where

$$
\mathcal F(\rho,\psi)=\int_\Omega(\rho\ln\rho+\psi\rho)\ dx,\qquad
\Psi^{\ast}(\rho,\psi)=\frac{\sigma^2}{4}\int_\Omega\rho\ \Vert \nabla\ln\rho+\nabla\psi\Vert ^2\ dx .
$$

The objective uses only the observed densities. It does not require pairing particles across time, and it imposes no boundary condition on $\psi$. It also identifies the true potential $\psi^{\ast}$:

$$
\mathcal J[\psi]-\mathcal J[\psi^{\ast}]=\frac{\sigma^2}{4}\int_\Omega\bar\rho\ \Vert \nabla\psi-\nabla\psi^{\ast}\Vert ^2\ dx\ \ge 0,
\qquad \bar\rho=\int_0^T\rho_t\ dt ,
$$

so $\psi$ is determined up to a constant on each connected component of $\lbrace \bar\rho\gt 0\rbrace$.

Let the snapshots be observed at times $t_1\lt \dots\lt t_K$, with $M$ trajectories. The objective is discretized with the trapezoidal rule in time, and $\psi_\theta$ is a neural network:

$$
\mathcal L(\theta)=\sum_{m=1}^{M}\lambda^{(m)}\sum_{k=1}^{K-1}\Big(\langle\psi_\theta\rangle^{(m)}_{k+1}-\langle\psi_\theta\rangle^{(m)}_{k}+\frac{\Delta t_k}{2}\big[G^{(m)}_k(\psi_\theta)+G^{(m)}_{k+1}(\psi_\theta)\big]\Big).
$$

The two algorithms of the paper differ only in how the averages $\langle\cdot\rangle_k$ and the terms $G_k$ are computed:

| | Data | $\langle g\rangle_k$ | $G_k(\psi)$ |
|---|---|---|---|
| **Algorithm 2.1** | densities on a grid | trapezoidal quadrature | $\sum_h W_h\big[\frac{\sigma^2}{4}\rho_{h,k}\Vert \nabla\psi\Vert ^2+\frac{\sigma^2}{2}\nabla_h\rho_{h,k}\cdot\nabla\psi\big]$ (no $\ln\rho$, no division by $\rho$) |
| **Algorithm 2.2** | unpaired particles | sample mean | $\big\langle\frac{\sigma^2}{4}\Vert \nabla\psi\Vert ^2-\frac{\sigma^2}{2}\Delta\psi+\lambda_{\mathrm{reg}}\Vert \nabla^2\psi\Vert _F^2\big\rangle_k+\frac{\sigma^2}{2}B_k(\psi)$ |

In Algorithm 2.2:

- $B_k$ is the boundary term for reflecting walls, estimated from the particles within a distance $\delta$ of the wall. It vanishes on $\mathbb R^d$.
- The Hessian penalty keeps the objective bounded below on an empirical measure.
- The model is selected on held-out particles.

After training, $\psi$ is normalized by $\langle\psi\rangle_{\bar\rho}=0$ and checked by a forward run from the first snapshot. Density data are compared to the solution of the Fokker–Planck equation by the $L^1$ error; particle data are compared to a simulation of $dX=-\frac{\sigma^2}{2}\nabla\psi\ dt+\sigma\ dW$ by the MMD.

The paper also treats a time-dependent potential $\psi(x,t)$. The code in this repository uses a time-independent potential $\psi(x)$.

---

## Repository structure

```
EVMDOT/
├── Energy Landscape/        # Sec. 3.1, Fig. 1, Table 1
│   ├── 2D_energy_Numerical_PDE.py         # FP solver (Alg. SM3.1)
│   ├── 2D_energy_Numerical_SDE.ipynb      # particle data (Alg. SM3.2), Fig. 1e
│   ├── EnergyOT_2D_energy_density.ipynb   # EVMDOT, densities (Alg. 2.1)
│   ├── EnergyOT_2D_energy_particle.ipynb  # EVMDOT, particles (Alg. 2.2)
│   ├── EnergyOT_2D_energy_particle_group00_01_02.ipynb
│   │                                      # early-stage coverage (Table 1)
│   └── EnergyOT_2D_energy_JKOnetstar.ipynb  # JKOnet* baseline
│
├── Waddington Landscape/    # Sec. 3.2, Figs. 2 and 3
│   ├── 2D_stable_Numerical_SDE.ipynb        # two-gene: particle data
│   ├── EnergyOT_2D_stable_particle.ipynb    # two-gene: EVMDOT (Alg. 2.2)
│   ├── EnergyOT_2D_stable_JKOnetstar.ipynb  # two-gene: JKOnet* baseline
│   ├── 3DNumerical_SDE.ipynb                # three-gene: particle data
│   ├── EnergyOT_3Dexample_particle.ipynb    # three-gene: EVMDOT (Alg. 2.2)
│   └── EnergyOT_3Dexample_JKOnet.ipynb      # three-gene: JKOnet, JKOnet*
│
└── AD Potential Landscape/  # Sec. 3.3, Fig. 4, Table 2
    ├── data_preprocessing_v3_batch.ipynb    # ADNI CSF tables -> visits
    └── EnergyOT_2D_AD_particle.ipynb        # EVMDOT, comparisons, metrics
```

JKOnet* is the method of Terpin, Lanzetti, Gadea and Dörfler, *Learning Diffusion at Lightspeed* (NeurIPS 2024). Its notebooks include the integration-by-parts variant JKOnet*-IBP. They use the same training and held-out particles as the EVMDOT notebooks; the data cell prints a SHA-1 fingerprint of the particles for checking.

---

## Installation

The code consists of Python scripts and Jupyter notebooks. A CUDA GPU is recommended.

```bash
pip install torch numpy scipy matplotlib pandas h5py pot scikit-learn openpyxl jupyter
```

`pot` provides the optimal-transport couplings for the JKOnet baselines, and `openpyxl` reads the ADNI spreadsheet.

**Device.** Each notebook selects a fixed GPU in its first cell, for example `cuda:5` or `GPU_ID`. Change the index to one that exists on your machine. The PDE script takes the GPUs as an argument: `--gpus 0`.

**Data paths.** The data-generation notebooks write their output (`results_*`) to the folder they are run from. The training notebooks read it from `OT_Benchmark/results_*`; the path is set by `PDE_DIR` or `data_dir` in their data cell. Either move the generated folder, for example

```bash
cd "Waddington Landscape"
mkdir -p OT_Benchmark && mv results_2D_stable OT_Benchmark/
```

or edit that path in the training notebook.

---

## Reproducing the results

### 1. Energy landscape (Section 3.1, Fig. 1, Table 1)

The benchmark potential is

$$
\psi(x,y)=\Big(\frac{x^2}{2}+\frac{y-1}{2}\Big)^2+\frac{\big((y-1)^2-1\big)^2}{2}
$$

on $[-2,2]\times[-1.5,3]$ with reflecting walls and $\sigma^2=0.2$. It has three wells, at $(0,2)$, $(-1,0)$ and $(1,0)$.

1. **Density snapshots.** `python 2D_energy_Numerical_PDE.py --gpus 0` solves the Fokker–Planck equation (finite volumes, donor-cell upwind flux, zero-flux walls, $161^2$ grid). It saves snapshots at $t=0,3,\dots,27$ for 64 Gaussian initial conditions.

   The training notebooks read the snapshots `group_00`–`group_02` and `group_04` from `OT_Benchmark/results_2D_energy/`:
   - `group_04`: uniform initial density (Fig. 1);
   - `group_00`, `group_01`, `group_02`: Gaussians centred at $(1,0)$, $(-1,0)$ and $(0,2)$ (Table 1).
   <!-- TODO(authors): the script draws its 64 centres at random (seed 42) and has no uniform initial condition, so it does not yet produce group_00–02 and group_04. Add the generating notebook (2D_energy_PDE.ipynb) or an option to the script. -->
2. **Particle snapshots for Fig. 1e.** `2D_energy_Numerical_SDE.ipynb` simulates the SDE by Euler–Maruyama with reflection at the walls, using 20 000 particles. The uniform initial condition is saved to `results_2D_energy_SDE_uniform/` and the 64 Gaussian initial conditions to `results_2D_groups_energy_SDE/`.
3. **Training (Fig. 1b–d, f).** Each notebook trains one network on the early window $t\in[0,12]$ and one on the late window $t\in[15,27]$:
   - `EnergyOT_2D_energy_density.ipynb`: Algorithm 2.1;
   - `EnergyOT_2D_energy_particle.ipynb`: Algorithm 2.2, with 20 000 particles per snapshot sampled from the densities and 20 % held out;
   - `EnergyOT_2D_energy_JKOnetstar.ipynb`: JKOnet* baseline.

   Each notebook solves the Fokker–Planck equation with the learned potential from 100 random initial conditions and saves the test errors to `forward_error_random_ic_boxplot.mat` (Fig. 1f).
4. **Early-stage coverage (Table 1).** `EnergyOT_2D_energy_particle_group00_01_02.ipynb` trains one network per design:
   - each single trajectory observed at $t=1,\dots,12$;
   - the three trajectories together, each observed at $t=3,6,9,12$.

   The density column uses the same designs in `EnergyOT_2D_energy_density.ipynb` (`EXPERIMENTS`, `TIME_WINDOWS`).

### 2. Waddington landscape (Section 3.2, Figs. 2 and 3)

The drifts are not of gradient form. The reference landscape is $U=-\ln\rho_{ss}$, and the gradient model recovers it up to a correction driven by the circulating flux on transient data (see the paper).

**Two-gene positive-feedback motif (Fig. 2).** The parameters are $a_i=b_i=k_i=1$, $n=4$, $S=0.5$ and $\sigma^2=0.2$. The initial condition is a Gaussian in the progenitor well $x_A$.

1. `2D_stable_Numerical_SDE.ipynb` generates the particle snapshots and writes them to `results_2D_stable/`.
2. `EnergyOT_2D_stable_particle.ipynb` runs EVMDOT (Algorithm 2.2) and `EnergyOT_2D_stable_JKOnetstar.ipynb` the JKOnet* baseline. The prediction test (Fig. 2f) starts from the training initial condition at $x_A$ and from an unseen one at $x_C$.

**Three-gene motif (Fig. 3).** The parameters are in Table SM1, with $\sigma^2=0.04$. There are 64 Gaussian initial conditions with random centres, split into 32 for training and 32 for testing, and 20 000 particles per snapshot.

1. `3DNumerical_SDE.ipynb` generates the particle snapshots and writes them to `results_3D_stable/`.
2. `EnergyOT_3Dexample_particle.ipynb` runs EVMDOT. `EnergyOT_3Dexample_JKOnet.ipynb` runs the baselines and computes the $L^1$ and MMD errors on the 32 unseen initial conditions (Fig. 3f); its comparison cell loads the EVMDOT checkpoint.

The projected landscape $\Psi(x_1,x_2)=\min_{x_3}\Psi(x_1,x_2,x_3)$ is used for plotting.

### 3. Aβ and p-tau in Alzheimer's disease (Section 3.3, Fig. 4, Table 2)

1. **Data.** Obtain the ADNI data (see [Data availability](#data-availability)). Place the export `ADNIMERGE Customized CSF.xlsx` in `AD Potential Landscape/`. It has the sheets *ADNIMERGE*, *ADNI Org.*, *CSF Biomarker* and *ADNI 1 Biomarker*.
2. **Preprocessing.** `data_preprocessing_v3_batch.ipynb` corrects the UPENN CSF batches, computes one value per visit, attaches the ADNIMERGE baseline diagnosis and writes `kde_tbin_mat_v3/visits_all.csv`. The folders `CN_data/`, `LMCI_data/` and `AD_data/` of earlier versions are only used for a consistency check.
3. **EVMDOT and evaluation.** `EnergyOT_2D_AD_particle.ipynb` works on the 83 participants observed at years 0, 1 and 3 after their first valid measurement. The coordinates are $x_1=374-\mathrm{A}\beta_{42}$ and $x_2=$ p-tau, both in pg/mL. The notebook:
   - estimates a diagonal diffusion matrix $D$ and the measurement error from all valid visits, with a Student-$t$ model of the increments ($D\approx\mathrm{diag}(12.2,\ 7.4)$ units²/yr);
   - trains Algorithm 2.2 on the three snapshots as unpaired point clouds, with drift $-D\nabla\psi$;
   - selects $\lambda_{\mathrm{reg}}$ and the epoch on five participant-level splits;
   - compares EVMDOT with the Gibbs stationary model ($\psi=-\ln\bar\rho$) and a static model by five-fold cross-fitting.

   The within-participant pairing is used only for evaluation: binned velocities, per-participant velocity direction, and the probability and number of amyloid-level transitions. The outputs, Fig. 4 and Table 2, are written to `particle_AD_v3_panel013/`. The metrics are defined in Section SM4 of the Supplementary Materials.

### Training settings

| Experiment | Notebook | $\sigma^2$ | $\psi_\theta$ (hidden layers × width) | Optimizer | Epochs | $\lambda_{\mathrm{reg}}$ |
|---|---|---|---|---|---|---|
| Energy, density | `EnergyOT_2D_energy_density` | 0.2 | 4 × 16, tanh | AdamW, $3\times10^{-4}$ | 5001 | – |
| Energy, particle | `EnergyOT_2D_energy_particle` | 0.2 | 4 × 16, tanh | AdamW, $3\times10^{-4}$ | 5001 | $10^{-4}$ |
| Energy, Table 1 | `EnergyOT_2D_energy_particle_group00_01_02` | 0.2 | 4 × 16, tanh | AdamW, $10^{-3}$ | 5001 | $10^{-4}$ |
| Two-gene motif | `EnergyOT_2D_stable_particle` | 0.2 | 4 × 32, SiLU | AdamW, $5\times10^{-4}$ | 5001 | $10^{-4}$ |
| Three-gene motif | `EnergyOT_3Dexample_particle` | 0.04 | 4 × 32, SiLU | AdamW, $5\times10^{-4}$ | 5001 | $10^{-5}$ |
| ADNI | `EnergyOT_2D_AD_particle` | $D$ estimated | 3 × 32, GELU | AdamW, $10^{-3}$, full batch | selected (≤ 4001) | selected |

---

## Data availability

Data used in the Alzheimer's disease application were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database ([adni.loni.usc.edu](https://adni.loni.usc.edu)). Access requires an application to ADNI and acceptance of the ADNI Data Use Agreement. All simulation data are generated by the notebooks in `Energy Landscape/` and `Waddington Landscape/`.

## Citation

```bibtex
@misc{wang2026evmdot,
  title  = {Learning the Energy Landscapes of Dynamical Systems via Energetic Variational Optimal Transport},
  author = {Wang, Shun and Liu, Chun and Hao, Wenrui},
  year   = {2026},
  note   = {Submitted}
}
```

## Acknowledgments

S.W. and W.H. were supported by the National Institute of General Medical Sciences through grant 1R35GM146894 and by the Huck Chair in AI Mathematical Modeling from Penn State University's Huck Institutes of the Life Sciences. C.L. was partially supported by the National Science Foundation through grants DMS-2410742 and DMS-2118181.
