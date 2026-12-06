#!/usr/bin/env python3
# coding: utf-8
"""
2D_energy_Numerical_PDE.py
==========================
Numerical solution of the 2D Fokker-Planck equation (no-flux boundary).

This version uses a six-point explicit scheme (forward Euler in time + five-point spatial stencil),
with a donor-cell upwind flux for the advection term and central differences for the diffusion term.
The time step is computed automatically from the explicit stability constraint with a safety factor.
"""

import os
import time
import argparse
import pickle
import multiprocessing as mp

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Global hyperparameters ──────────────────────────────────────────────────────────────
T_SAVE       = [0,3,6,9,12,15,18,21,24,27]
GRID_SIZE    = 161          # number of grid points per direction, boundaries included
DT_MAX       = 0.001        # maximum step allowed for the explicit scheme (the final step is min(DT_MAX, DT_stable))
DT_SAFETY    = 0.90         # stability safety factor
X_MIN, X_MAX = -2.0, 2.0   # computational domain along x
Y_MIN, Y_MAX = -1.5, 3.0   # computational domain along y
INIT_VAR     = 0.1
RENORM_EVERY = 200
SIGMA_SQ     = 0.2
D_DIFF       = SIGMA_SQ / 2  # 

N_GROUPS = 64
SAVE_DIR = 'results_2D_groups_energy_explicit6_noflux'


# ════════════════════════════════════════════════════════════════════════════
#  Core numerical methods
# ════════════════════════════════════════════════════════════════════════════

# ════════════════════════════════════════════════════════════════════════════
#  Six-point explicit scheme (no-flux BC): donor-cell advection + central-difference diffusion
# ════════════════════════════════════════════════════════════════════════════

def _upwind_divergence_noflux(P: torch.Tensor,
                              f1: torch.Tensor, f2: torch.Tensor,
                              dx: float, dy: float) -> torch.Tensor:
    """
    Compute the donor-cell upwind flux divergence ∇·(fP) under no-flux boundary conditions.
    The normal flux vanishes at the boundary (J·n = 0).
    """
    # ── x direction: interior face fluxes F_{i+1/2,j}, i = 0…Nx-2 ──────────────────
    F_x = (torch.clamp(f1[:-1, :], min=0.0) * P[:-1, :]
         + torch.clamp(f1[1:,  :], max=0.0) * P[1:,  :])   # [Nx-1, Ny]

    div_x = torch.zeros_like(P)
    div_x[0,    :] =  F_x[0,  :] / dx           # F_{1/2}  - 0 (left boundary flux = 0)
    div_x[1:-1, :] = (F_x[1:, :] - F_x[:-1, :]) / dx
    div_x[-1,   :] = -F_x[-1, :] / dx           # 0 - F_{Nx-3/2} (right boundary flux = 0)

    # ── y direction: interior face fluxes F_{i,j+1/2}, j = 0…Ny-2 ──────────────────
    F_y = (torch.clamp(f2[:, :-1], min=0.0) * P[:, :-1]
         + torch.clamp(f2[:,  1:], max=0.0) * P[:,  1:])   # [Nx, Ny-1]

    div_y = torch.zeros_like(P)
    div_y[:,    0] =  F_y[:,  0] / dy
    div_y[:, 1:-1] = (F_y[:, 1:] - F_y[:, :-1]) / dy
    div_y[:,   -1] = -F_y[:, -1] / dy

    return div_x + div_y


def _laplacian_noflux(P: torch.Tensor,
                      dx: float, dy: float) -> torch.Tensor:
    """
    Laplacian with no-flux (zero-gradient Neumann) boundary conditions:
    one-sided differences at the boundary, equivalent to ghost cells P[-1]=P[1], P[Nx]=P[Nx-2].
    """
    lap_x = torch.zeros_like(P)
    lap_x[1:-1, :] = (P[2:, :] - 2.0 * P[1:-1, :] + P[:-2, :]) / (dx * dx)
    lap_x[0,    :] = (P[1,  :] - P[0,    :]) / (dx * dx)
    lap_x[-1,   :] = (P[-2, :] - P[-1,   :]) / (dx * dx)

    lap_y = torch.zeros_like(P)
    lap_y[:, 1:-1] = (P[:, 2:] - 2.0 * P[:, 1:-1] + P[:, :-2]) / (dy * dy)
    lap_y[:,    0] = (P[:,  1] - P[:,    0]) / (dy * dy)
    lap_y[:,   -1] = (P[:, -2] - P[:,   -1]) / (dy * dy)

    return lap_x + lap_y


def _explicit_six_point_step_noflux(P: torch.Tensor,
                                    f1: torch.Tensor, f2: torch.Tensor,
                                    D: float, dx: float, dy: float,
                                    dt: float) -> torch.Tensor:
    """
    Six-point explicit scheme (2D):
      P^{n+1} = P^n + dt * [ D·ΔP^n - ∇·(f P^n) ]

    No-flux boundary: zero-gradient Neumann BC for the diffusion term, zero boundary flux for the advection term.
    """
    lap   = _laplacian_noflux(P, dx, dy)
    div_fP = _upwind_divergence_noflux(P, f1, f2, dx, dy)
    return P + dt * (D * lap - div_fP)


# ════════════════════════════════════════════════════════════════════════════
#  Drift field construction (independent x/y bounds, both endpoints included)
# ════════════════════════════════════════════════════════════════════════════

def build_drift_field(grid_size, x_min, x_max, y_min, y_max, dev):
    """
    x axis: [x_min, x_max], y axis: [y_min, y_max], grid_size points each.
    dx = (x_max - x_min) / (grid_size - 1)
    dy = (y_max - y_min) / (grid_size - 1)
    """
    dx = (x_max - x_min) / (grid_size - 1)
    dy = (y_max - y_min) / (grid_size - 1)
    xr = np.linspace(x_min, x_max, grid_size, dtype=np.float32)
    yr = np.linspace(y_min, y_max, grid_size, dtype=np.float32)
    dV = dx * dy

    tx = torch.tensor(xr, device=dev)
    ty = torch.tensor(yr, device=dev)
    X, Y = torch.meshgrid(tx, ty, indexing='ij')   # [Nx, Ny]

    # Potential: V(x,y) = (x²/2 + (y-1)/2)² + ((y-1)²-1)²/2
    # ∂V/∂x = x·(x² + (y-1))
    # ∂V/∂y = (x²/2 + (y-1)/2) + 2(y-1)·((y-1)²-1)
    # f = -σ²/2 · ∇V
    u  = X**2 / 2.0 + (Y - 1.0) / 2.0    # x²/2 + (y-1)/2
    w  = (Y - 1.0)**2 - 1.0               # (y-1)²-1
    f1 = -0.5 * SIGMA_SQ * X * (X**2 + (Y - 1.0))
    f2 = -0.5 * SIGMA_SQ * (u + 2.0*(Y - 1.0)*w)

    return xr, yr, dx, dy, dV, f1, f2


# ════════════════════════════════════════════════════════════════════════════
#  Main integration loop (six-point explicit scheme, no-flux BC)
# ════════════════════════════════════════════════════════════════════════════

def run_fokker_planck(
    mu0, f1, f2,
    dx, dy, dV,
    dt, t_save=T_SAVE,
    init_var=INIT_VAR, renorm_every=RENORM_EVERY,
    D=D_DIFF, dev=None, verbose=False,
):
    if dev is None:
        dev = f1.device

    mu0 = np.asarray(mu0, dtype=np.float32)
    mu  = torch.tensor(mu0, device=dev, dtype=torch.float32)

    Nx, Ny = f1.shape
    Gx = torch.linspace(X_MIN, X_MAX, Nx, device=dev, dtype=torch.float32)
    Gy = torch.linspace(Y_MIN, Y_MAX, Ny, device=dev, dtype=torch.float32)
    X, Y = torch.meshgrid(Gx, Gy, indexing='ij')

    P = torch.exp(-((X - mu[0])**2 + (Y - mu[1])**2) / (2.0 * init_var))
    P = P.clamp(min=0.0)
    P = P / (P.sum() * dV)

    t_save_set = set(t_save)
    snapshots  = {}
    T_max      = max(t_save)
    steps      = int(round(T_max / dt))

    if 0 in t_save_set:
        snapshots[0] = P.cpu().numpy().copy()
        if verbose:
            print(f'    t=  0  saved', flush=True)

    for s in range(1, steps + 1):

        # ── Six-point explicit scheme (no-flux BC version) ────────────────────────────
        P = _explicit_six_point_step_noflux(P, f1, f2, D, dx, dy, dt)
        # ────────────────────────────────────────────────────────

        if s % renorm_every == 0:
            P   = P.clamp(min=0.0)
            tot = P.sum().item() * dV
            if tot > 0:
                P = P / tot

        t_cur = round(s * dt, 8)
        t_int = int(round(t_cur))
        if (abs(t_cur - t_int) < dt * 0.5
                and t_int in t_save_set and t_int not in snapshots):
            P_s = P.clamp(min=0.0)
            tot = P_s.sum().item() * dV
            if tot > 0:
                P_s = P_s / tot
            snapshots[t_int] = P_s.cpu().numpy().copy()
            if verbose:
                print(f'    t={t_int:3d}  saved  '
                      f'(sum*dV={P_s.sum().item()*dV:.5f}  '
                      f'max={P_s.max().item():.3e})', flush=True)

        if len(snapshots) == len(t_save):
            break

    return snapshots


# ════════════════════════════════════════════════════════════════════════════
#  Single group: solve + pkl + png
# ════════════════════════════════════════════════════════════════════════════

def process_single_group(g, mu0, save_dir, f1, f2, xr, yr, dx, dy, dV, dt, dev):
    t0  = time.time()
    mu0 = np.asarray(mu0, dtype=np.float32)
    print(f'[Group {g:02d}] mu0={np.round(mu0, 3)}  starting ...', flush=True)

    snapshots = run_fokker_planck(
        mu0, f1, f2, dx, dy, dV,
        dt=dt, t_save=T_SAVE,
        init_var=INIT_VAR, renorm_every=RENORM_EVERY,
        D=D_DIFF, dev=dev, verbose=False,
    )

    # ── pkl ───────────────────────────────────────────────────────
    pkl_path = os.path.join(save_dir, f'group_{g:02d}_snapshots.pkl')
    with open(pkl_path, 'wb') as fp:
        pickle.dump({
            'group':     g,
            'mu0':       mu0.tolist(),
            'snapshots': snapshots,
            'xr':        xr,
            'yr':        yr,
            't_save':    T_SAVE,
            'params': {
                'model':     '2D energy explicit-6 no-flux',
                'grid_size': GRID_SIZE,
                'dt':        dt,
                'x_min':     X_MIN,
                'x_max':     X_MAX,
                'y_min':     Y_MIN,
                'y_max':     Y_MAX,
                'D':         D_DIFF,
                'sigma_sq':  SIGMA_SQ,
                'drift':     'f1=-0.5*sigma_sq*(x^3-x), f2=-0.5*sigma_sq*y',
                'init_var':  INIT_VAR,
                'scheme':    'explicit six-point (Euler) + Donor-Cell upwind + central diffusion',
                'bc':        'no-flux (zero-flux Neumann)',
                'advection': 'Donor-Cell (First-Order Upwind)',
            },
        }, fp)

    # ── png: density heatmap ─────────────────────────────────────────

    K     = len(T_SAVE)
    ncols = 5
    nrows = (K + ncols - 1) // ncols
    ext = [float(xr[0]), float(xr[-1] + dx),
           float(yr[0]), float(yr[-1] + dy)]

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.2 * ncols, 4.0 * nrows),
                             squeeze=False)

    for idx, t_k in enumerate(T_SAVE):
        ax  = axes[idx // ncols][idx % ncols]
        P_k = snapshots[t_k]

        im = ax.imshow(P_k.T, origin='lower', extent=ext,
                       cmap='turbo', aspect='equal', vmin=0)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label=r'$P(x,y,t)$')

        ax.set_title(rf'$t={t_k}$', fontsize=10)
        ax.set_xlabel(r'$x$', fontsize=9)
        ax.set_ylabel(r'$y$', fontsize=9)

    for idx in range(K, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    mu_str = np.round(mu0, 2).tolist()
    fig.suptitle(
        f'Group {g:02d} — Fokker-Planck 2D oscillation '
        f'(explicit six-point, no-flux BC, Donor-Cell upwind)\n'
        rf'$\mu_0={mu_str}$,  $\sigma^2={INIT_VAR}$,  $D={D_DIFF}$  '
        f'dt={dt:.6f}',
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    png_path = os.path.join(save_dir, f'group_{g:02d}_marginal.png')
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    elapsed = time.time() - t0
    print(f'[Group {g:02d}] done {elapsed:.1f}s → {pkl_path}', flush=True)


# ════════════════════════════════════════════════════════════════════════════
#  Stable time step for the explicit scheme
# ════════════════════════════════════════════════════════════════════════════

def compute_stable_dt(dx, dy, D, f1, f2, safety=DT_SAFETY):
    """
    Conservative stability constraint for the explicit advection-diffusion update:
      dt <= safety / ( |f1|/dx + |f2|/dy + 2D(1/dx² + 1/dy²) )_max
    """
    adv_rate = (f1.abs() / dx + f2.abs() / dy).max().item()
    diff_rate = 2.0 * D * (1.0 / (dx * dx) + 1.0 / (dy * dy))
    return safety / (adv_rate + diff_rate + 1e-12)


# ════════════════════════════════════════════════════════════════════════════
#  Parallel worker
# ════════════════════════════════════════════════════════════════════════════

def worker_fn(rank, gpu_ids, group_list, mu_all, save_dir):
    dev = torch.device(f'cuda:{gpu_ids[rank]}')
    print(f'[Worker {rank}] GPU cuda:{gpu_ids[rank]}  groups: {group_list}',
          flush=True)

    xr, yr, dx, dy, dV, f1, f2 = build_drift_field(GRID_SIZE, X_MIN, X_MAX, Y_MIN, Y_MAX, dev)

    f_max       = max(f1.abs().max().item(), f2.abs().max().item())
    dt_stable   = compute_stable_dt(dx, dy, D_DIFF, f1, f2, safety=DT_SAFETY)
    dt_use      = min(DT_MAX, dt_stable)
    cfl_adv_ref = dx / max(f_max, 1e-12)
    cfl_diff_ref = dx * dx / (4 * D_DIFF)

    print(f'[Worker {rank}] |f_max|={f_max:.1f}  dx={dx:.5f}  '
          f'CFL_adv(ref)={cfl_adv_ref:.6f}  CFL_diff(ref)={cfl_diff_ref:.6f}  '
          f'DT_stable={dt_stable:.6f}  DT_use={dt_use:.6f}',
          flush=True)

    for g in group_list:
        process_single_group(
            g, mu_all[g], save_dir,
            f1, f2, xr, yr, dx, dy, dV, dt_use, dev,
        )

    print(f'[Worker {rank}] finished.', flush=True)


# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='2D Oscillation FP — explicit six-point + Donor-Cell upwind, no-flux BC (multi-GPU)')
    parser.add_argument('--gpus',   type=str, default='4,5,6,7')
    parser.add_argument('--groups', type=str, default=None)
    args = parser.parse_args()

    gpu_ids   = [int(x) for x in args.gpus.split(',')]
    n_workers = len(gpu_ids)

    np.random.seed(42)
    mu_all = np.column_stack([
        np.random.uniform(X_MIN + 0.3, X_MAX - 0.3, N_GROUPS),   # x: [-1.2, 1.2]
        np.random.uniform(Y_MIN + 0.3, Y_MAX - 0.3, N_GROUPS),   # y: [-0.2, 1.7]
    ]).astype(np.float32)

    groups_to_run = (
        [int(x) for x in args.groups.split(',')]
        if args.groups else list(range(N_GROUPS))
    )

    os.makedirs(SAVE_DIR, exist_ok=True)

    dx_ref = (X_MAX - X_MIN) / (GRID_SIZE - 1)
    dy_ref = (Y_MAX - Y_MIN) / (GRID_SIZE - 1)
    print(f'Scheme : explicit six-point (no-flux) + Donor-Cell upwind + central diffusion')
    print(f'BC     : no-flux (zero-flux Neumann)  x∈[{X_MIN},{X_MAX}]  y∈[{Y_MIN},{Y_MAX}]')
    print(f'GPUs   : {[f"cuda:{i}" for i in gpu_ids]}')
    print(f'Grid   : {GRID_SIZE}²  dx={dx_ref:.5f}  dy={dy_ref:.5f}  DT_MAX={DT_MAX}  DT_SAFETY={DT_SAFETY}  D={D_DIFF}  '
          f'init_var={INIT_VAR}')
    print(f'Drift  : f1=-0.5*sigma_sq*(x³-x),  f2=-0.5*sigma_sq*y  '
          f'(sigma_sq={SIGMA_SQ})')
    print(f'T_SAVE : {T_SAVE}')
    print(f'Save   : {SAVE_DIR}/')
    print()

    group_chunks = [groups_to_run[i::n_workers] for i in range(n_workers)]
    for i, chunk in enumerate(group_chunks):
        print(f'  cuda:{gpu_ids[i]}  ← groups {chunk}')
    print()

    total_start = time.time()
    mp.set_start_method('spawn', force=True)

    processes = []
    for rank in range(n_workers):
        if not group_chunks[rank]:
            continue
        p = mp.Process(
            target=worker_fn,
            args=(rank, gpu_ids, group_chunks[rank], mu_all, SAVE_DIR),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    elapsed = time.time() - total_start
    print(f'\nAll {len(groups_to_run)} groups done.  Wall time: {elapsed:.1f}s')
    print(f'Results → {SAVE_DIR}/')