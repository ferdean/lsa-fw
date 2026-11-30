# LSA-FW Resolvent Solver

> [Back to Solver Index](solver.md)

---

## Introduction

The resolvent solver computes how strongly the linearized flow amplifies harmonic forcing.
For each real angular frequency $\omega$ of a user-defined grid, it returns the leading gains $\sigma_1 \ge \sigma_2 \ge \dots$, the optimal forcings and the optimal responses.
It works on the same operators $\mathbf{L}$ and $\mathbf{M}$ that the `LinearizedNavierStokesAssembler` produces for the eigenvalue problem, and it requires the complex PETSc build.

## Problem Statement

The forced semi-discrete system is

$$
\mathbf{M} \frac{d\mathbf{q}}{dt} = \mathbf{L} \mathbf{q} + \mathbf{P} \mathbf{Q} \mathbf{f},
$$

where $\mathbf{q}$ holds all velocity and pressure degrees of freedom.
The forcing $\mathbf{f}$ and the response $\mathbf{u} = \mathbf{P}^T \mathbf{q}$ are velocity fields on the degrees of freedom that are not fixed by Dirichlet conditions.
$\mathbf{P}$ extends them by zero to the full state, and $\mathbf{Q}$ is the velocity mass matrix on these degrees of freedom, so that $\mathbf{f}^H \mathbf{Q} \mathbf{f}$ is the discrete kinetic energy.

For $\mathbf{q} = \hat{\mathbf{q}} e^{i\omega t}$ the resolvent is

$$
\mathbf{R}(\omega) = \mathbf{P}^T \mathbf{T}^{-1} \mathbf{P} \mathbf{Q},
\qquad
\mathbf{T} = i\omega \mathbf{M} - \mathbf{L},
$$

and the gains are measured in the energy norm on both sides,

$$
\sigma_1(\omega) = \max_{\mathbf{f} \neq 0} \frac{\lVert \mathbf{R} \mathbf{f} \rVert_{\mathbf{Q}}}{\lVert \mathbf{f} \rVert_{\mathbf{Q}}}.
$$

The squared gains are the leading eigenvalues of the generalized Hermitian eigenvalue problem

$$
\mathbf{R}^H \mathbf{Q} \mathbf{R} \mathbf{f} = \sigma^2 \mathbf{Q} \mathbf{f},
$$

whose eigenvectors are the optimal forcings. The optimal responses are $\mathbf{R} \mathbf{f} / \sigma$.
This is the formulation of Garnaud et al. (2013), J. Fluid Mech. 716, 189-202, Eq. (4.13), with forcing and response restricted to the velocity.

The degrees of freedom of $\mathbf{f}$ are found from the rows of $\mathbf{M}$: pressure rows are empty, and Dirichlet rows only hold the unit diagonal entry that the assembler sets.

## Algorithm

1. Extract $\mathbf{Q}$ from $\mathbf{M}$ once.
2. For each $\omega$, assemble $\mathbf{T} = i\omega \mathbf{M} - \mathbf{L}$ and factorize it with a direct solver (MUMPS, or SuperLU_DIST if MUMPS is not available).
3. Apply $\mathbf{R}^H \mathbf{Q} \mathbf{R}$ through a PETSc shell matrix: one solve with $\mathbf{T}$, one with $\mathbf{T}^H$ (a transpose solve on the conjugated vector) and three products with $\mathbf{Q}$.
4. Solve the generalized Hermitian problem with SLEPc (Krylov-Schur, `LARGEST_MAGNITUDE`). The spectral transformation factorizes $\mathbf{Q}$ on the first frequency and reuses the factorization for the whole sweep.
5. Normalize each forcing to unit energy, compute the response and free the factorization of $\mathbf{T}$.

## API reference

```python
@dataclass(frozen=True)
class ResolventConfig:
    num_svd: int = 3
    omega_grid: tuple[float, ...] = ()
    atol: float = 1e-6
    max_it: int = 200
    ncv: int = 30


ResolventSolver(L: iPETScMatrix, M: iPETScMatrix, cfg: ResolventConfig | None = None)
ResolventSolver.solve() -> list[ResolventResult]
```

Each `ResolventResult` holds `omega`, the `gains` array and the lists `forcings` and `responses`.
Forcings and responses are vectors of the full velocity-pressure state with unit energy norm and zero pressure and Dirichlet entries, so they can be loaded into a mixed `dolfinx.fem.Function` directly.

`export_results(results, folder, all_modes=False)` writes `gains.csv` (columns `omega`, `sigma_1`, `sigma_2`, ...) and the leading forcing and response at the frequency of the largest gain as PETSc binaries `forcing_wXXXX_sv0.dat` and `response_wXXXX_sv0.dat`, where `XXXX` is the frequency index.
With `all_modes=True` every triplet at every frequency is written.

## Usage examples

### Python

```python
from pathlib import Path

import numpy as np

from FEM.utils import iPETScMatrix
from Solver.resolvent import ResolventConfig, ResolventSolver, export_results

L = iPETScMatrix.from_path("matrices/A.mtx")
M = iPETScMatrix.from_path("matrices/M.mtx")

cfg = ResolventConfig(num_svd=3, omega_grid=tuple(np.linspace(0.1, 2.0, 50).tolist()))
results = ResolventSolver(L, M, cfg).solve()
export_results(results, Path("resolvent"))
```

### CLI

```bash
python -m Solver resolvent \
    --operator matrices/A.mtx --mass matrices/M.mtx \
    --omega-min 0.1 --omega-max 2.0 --n-omega 50 \
    --num-svd 3 --export resolvent
```

The frequencies are equally spaced between `--omega-min` and `--omega-max`.
The figures are made with `python3 -m scripts.figures.plotresolvent resolvent <geometry.toml>`.
