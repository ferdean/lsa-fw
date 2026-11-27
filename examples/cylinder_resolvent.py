"""Cylinder-wake resolvent analysis — Section 4.1.4 reference script.

Reproduces the resolvent amplification curve for the cylinder wake at
Re = 60 (subcritical, just below the Hopf bifurcation at Re ≈ 47).  The
leading gain σ₁(ω) should peak near the wake oscillation frequency
(St ≈ 0.118 → ω ≈ 0.74).  Optimal forcings localise upstream of the
cylinder; optimal responses localise in the downstream wake (cf. Sipp &
Lebedev 2007; Marquet et al. 2008).

Usage
-----
Run in serial::

    python examples/cylinder_resolvent.py --re 60 --n-omega 50

Or in parallel (factorization via MUMPS)::

    mpirun -n 4 python examples/cylinder_resolvent.py --re 60

The script requires a **complex** PETSc build::

    ./switch_build.sh complex

Outputs are written to ``out/resolvent/`` by default.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Final

from FEM.utils import iPETScMatrix
import dolfinx.io as dio
import numpy as np
from mpi4py import MPI

from config import load_bc_config, load_cylinder_flow_config, load_facet_config
from FEM.bcs import define_bcs
from FEM.operators import LinearizedNavierStokesAssembler
from FEM.spaces import FunctionSpaceType, define_spaces
from lib.loggingutils import log_global, setup_logging
from Meshing.core import Mesher
from Meshing.geometries import Geometry
from Solver.baseflow import BaseFlowSolver
from Solver.resolvent import ResolventConfig, ResolventSolver
from Solver.resolvent_plot import peak_frequency, plot_amplification_curve

logger = logging.getLogger(__name__)

_CONFIG_DIR = Path(__file__).parent.parent / "config_files" / "2D" / "cylinder"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--re", type=float, default=60.0, help="Reynolds number")
    p.add_argument(
        "--omega-min", type=float, default=-2.0, help="Minimum angular frequency"
    )
    p.add_argument(
        "--omega-max", type=float, default=2.0, help="Maximum angular frequency"
    )
    p.add_argument("--n-omega", type=int, default=50, help="Number of frequency points")
    p.add_argument("--num-svd", type=int, default=3, help="Singular triplets per freq.")
    p.add_argument("--ncv", type=int, default=30, help="SVD Krylov subspace dimension")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("out/resolvent"),
        help="Output directory",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


_SAVE_DIR: Final[Path] = Path("cases") / "cylinder" / "reynolds_60.0" / "matrices"


def main() -> None:

    setup_logging(verbose=True)

    args = _parse_args()

    A = iPETScMatrix.from_path(_SAVE_DIR / "A.mtx")
    M = iPETScMatrix.from_path(_SAVE_DIR / "M.mtx")
    A.assemble()
    M.assemble()

    # -------------------------------------------------------- resolvent sweep
    omega_grid = tuple(np.linspace(0.0, 1.88, 50))

    cfg = ResolventConfig(
        num_svd=args.num_svd,
        omega_grid=omega_grid,
        atol=1e-8,
        max_it=300,
        ncv=args.ncv,
    )

    log_global(
        logger,
        logging.INFO,
        "Starting resolvent sweep: ω ∈ [%.2f, %.2f] × %d points ...",
        args.omega_min,
        args.omega_max,
        args.n_omega,
    )
    res_solver = ResolventSolver(A, M, cfg)
    results = res_solver.solve()

    # ------------------------------------------------------- amplification plot
    omega_peak, sigma_peak = peak_frequency(results)
    log_global(
        logger,
        logging.INFO,
        "Peak gain σ₁ = %.4e at ω = %.4f",
        sigma_peak,
        omega_peak,
    )

    plot_amplification_curve(
        results,
        output=args.out / "amplification_curve.png",
        num_curves=args.num_svd,
        show=False,
    )

    plot_amplification_curve(
        results,
        output=args.out / "amplification_curve.pdf",
        num_curves=args.num_svd,
        show=False,
    )

    # Save gain matrix
    gains_arr = np.full((len(results), args.num_svd), float("nan"))
    for i, r in enumerate(results):
        gains_arr[i, : len(r.gains)] = r.gains
    np.save(args.out / "gains.npy", gains_arr)
    np.save(
        args.out / "omega_grid.npy",
        np.array([r.omega for r in results]),
    )

    # ------------------------------------------- save peak modes as XDMF
    # Identify the result closest to the peak frequency.
    peak_idx = int(np.argmin([abs(r.omega - omega_peak) for r in results]))
    peak_result = results[peak_idx]

    for label, vec_list in (
        ("forcing", peak_result.forcings),
        ("response", peak_result.responses),
    ):
        if not vec_list:
            continue
        leading = vec_list[0]
        # fn = spaces.velocity_space.element  # use velocity sub-space for context
        # Export as raw PETSc binary — can be visualised after projecting back
        # onto the FEM function space with dolfinx.
        leading.real.export(args.out / f"peak_{label}_real.dat")

    log_global(logger, logging.INFO, "All outputs written to %s", args.out)


if __name__ == "__main__":
    main()
