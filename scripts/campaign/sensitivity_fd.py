"""Adjoint eigenvalue sensitivity d lambda / d Re against central finite differences (A4).

For one Reynolds number Re_0 and step h, the leading eigenvalue is computed at Re_0 + k h, k = -2..2. The central
differences with steps h and 2 h and their Richardson extrapolation (4 D_h - D_2h) / 3 are compared with
`EigenSensitivitySolver` at Re_0. The base-flow derivative dU/dRe of the solver is checked in the same way against
(U(Re_0 + h) - U(Re_0 - h)) / (2 h). Run from the repository root:

    assemble (either build)   python3 -m scripts.campaign.sensitivity_fd assemble --re 47
    evaluate (complex build)  python3 -m scripts.campaign.sensitivity_fd evaluate --re 47

Results are appended to `<cases>/<geometry stem>/sensitivity/fd_vs_adjoint.csv`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Final

import dolfinx.fem as dfem
from mpi4py import MPI
from ufl import dx, inner

from lib.loggingutils import setup_logging
from Sensitivity import EigenSensitivitySolver
from Solver.baseflow import export_function, load_function

from scripts.campaign.cylinder import (
    CASES_DIR,
    CFG_DIR,
    Case,
    assemble_operators,
    build_case,
    default_target,
    export_operators,
    leading,
    load_operators,
    mesh_dir,
    require_build,
    solve_baseflow,
    solve_eigenpairs,
    upsert_row,
)

OFFSETS: Final[tuple[int, ...]] = (-2, -1, 0, 1, 2)
STEP: Final[float] = 0.5
BASEFLOW_TOL: Final[float] = 1e-10
BASEFLOW_MAX_IT: Final[int] = 50
EIGEN_TOL: Final[float] = 1e-10
NUM_EIG: Final[int] = 12


def _folder(args: argparse.Namespace, offset: int) -> Path:
    re = args.re + offset * args.step
    return (
        mesh_dir(args.cases, args.geometry)
        / "sensitivity"
        / f"re{args.re:g}"
        / f"re{re:g}"
    )


def central_differences(
    values: dict[int, complex], step: float
) -> tuple[complex, complex, complex]:
    """Central differences with steps h and 2 h and their Richardson extrapolation."""
    d_h = (values[1] - values[-1]) / (2 * step)
    d_2h = (values[2] - values[-2]) / (4 * step)
    return d_h, d_2h, (4 * d_h - d_2h) / 3


def _velocity_norm(function: dfem.Function) -> float:
    u = function.sub(0)
    return math.sqrt(abs(dfem.assemble_scalar(dfem.form(inner(u, u) * dx))))


def _baseflow_error(
    case: Case, args: argparse.Namespace, adjoint_derivative: dfem.Function
) -> float:
    plus = load_function(_folder(args, 1) / "baseflow", case.spaces)
    minus = load_function(_folder(args, -1) / "baseflow", case.spaces)
    finite = dfem.Function(case.spaces.mixed)
    finite.x.array[:] = (plus.x.array - minus.x.array) / (2 * args.step)
    error = dfem.Function(case.spaces.mixed)
    error.x.array[:] = adjoint_derivative.x.array - finite.x.array
    return _velocity_norm(error) / _velocity_norm(finite)


def run_assemble(args: argparse.Namespace) -> None:
    """Stage `assemble`: base flows and operators at Re_0 + k h (either build)."""
    case = build_case(args.geometry)
    for offset in OFFSETS:
        re = args.re + offset * args.step
        folder = _folder(args, offset)
        baseflow = solve_baseflow(case, re, tol=BASEFLOW_TOL, max_it=BASEFLOW_MAX_IT)
        export_function(baseflow, folder / "baseflow")
        export_operators(*assemble_operators(case, baseflow, re), folder)


def run_evaluate(args: argparse.Namespace) -> None:
    """Stage `evaluate`: finite differences and adjoint sensitivity at Re_0 (complex build)."""
    require_build(complex_build=True)
    case = build_case(args.geometry)
    target = default_target(args.re)
    eigenvalues = {}
    for offset in OFFSETS:
        lead = leading(
            solve_eigenpairs(
                *load_operators(_folder(args, offset)), target, EIGEN_TOL, NUM_EIG
            )
        )
        eigenvalues[offset] = complex(lead.real, lead.imag)
    d_h, d_2h, richardson = central_differences(eigenvalues, args.step)

    A, M = load_operators(_folder(args, 0))
    solver = EigenSensitivitySolver(
        case.spaces,
        case.bcs,
        load_function(_folder(args, 0) / "baseflow", case.spaces),
        args.re,
        A=A,
        M=M,
        tags=case.mesher.facet_tags,
        target=eigenvalues[0],
        tol_direct=EIGEN_TOL,
        tol_adjoint=EIGEN_TOL,
        max_modes=NUM_EIG,
    )
    sigma, _ = solver.solve_direct_mode(eigenvalues[0])
    solver.solve_adjoint_mode()
    baseflow_derivative = solver.compute_baseflow_sensitivity()
    adjoint = complex(solver.evaluate_sensitivity())

    row = {
        "re": args.re,
        "step": args.step,
        "lambda_real": eigenvalues[0].real,
        "lambda_imag": eigenvalues[0].imag,
        "direct_mode_change": abs(complex(sigma) - eigenvalues[0]),
        "fd_h_real": d_h.real,
        "fd_h_imag": d_h.imag,
        "fd_2h_real": d_2h.real,
        "fd_2h_imag": d_2h.imag,
        "richardson_real": richardson.real,
        "richardson_imag": richardson.imag,
        "adjoint_real": adjoint.real,
        "adjoint_imag": adjoint.imag,
        "relative_error": abs(adjoint - richardson) / abs(richardson),
        "fd_step_change": abs(d_h - d_2h) / abs(richardson),
        "baseflow_relative_error": _baseflow_error(case, args, baseflow_derivative),
    }
    upsert_row(
        mesh_dir(args.cases, args.geometry) / "sensitivity" / "fd_vs_adjoint.csv", row
    )
    print(row, flush=True)


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("assemble", "evaluate"))
    parser.add_argument("--re", type=float, required=True)
    parser.add_argument("--step", type=float, default=STEP)
    parser.add_argument("--geometry", type=Path, default=CFG_DIR / "geometry.toml")
    parser.add_argument("--cases", type=Path, default=CASES_DIR)
    args = parser.parse_args()
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run serially.")
    setup_logging(verbose=False)
    {"assemble": run_assemble, "evaluate": run_evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
