"""Cylinder flow rerun campaign: base flows, eigenvalues, spectra and Re 60 fields of Ch. 4.

Every stage takes the mesh as `--geometry` (a `config_files/2D/cylinder/*.toml`) and writes to
`<cases>/<geometry stem>/`. Eigenproblems are solved in the complex build,
so the stages are run in this order (see `scripts/campaign/run_campaign.sh`). `baseflow` and `assemble` run in either
build; the thesis results are computed with every stage in the complex build.

    baseflow  (any)      L_recirc and F_x on a Reynolds sweep  -> baseflow_quantities.csv
    assemble  (any)      base flow, A and M at one Re          -> re<Re>/baseflow, re<Re>/matrices
    eigen     (complex)  eigenpairs near a target at one Re    -> re<Re>/eigenvalues.csv, leading_eigenvalues.csv
    spectrum  (complex)  all least stable eigenvalues at one Re -> re<Re>/spectrum.csv
    tolcheck  (complex)  leading eigenvalue at two tolerances  -> re<Re>/tolerance_check.csv
    fields    (complex)  direct and adjoint modes, wavemaker   -> re<Re>/direct_mode, adjoint_mode, receptivity

Spurious eigenvalues lambda = 1 come from the Dirichlet rows, which hold a unit diagonal in both A and M. They are
flagged in `eigenvalues.csv` (column `spurious`) by the share of the eigenvector norm on these rows, and never chosen as
leading eigenvalue.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import dolfinx.fem as dfem
import numpy as np
import pandas as pd
from mpi4py import MPI
from petsc4py import PETSc
from slepc4py import SLEPc

from config import load_bc_config, load_cylinder_flow_config, load_facet_config
from fem.bcs import BoundaryConditions, define_bcs
from fem.operators import LinearizedNavierStokesAssembler
from fem.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from fem.utils import Scalar, iPETScMatrix
from lib.loggingutils import setup_logging
from meshing.core import Mesher
from meshing.utils import Geometry
from sensitivity import EigenSensitivitySolver, compute_receptivity_from_modes
from solver.baseflow import (
    BaseFlowSolver,
    compute_drag,
    compute_recirculation_length,
    export_function,
    load_function,
)
from solver.eigen import EigenSolver, EigensolverConfig
from solver.utils import PreconditionerType, iSTType

CFG_DIR: Final[Path] = Path("config_files") / "2D" / "cylinder"
CASES_DIR: Final[Path] = Path("cases") / "cylinder"
CYLINDER_MARKER: Final[int] = 5
RAMP_STEPS: Final[int] = 2
EIGEN_TOL: Final[float] = 1e-8
LOOSE_TOL: Final[float] = 1e-3
NUM_EIG: Final[int] = 12
MIN_OMEGA: Final[float] = 0.5
SPURIOUS_SHARE: Final[float] = 0.5
SPECTRUM_SHIFTS: Final[tuple[complex, ...]] = (0.0, 0.25j, 0.5j, 0.75j)
SPECTRUM_NUM_EIG: Final[int] = 20
SPECTRUM_MIN_GROWTH: Final[float] = -0.06
SPECTRUM_MAX_GROWTH: Final[float] = 0.06
SPECTRUM_MAX_OMEGA: Final[float] = 0.85
SAME_EIGENVALUE: Final[float] = 1e-6

_TARGET_RE: Final[tuple[float, ...]] = tuple(float(re) for re in range(40, 91, 5))
_TARGETS: Final[tuple[complex, ...]] = (
    -0.03 + 0.7197388769374216j,
    0.7316769290210628j,
    0.018 + 0.7379601143282424j,
    0.03 + 0.742986662573986j,
    0.05 + 0.744243299635422j,
    0.061 + 0.7461282552275759j,
    0.072 + 0.7461282552275759j,
    0.085 + 0.744557458900781j,
    0.09 + 0.742986662573986j,
    0.1 + 0.7398450699203962j,
    0.115 + 0.7351326809400116j,
)


@dataclass(frozen=True)
class Case:
    """Mesh, spaces and boundary conditions of one cylinder mesh."""

    mesher: Mesher
    spaces: FunctionSpaces
    bcs: BoundaryConditions
    bcs_perturbation: BoundaryConditions
    radius: float


@dataclass(frozen=True)
class Eigenpair:
    """One converged eigenvalue with its diagnostics."""

    index: int
    real: float
    imag: float
    relative_error: float
    dirichlet_share: float
    spurious: bool


@dataclass(frozen=True)
class Disc:
    """Disc around a shift in which the solver has returned every eigenvalue."""

    centre: complex
    radius: float


def default_target(re: float) -> complex:
    """Shift-invert target near the leading eigenvalue, interpolated from the August targets (Re 40 to 90)."""
    real = np.interp(re, _TARGET_RE, [t.real for t in _TARGETS])
    imag = np.interp(re, _TARGET_RE, [t.imag for t in _TARGETS])
    return complex(real, imag)


def mesh_dir(cases: Path, geometry: Path) -> Path:
    """Output folder of one mesh."""
    return cases / geometry.stem


def case_dir(cases: Path, geometry: Path, re: float) -> Path:
    """Output folder of one Reynolds number on one mesh."""
    return mesh_dir(cases, geometry) / f"re{re:g}"


def build_case(geometry: Path) -> Case:
    """Mesh the cylinder, tag its boundaries and define spaces and boundary conditions."""
    cfg = load_cylinder_flow_config(geometry)
    mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, cfg)
    mesher.mark_boundary_facets(load_facet_config(CFG_DIR / "facets.toml"))
    spaces = define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)
    return Case(
        mesher,
        spaces,
        define_bcs(mesher, spaces, load_bc_config(CFG_DIR / "bcs.toml")),
        define_bcs(mesher, spaces, load_bc_config(CFG_DIR / "bcs_perturbation.toml")),
        cfg.cylinder_radius,
    )


def solve_baseflow(
    case: Case, re: float, *, tol: float = 1e-6, max_it: int = 1_000
) -> dfem.Function:
    """Base flow with the settings of the August runs (Stokes initial guess, ramp 1 -> Re in two steps)."""
    solver = BaseFlowSolver(
        case.spaces, re=re, bcs=case.bcs, tags=case.mesher.facet_tags
    )
    return solver.solve(
        ramp=True, steps=RAMP_STEPS, tol=tol, max_it=max_it, show_plot=False
    )


def assemble_operators(
    case: Case, baseflow: dfem.Function, re: float
) -> tuple[iPETScMatrix, iPETScMatrix]:
    """Linearized operator A and mass matrix M with the perturbation boundary conditions."""
    assembler = LinearizedNavierStokesAssembler(
        baseflow,
        case.spaces,
        re,
        bcs=case.bcs_perturbation,
        tags=case.mesher.facet_tags,
    )
    return assembler.assemble_eigensystem()


def export_operators(A: iPETScMatrix, M: iPETScMatrix, folder: Path) -> None:
    """Write A and M as MatrixMarket files."""
    A.export(folder / "matrices" / "A.mtx")
    M.export(folder / "matrices" / "M.mtx")


def load_operators(folder: Path) -> tuple[iPETScMatrix, iPETScMatrix]:
    """Read A and M written by `export_operators`."""
    A = iPETScMatrix.from_path(folder / "matrices" / "A.mtx")
    A.assemble()
    M = iPETScMatrix.from_path(folder / "matrices" / "M.mtx")
    M.assemble()
    return A, M


def dirichlet_rows(M: PETSc.Mat) -> np.ndarray:
    """Rows of M that hold only a unit diagonal, i.e. the Dirichlet rows set by the assembler."""
    indptr, _, values = M.getValuesCSR()
    rows = np.repeat(np.arange(indptr.size - 1), np.diff(indptr))
    count = np.bincount(rows[values != 0], minlength=indptr.size - 1)
    diagonal = M.getDiagonal().getArray()
    return np.flatnonzero((count == 1) & (diagonal == 1))


def solve_eigenpairs(
    A: iPETScMatrix, M: iPETScMatrix, target: complex, tol: float, num_eig: int
) -> list[Eigenpair]:
    """Shift-invert Krylov-Schur around `target`; returns every converged pair with its relative residual."""
    es = EigenSolver(
        A, M, EigensolverConfig(num_eig=num_eig, atol=tol), check_hermitian=False
    )
    es.solver.set_st_type(iSTType.SINVERT)
    es.solver.set_target(target)
    es.solver.set_st_pc_type(PreconditionerType.LU)
    es.solver.solve()

    eps = es.solver.raw
    dirichlet = dirichlet_rows(M.raw)
    vec = A.raw.createVecRight()
    pairs = []
    for i in range(eps.getConverged()):
        value = complex(eps.getEigenvalue(i))
        eps.getEigenvector(i, vec)
        weights = np.abs(vec.getArray()) ** 2
        share = float(weights[dirichlet].sum() / weights.sum())
        pairs.append(
            Eigenpair(
                index=i,
                real=value.real,
                imag=value.imag,
                relative_error=float(eps.computeError(i, SLEPc.EPS.ErrorType.RELATIVE)),
                dirichlet_share=share,
                spurious=share > SPURIOUS_SHARE,
            )
        )
    return pairs


def leading(pairs: list[Eigenpair]) -> Eigenpair:
    """Physical oscillatory eigenvalue with the largest growth rate."""
    candidates = [p for p in pairs if not p.spurious and p.imag > MIN_OMEGA]
    if not candidates:
        raise RuntimeError(f"No physical oscillatory eigenvalue converged: {pairs}")
    return max(candidates, key=_growth)


def searched_disc(shift: complex, pairs: list[Eigenpair]) -> Disc:
    """Disc covered by a shift-invert solve, which returns the eigenvalues nearest to the shift."""
    return Disc(shift, max(abs(complex(p.real, p.imag) - shift) for p in pairs))


def covers_window(discs: list[Disc], num: int = 200) -> bool:
    """Whether the discs cover the spectrum window, checked on a grid."""
    growth, omega = np.meshgrid(
        np.linspace(SPECTRUM_MIN_GROWTH, SPECTRUM_MAX_GROWTH, num),
        np.linspace(0.0, SPECTRUM_MAX_OMEGA, num),
    )
    points = growth + 1j * omega
    covered = np.zeros(points.shape, dtype=bool)
    for disc in discs:
        covered |= np.abs(points - disc.centre) <= disc.radius
    return bool(covered.all())


def merge_window(pairs: list[Eigenpair]) -> list[Eigenpair]:
    """Physical eigenvalues inside the spectrum window with imag >= 0, each kept once, by decreasing growth rate."""
    merged: list[Eigenpair] = []
    for pair in sorted(pairs, key=_growth, reverse=True):
        inside = (
            SPECTRUM_MIN_GROWTH <= pair.real <= SPECTRUM_MAX_GROWTH
            and -SAME_EIGENVALUE <= pair.imag <= SPECTRUM_MAX_OMEGA
        )
        known = any(
            abs(complex(pair.real - other.real, pair.imag - other.imag))
            < SAME_EIGENVALUE
            for other in merged
        )
        if inside and not pair.spurious and not known:
            merged.append(pair)
    return merged


def _growth(pair: Eigenpair) -> float:
    return pair.real


def upsert_row(path: Path, row: dict[str, float], key: str = "re") -> None:
    """Replace or add the row with the same key in a CSV, sorted by key."""
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[old[key] != row[key]], df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(key).to_csv(path, index=False)


def require_build(complex_build: bool) -> None:
    """Raise unless the PETSc scalar type matches the stage."""
    if np.iscomplexobj(np.zeros(1, dtype=Scalar)) != complex_build:
        mode = "complex" if complex_build else "real"
        raise RuntimeError(
            f"Run this stage in the {mode} build: source /usr/local/bin/dolfinx-{mode}-mode"
        )


def _recirculation_length(baseflow: dfem.Function, radius: float) -> float:
    try:
        return compute_recirculation_length(baseflow)
    except RuntimeError:
        return radius


def run_baseflow(args: argparse.Namespace) -> None:
    """Stage `baseflow`: L_recirc (from the cylinder centre, radius if there is no bubble) and F_x per Re."""
    case = build_case(args.geometry)
    path = mesh_dir(args.cases, args.geometry) / "baseflow_quantities.csv"
    for re in args.re:
        baseflow = solve_baseflow(case, re)
        row = {
            "re": re,
            "recirculation_length": _recirculation_length(baseflow, case.radius),
            "drag_x": compute_drag(
                baseflow,
                re=re,
                facet_tags=case.mesher.facet_tags,
                cylinder_marker=CYLINDER_MARKER,
            ),
        }
        upsert_row(path, row)
        print(row, flush=True)


def run_assemble(args: argparse.Namespace) -> None:
    """Stage `assemble`: base flow and operators at one Re."""
    case = build_case(args.geometry)
    folder = case_dir(args.cases, args.geometry, args.re)
    baseflow = solve_baseflow(case, args.re)
    export_function(baseflow, folder / "baseflow")
    export_operators(*assemble_operators(case, baseflow, args.re), folder)


def run_eigen(args: argparse.Namespace) -> None:
    """Stage `eigen`: eigenpairs near the target, and the leading eigenvalue appended to the sweep."""
    require_build(complex_build=True)
    folder = case_dir(args.cases, args.geometry, args.re)
    target = args.target if args.target is not None else default_target(args.re)
    pairs = solve_eigenpairs(*load_operators(folder), target, args.tol, args.num_eig)
    pd.DataFrame([asdict(p) for p in pairs]).to_csv(
        folder / "eigenvalues.csv", index=False
    )
    lead = leading(pairs)
    row = {
        "re": args.re,
        "growth": lead.real,
        "omega": lead.imag,
        "strouhal": lead.imag / math.tau,
        "relative_error": lead.relative_error,
        "tol": args.tol,
        "target_real": target.real,
        "target_imag": target.imag,
    }
    upsert_row(mesh_dir(args.cases, args.geometry) / "leading_eigenvalues.csv", row)
    print(row, flush=True)


def run_spectrum(args: argparse.Namespace) -> None:
    """Stage `spectrum`: every physical eigenvalue in the spectrum window, from solves at several shifts."""
    require_build(complex_build=True)
    case = build_case(args.geometry)
    folder = case_dir(args.cases, args.geometry, args.re)
    baseflow = load_function(folder / "baseflow", case.spaces)
    A, M = assemble_operators(case, baseflow, args.re)
    pairs: list[Eigenpair] = []
    discs: list[Disc] = []
    for shift in SPECTRUM_SHIFTS:
        found = solve_eigenpairs(A, M, shift, args.tol, args.num_eig)
        discs.append(searched_disc(shift, found))
        pairs.extend(found)
    if not covers_window(discs):
        raise RuntimeError(
            f"The window is not fully searched, raise --num-eig: {discs}"
        )
    df = pd.DataFrame([asdict(pair) for pair in merge_window(pairs)])
    df.drop(columns="index").to_csv(folder / "spectrum.csv", index=False)
    print(
        f"Re = {args.re:g}\n{df[['real', 'imag']].to_string(index=False)}", flush=True
    )


def run_tolcheck(args: argparse.Namespace) -> None:
    """Stage `tolcheck`: leading eigenvalue with the loose August tolerance and with the campaign tolerance."""
    require_build(complex_build=True)
    folder = case_dir(args.cases, args.geometry, args.re)
    A, M = load_operators(folder)
    target = args.target if args.target is not None else default_target(args.re)
    rows = []
    for tol in (LOOSE_TOL, args.tol):
        lead = leading(solve_eigenpairs(A, M, target, tol, args.num_eig))
        rows.append({"tol": tol, **asdict(lead)})
    df = pd.DataFrame(rows)
    df["change"] = np.abs(
        (df["real"] + 1j * df["imag"])
        - complex(df["real"].iloc[-1], df["imag"].iloc[-1])
    )
    df.to_csv(folder / "tolerance_check.csv", index=False)
    print(df.to_string(index=False), flush=True)


def run_fields(args: argparse.Namespace) -> None:
    """Stage `fields`: direct and adjoint modes and the wavemaker, computed from complex modes in one process."""
    require_build(complex_build=True)
    case = build_case(args.geometry)
    folder = case_dir(args.cases, args.geometry, args.re)
    A, M = load_operators(folder)
    target = args.target if args.target is not None else default_target(args.re)
    baseflow = load_function(folder / "baseflow", case.spaces)
    solver = EigenSensitivitySolver(
        case.spaces,
        case.bcs,
        baseflow,
        args.re,
        A=A,
        M=M,
        tags=case.mesher.facet_tags,
        target=target,
        tol_direct=args.tol,
        tol_adjoint=args.tol,
        max_modes=args.num_eig,
    )
    sigma, direct = solver.solve_direct_mode(target)
    adjoint = solver.solve_adjoint_mode(sigma, direct)
    receptivity = compute_receptivity_from_modes(direct, adjoint)
    for name, function in (
        ("direct_mode", direct),
        ("adjoint_mode", adjoint),
        ("receptivity", receptivity),
    ):
        export_function(function, folder / name, name=name)
    print(f"Re = {args.re:g}: lambda = {complex(sigma):.6f}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, func, help_text in (
        ("baseflow", run_baseflow, "real build: L_recirc and F_x on a Re sweep"),
        ("assemble", run_assemble, "real build: base flow, A and M at one Re"),
        ("eigen", run_eigen, "complex build: eigenpairs at one Re"),
        ("spectrum", run_spectrum, "complex build: least stable eigenvalues at one Re"),
        ("tolcheck", run_tolcheck, "complex build: tolerance check at one Re"),
        ("fields", run_fields, "complex build: modes and wavemaker at one Re"),
    ):
        stage = stages.add_parser(name, help=help_text)
        stage.set_defaults(func=func)
        stage.add_argument("--geometry", type=Path, default=CFG_DIR / "geometry.toml")
        stage.add_argument("--cases", type=Path, default=CASES_DIR)
        if name == "baseflow":
            stage.add_argument("--re", type=float, nargs="+", required=True)
            continue
        stage.add_argument("--re", type=float, required=True)
        if name == "spectrum":
            stage.add_argument("--tol", type=float, default=EIGEN_TOL)
            stage.add_argument("--num-eig", type=int, default=SPECTRUM_NUM_EIG)
            continue
        if name != "assemble":
            stage.add_argument("--target", type=complex)
            stage.add_argument("--tol", type=float, default=EIGEN_TOL)
            stage.add_argument("--num-eig", type=int, default=NUM_EIG)
    return parser


def main() -> None:
    """Run one stage."""
    args = _parser().parse_args()
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError(
            "Run serially: MatrixMarket export and function export are serial."
        )
    setup_logging(verbose=False)
    args.func(args)


if __name__ == "__main__":
    main()
