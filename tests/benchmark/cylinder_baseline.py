"""Cylinder flow baseline.

Recompute mesh sizes, base-flow quantities and leading eigenvalues of the 2D cylinder case with the settings of the
scripts in `.examples/`, and compare them with the values behind the thesis draft of 2026-08-20, stored in
`cylinder_reference.json`. Results are written after every step to `out/baseline/cylinder_baseline.json`.

As in the August workflow, the operators are assembled in the real build and exported as MatrixMarket files, and the
eigenvalue problems are solved in the complex build. Run serially from the repository root, first `assemble` in the
real build, then `eigen` in the complex build.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import dolfinx
import dolfinx.fem as dfem
import gmsh
import numpy as np
import scipy
from mpi4py import MPI
from petsc4py import PETSc
from scipy.io import mminfo
from slepc4py import SLEPc

from config import load_bc_config, load_cylinder_flow_config, load_facet_config
from FEM.bcs import BoundaryConditions, define_bcs
from FEM.operators import LinearizedNavierStokesAssembler
from FEM.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from FEM.utils import Scalar, iPETScMatrix
from Meshing.adapt import adapt_mesh
from Meshing.core import Mesher
from Meshing.utils import Geometry
from Solver.baseflow import BaseFlowSolver, compute_drag, compute_recirculation_length
from Solver.eigen import EigenSolver, EigensolverConfig
from Solver.utils import PreconditionerType, iSTType
from lib.loggingutils import setup_logging

_CFG_DIR: Final[Path] = Path("config_files") / "2D" / "cylinder"
_AUGUST_CASES_DIR: Final[Path] = Path("cases") / "cylinder"
_REFERENCE_PATH: Final[Path] = Path(__file__).with_name("cylinder_reference.json")
_OUTPUT_DIR: Final[Path] = Path("out") / "baseline"
_REPORT_PATH: Final[Path] = _OUTPUT_DIR / "cylinder_baseline.json"
_MATRIX_DIR: Final[Path] = _OUTPUT_DIR / "matrices"

_MESHES: Final[dict[str, str]] = {
    "geometry": "geometry.toml",
    "geometry_fine": "geometry_fine.toml",
}
_CYLINDER_MARKER: Final[int] = 5
_RAMP_STEPS: Final[int] = 2

_BASEFLOW_RE: Final[tuple[int, ...]] = (10, 20, 30, 40, 50, 60, 80)
_EIGEN_TARGETS: Final[dict[int, complex]] = {
    40: -0.03 + 0.7197388769374216j,
    47: 0.7316769290210628j,
    60: 0.05 + 0.744243299635422j,
}
_EIGEN_CONFIG: Final[EigensolverConfig] = EigensolverConfig(num_eig=5, atol=1e-3)
_MIN_FREQUENCY: Final[float] = 0.5

_ADAPT_RE: Final[int] = 60
_ADAPT_MIN_SIZE: Final[float] = 0.05
_ADAPT_MAX_SIZE: Final[float] = 0.75

_RTOL_BASEFLOW: Final[float] = 1e-6
_ATOL_EIGENVALUE: Final[float] = 1e-4


@dataclass(frozen=True)
class Case:
    """Mesh, spaces and boundary conditions of one cylinder configuration."""

    mesher: Mesher
    spaces: FunctionSpaces
    bcs: BoundaryConditions
    bcs_perturbation: BoundaryConditions


@dataclass(frozen=True)
class Comparison:
    """One recomputed quantity against its reference value."""

    quantity: str
    reference: float | str
    value: float | str
    difference: float
    tolerance: float

    @property
    def status(self) -> str:
        """Return whether the value reproduces the reference."""
        return "same" if self.difference <= self.tolerance else "DIFFERENT"


@dataclass
class Report:
    """Collects results and comparisons and writes them to disk."""

    path: Path
    results: dict[str, Any] = field(default_factory=dict)
    comparisons: list[Comparison] = field(default_factory=list)

    def set(self, section: str, key: str, value: Any) -> None:
        """Store a result and save the report."""
        self.results.setdefault(section, {})[key] = value
        self.save()

    def add(self, comparisons: list[Comparison]) -> None:
        """Store comparisons and save the report."""
        self.comparisons.extend(comparisons)
        self.save()

    @contextlib.contextmanager
    def timer(self, label: str) -> Iterator[None]:
        """Record the wall time of a step in seconds."""
        start = time.perf_counter()
        yield
        self.set("timing_s", label, round(time.perf_counter() - start, 1))

    @classmethod
    def load(cls, path: Path) -> Report:
        """Read a report written by an earlier stage."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        comparisons = [
            Comparison(**{key: value for key, value in c.items() if key != "status"})
            for c in payload["comparisons"]
        ]
        return cls(path, payload["results"], comparisons)

    def save(self) -> None:
        """Write results and comparisons as JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        comparisons = [asdict(c) | {"status": c.status} for c in self.comparisons]
        payload = {"results": self.results, "comparisons": comparisons}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def print_table(self) -> None:
        """Print all comparisons."""
        print(
            f"\n{'Quantity':<48} {'Reference':>22} {'Value':>22} {'Difference':>11}  Status"
        )
        for c in self.comparisons:
            print(
                f"{c.quantity:<48} {_format(c.reference):>22} {_format(c.value):>22} "
                f"{c.difference:>11.3e}  {c.status}"
            )


def _format(value: float | str) -> str:
    return value if isinstance(value, str) else f"{value:.10g}"


def _format_complex(value: complex) -> str:
    return f"{value.real:.6f}{value.imag:+.6f}j"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    ).stdout.strip()


def _environment() -> dict[str, str]:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "status": _git("status", "--porcelain"),
        "base_image": Path("Dockerfile").read_text(encoding="utf-8").splitlines()[0],
        "python": sys.version.split()[0],
        "dolfinx": dolfinx.__version__,
        "petsc": ".".join(str(v) for v in PETSc.Sys.getVersion()),
        "slepc": ".".join(str(v) for v in SLEPc.Sys.getVersion()),
        "petsc_scalar": np.dtype(PETSc.ScalarType).name,
        "petsc_arch": os.environ.get("PETSC_ARCH", ""),
        "gmsh": gmsh.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _august_matrix_shapes(cases_dir: Path) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for path in sorted(cases_dir.glob("*/matrices/A.mtx")):
        rows, cols, entries, *_ = mminfo(path)
        shapes[path.parent.parent.name] = [rows, cols, entries]
    return shapes


def _build_case(geometry_file: str) -> Case:
    mesher = Mesher.from_geometry(
        Geometry.CYLINDER_FLOW, load_cylinder_flow_config(_CFG_DIR / geometry_file)
    )
    mesher.mark_boundary_facets(load_facet_config(_CFG_DIR / "facets.toml"))
    spaces = define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)
    bcs = define_bcs(mesher, spaces, load_bc_config(_CFG_DIR / "bcs.toml"))
    bcs_perturbation = define_bcs(
        mesher, spaces, load_bc_config(_CFG_DIR / "bcs_perturbation.toml")
    )
    return Case(mesher, spaces, bcs, bcs_perturbation)


def _mesh_summary(mesher: Mesher, spaces: FunctionSpaces) -> dict[str, int]:
    tdim = mesher.mesh.topology.dim
    _, velocity_dofs = spaces.velocity_dofs
    _, pressure_dofs = spaces.pressure_dofs
    return {
        "elements": mesher.mesh.topology.index_map(tdim).size_global,
        "vertices": mesher.mesh.geometry.x.shape[0],
        "velocity_dofs": velocity_dofs,
        "pressure_dofs": pressure_dofs,
        "total_dofs": velocity_dofs + pressure_dofs,
    }


def _adapted_mesh_summary(case: Case, baseflow: dfem.Function) -> dict[str, int]:
    with contextlib.chdir(_OUTPUT_DIR):
        adapted = adapt_mesh(
            case.mesher, baseflow, min_size=_ADAPT_MIN_SIZE, max_size=_ADAPT_MAX_SIZE
        )
    return _mesh_summary(
        adapted, define_spaces(adapted.mesh, FunctionSpaceType.TAYLOR_HOOD)
    )


def _solve_baseflow(case: Case, re: int) -> dfem.Function:
    solver = BaseFlowSolver(
        case.spaces, re=re, bcs=case.bcs, tags=case.mesher.facet_tags
    )
    return solver.solve(ramp=True, steps=_RAMP_STEPS, show_plot=False)


def _baseflow_quantities(
    case: Case, baseflow: dfem.Function, re: int
) -> dict[str, float]:
    return {
        "recirculation_length": compute_recirculation_length(baseflow),
        "drag_x": compute_drag(
            baseflow,
            re=re,
            facet_tags=case.mesher.facet_tags,
            cylinder_marker=_CYLINDER_MARKER,
        ),
    }


def _matrix_dir(mesh_name: str, re: int) -> Path:
    return _MATRIX_DIR / f"{mesh_name}_re{re}"


def _export_operators(
    case: Case, baseflow: dfem.Function, re: int, mesh_name: str
) -> None:
    assembler = LinearizedNavierStokesAssembler(
        baseflow,
        case.spaces,
        re,
        bcs=case.bcs_perturbation,
        tags=case.mesher.facet_tags,
    )
    A, M = assembler.assemble_eigensystem()
    A.export(_matrix_dir(mesh_name, re) / "A.mtx")
    M.export(_matrix_dir(mesh_name, re) / "M.mtx")


def _leading_eigenvalue(mesh_name: str, re: int) -> complex:
    A = iPETScMatrix.from_path(_matrix_dir(mesh_name, re) / "A.mtx")
    A.assemble()
    M = iPETScMatrix.from_path(_matrix_dir(mesh_name, re) / "M.mtx")
    M.assemble()
    es = EigenSolver(A, M, cfg=_EIGEN_CONFIG, check_hermitian=False)
    es.solver.set_st_type(iSTType.SINVERT)
    es.solver.set_target(_EIGEN_TARGETS[re])
    es.solver.set_st_pc_type(PreconditionerType.LU)
    es.solver.solve()
    eigenvalues = [
        complex(es.solver.get_eigenvalue(i))
        for i in range(es.solver.get_num_converged())
    ]
    oscillatory = [ev for ev in eigenvalues if ev.imag > _MIN_FREQUENCY]
    if not oscillatory:
        raise RuntimeError(
            f"No oscillatory eigenvalue converged at Re = {re}: {eigenvalues}"
        )
    return max(oscillatory, key=_real_part)


def _real_part(value: complex) -> float:
    return value.real


def _compare_counts(
    label: str, reference: dict[str, int], value: dict[str, int]
) -> list[Comparison]:
    return [
        Comparison(
            f"{label} {key}",
            float(ref),
            float(value[key]),
            float(abs(value[key] - ref)),
            0.0,
        )
        for key, ref in reference.items()
    ]


def _compare_baseflow(
    re: int, reference: dict[str, float], value: dict[str, float]
) -> list[Comparison]:
    return [
        Comparison(
            f"baseflow Re {re} {key}",
            ref,
            value[key],
            abs(value[key] - ref) / abs(ref),
            _RTOL_BASEFLOW,
        )
        for key, ref in reference.items()
    ]


def _compare_eigenvalue(
    label: str, reference: list[float], value: complex
) -> Comparison:
    ref = complex(*reference)
    return Comparison(
        label,
        _format_complex(ref),
        _format_complex(value),
        abs(value - ref),
        _ATOL_EIGENVALUE,
    )


def _run_coarse(case: Case, reference: dict[str, Any], report: Report) -> None:
    for re in sorted(set(_BASEFLOW_RE) | set(_EIGEN_TARGETS)):
        with report.timer(f"geometry baseflow Re {re}"):
            baseflow = _solve_baseflow(case, re)
        if re in _BASEFLOW_RE:
            quantities = _baseflow_quantities(case, baseflow, re)
            report.set("baseflow_geometry", str(re), quantities)
            report.add(
                _compare_baseflow(re, reference["baseflow"][str(re)], quantities)
            )
        if re in _EIGEN_TARGETS:
            with report.timer(f"geometry operators Re {re}"):
                _export_operators(case, baseflow, re, "geometry")


def _run_fine(case: Case, reference: dict[str, Any], report: Report) -> None:
    for re in sorted(_EIGEN_TARGETS):
        with report.timer(f"geometry_fine baseflow Re {re}"):
            baseflow = _solve_baseflow(case, re)
        with report.timer(f"geometry_fine operators Re {re}"):
            _export_operators(case, baseflow, re, "geometry_fine")
        if re == _ADAPT_RE:
            with report.timer("adapted mesh"):
                summary = _adapted_mesh_summary(case, baseflow)
            report.set("mesh", "adapted", summary)
            report.add(
                _compare_counts("mesh adapted", reference["mesh"]["adapted"], summary)
            )


def _assemble(reference: dict[str, Any]) -> None:
    if Scalar is not np.float64:
        raise RuntimeError(
            "Run 'assemble' in the real build: source /usr/local/bin/dolfinx-real-mode"
        )
    report = Report(_REPORT_PATH)
    report.set("environment", "assemble", _environment())
    report.set(
        "august_matrices",
        "A_rows_cols_entries",
        _august_matrix_shapes(_AUGUST_CASES_DIR),
    )

    cases = {
        name: _build_case(geometry_file) for name, geometry_file in _MESHES.items()
    }
    for name, case in cases.items():
        report.set("mesh", name, _mesh_summary(case.mesher, case.spaces))
    fine_summary = report.results["mesh"]["geometry_fine"]
    report.add(
        _compare_counts(
            "mesh geometry_fine", reference["mesh"]["geometry_fine"], fine_summary
        )
    )

    _run_coarse(cases["geometry"], reference, report)
    _run_fine(cases["geometry_fine"], reference, report)
    report.print_table()


def _eigen(reference: dict[str, Any]) -> None:
    if Scalar is np.float64:
        raise RuntimeError(
            "Run 'eigen' in the complex build: source /usr/local/bin/dolfinx-complex-mode"
        )
    report = Report.load(_REPORT_PATH)
    report.set("environment", "eigen", _environment())
    for mesh_name in _MESHES:
        for re in sorted(_EIGEN_TARGETS):
            with report.timer(f"{mesh_name} eigenvalue Re {re}"):
                eigenvalue = _leading_eigenvalue(mesh_name, re)
            report.set(
                f"eigenvalue_{mesh_name}", str(re), [eigenvalue.real, eigenvalue.imag]
            )
            label = f"eigenvalue Re {re} ({mesh_name})"
            report.add(
                [
                    _compare_eigenvalue(
                        label, reference["eigenvalue"][mesh_name][str(re)], eigenvalue
                    )
                ]
            )
    report.print_table()


def main() -> None:
    """Run one stage of the baseline and print the comparison table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("assemble", "eigen"))
    args = parser.parse_args()
    if MPI.COMM_WORLD.size != 1:
        raise RuntimeError("Run serially.")

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_logging(verbose=False, output_path=_OUTPUT_DIR / "logs")
    reference = json.loads(_REFERENCE_PATH.read_text(encoding="utf-8"))
    if args.stage == "assemble":
        _assemble(reference)
    else:
        _eigen(reference)


if __name__ == "__main__":
    main()
