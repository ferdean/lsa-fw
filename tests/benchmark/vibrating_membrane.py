"""Vibrating membrane benchmark.

Solve the vibrating membrane (Dirichlet eigenvalue problem for the Laplacian on a rectangle) using the finite
element method, and validate it against the analytical solution. The convergence study runs P1 and P2 elements on a
sequence of meshes and checks the eigenvalue error rate O(h^(2p)).

This script reuses meshing, boundary condition, and solver components from LSA-FW as-is.
Because LSA-FW is tailored for Navier-Stokes, some helper functions add minimal adaptation (e.g., defining a scalar
H1 space) to apply the framework to the benchmark. Run from the repository root:

    PYTHONPATH=$PWD python3 tests/benchmark/vibrating_membrane.py

Outputs: `out/membrane/convergence.{csv,tex}` and `out/figures/membrane_convergence.{pdf,png}`.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Sequence, cast

import dolfinx.fem as dfem
import dolfinx.mesh as dmesh
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from basix.ufl import element
from dolfinx.fem.petsc import assemble_matrix
from ufl import TestFunction, TrialFunction

from config import load_bc_config, load_facet_config, BoundaryConditionsConfig
from fem.bcs import (
    BoundaryConditionType,
    _wrap_constant_vector,  # HACK: no private methods should be used
)
from fem.operators import VariationalForms
from fem.spaces import iElementFamily
from fem.utils import iComplexPETScVector, iPETScMatrix
from meshing.core import Mesher
from meshing.utils import Shape, iCellType
from solver.eigen import EigenSolver, EigensolverConfig, iEpsProblemType
from solver.utils import PreconditionerType, iSTType
from scripts.figures.style import style_axis

_A: Final[float] = 2.0
_B: Final[float] = 4.0
_NUM_EIG: Final[int] = 15
_EXTRA_EIG: Final[int] = 6
_TOL: Final[float] = 1e-12
_DIRICHLET_SHARE: Final[float] = 0.5
_DEGREES: Final[tuple[int, ...]] = (1, 2)
_DIVISIONS: Final[tuple[int, ...]] = (8, 16, 32, 64, 128)
_TABLE_CASE: Final[tuple[int, int]] = (2, 32)
_CONFIG_DIR: Final[Path] = Path(__file__).parent / "vibrating_membrane"
_OUTPUT_DIR: Final[Path] = Path("out") / "membrane"
_FIGURE_DIR: Final[Path] = Path("out") / "figures"


@dataclass(frozen=True)
class ConvergenceRow:
    """Eigenvalue errors of one element degree on one mesh."""

    degree: int
    divisions: int
    h: float
    dofs: int
    mean_relative_error: float
    max_relative_error: float
    observed_order: float


def get_mesher(nxy: tuple[int, int]) -> Mesher:
    """Generate a rectangular mesh with LSA-FW Mesher and apply boundary tags."""
    mesher = Mesher(
        shape=Shape.BOX,
        n=nxy,
        cell_type=iCellType.TRIANGLE,
        domain=((0.0, 0.0), (_A, _B)),
    )
    mesher.generate()
    mesher.mark_boundary_facets(load_facet_config(_CONFIG_DIR / "mesh_tags.toml"))
    return mesher


def get_function_space(mesh: dmesh.Mesh, degree: int) -> dfem.FunctionSpace:
    """Create the scalar Lagrange space of the given degree for the membrane benchmark."""
    basix_el = element(
        family=iElementFamily.LAGRANGE.to_dolfinx(),
        cell=iCellType.TRIANGLE.to_basix(),
        degree=degree,
        shape=(),
    )
    return dfem.functionspace(mesh, basix_el)


def define_velocity_bcs(
    mesh: dmesh.Mesh,
    V: dfem.FunctionSpace,
    tags: dmesh.MeshTags,
    configs: Sequence[BoundaryConditionsConfig],
) -> list[dfem.DirichletBC]:
    """Assemble homogeneous Dirichlet BCs on V for the vibrating membrane, using the LSA-FW BC configuration."""
    dim = mesh.topology.dim
    bcs: list[dfem.DirichletBC] = []
    for cfg in configs:
        if cfg.type == BoundaryConditionType.DIRICHLET_VELOCITY.value:
            fn = dfem.Function(V)
            fn.interpolate(
                cfg.value if callable(cfg.value) else _wrap_constant_vector(cfg.value)
            )
            dofs = dfem.locate_dofs_topological(V, dim - 1, tags.find(cfg.marker))
            bcs.append(dfem.dirichletbc(fn, dofs))
    return bcs


def assemble_eigensystem(
    V: dfem.FunctionSpace,
    bcs: list[dfem.DirichletBC],
) -> tuple[iPETScMatrix, iPETScMatrix]:
    """Assemble the mass and stiffness matrices with VariationalForms.mass and VariationalForms.stiffness.

    Dirichlet rows and columns are replaced by a unit diagonal in both matrices, as in the Navier-Stokes assembly, which
    adds spurious eigenvalues lambda = 1.
    """
    u = TrialFunction(V)
    v = TestFunction(V)

    def _assemble(form):
        mat = iPETScMatrix(assemble_matrix(dfem.form(form), bcs=bcs))
        mat.assemble()
        return mat

    return _assemble(VariationalForms.mass(u, v)), _assemble(
        VariationalForms.stiffness(u, v)
    )


def get_analytic_eigenvalues(num: int, a: float = _A, b: float = _B) -> list[float]:
    """Return the first num eigenvalues lambda_mn = pi^2 (m^2/a^2 + n^2/b^2), m, n >= 1, in ascending order."""
    limit = int(np.ceil(np.sqrt(num) * 1.5))
    vals = sorted(
        np.pi**2 * (m**2 / a**2 + n**2 / b**2)
        for m in range(1, limit + 1)
        for n in range(1, limit + 1)
    )
    return vals[:num]


def _values(vec: iComplexPETScVector) -> np.ndarray:
    values = vec.real.as_array()
    return values if vec.imag is None else values + 1j * vec.imag.as_array()


def _dirichlet_share(vec: iComplexPETScVector, dirichlet: np.ndarray) -> float:
    weights = np.abs(_values(vec)) ** 2
    return float(weights[dirichlet].sum() / weights.sum())


def solve_membrane(nxy: tuple[int, int], degree: int) -> tuple[list[float], int]:
    """Return the lowest physical eigenvalues and the number of DOFs on one mesh.

    Shift-invert around zero; the spurious eigenvalues lambda = 1 of the Dirichlet rows are dropped by the share of
    their eigenvector on the Dirichlet DOFs.
    """
    mesher = get_mesher(nxy)
    V = get_function_space(mesher.mesh, degree)
    tags = cast(dmesh.MeshTags, mesher.facet_tags)
    bcs = define_velocity_bcs(
        mesher.mesh, V, tags, load_bc_config(_CONFIG_DIR / "bcs.toml")
    )
    M, A = assemble_eigensystem(V, bcs)
    dirichlet = np.unique(np.concatenate([bc.dof_indices()[0] for bc in bcs]))

    cfg = EigensolverConfig(
        problem_type=iEpsProblemType.GHEP,
        num_eig=_NUM_EIG + _EXTRA_EIG,
        atol=_TOL,
        max_it=1000,
    )
    solver = EigenSolver(A, M, cfg)
    solver.solver.set_st_type(iSTType.SINVERT)
    solver.solver.set_target(0.0)
    solver.solver.set_st_pc_type(PreconditionerType.LU)
    physical = sorted(
        float(complex(ev).real)
        for ev, vec in solver.solve()
        if _dirichlet_share(vec, dirichlet) < _DIRICHLET_SHARE
    )
    if len(physical) < _NUM_EIG:
        raise RuntimeError(
            f"Only {len(physical)} physical eigenvalues converged on {nxy}, P{degree}."
        )
    return physical[:_NUM_EIG], V.dofmap.index_map.size_global


def relative_errors(numerical: Sequence[float]) -> np.ndarray:
    """Relative errors of the numerical eigenvalues against the analytical ones, mode by mode."""
    analytic = np.array(get_analytic_eigenvalues(len(numerical)))
    return np.abs(np.array(numerical) - analytic) / analytic


def convergence_study(
    degrees: Sequence[int] = _DEGREES, divisions: Sequence[int] = _DIVISIONS
) -> list[ConvergenceRow]:
    """Mean and maximum relative error of the first eigenvalues per degree and mesh, with the observed order."""
    rows: list[ConvergenceRow] = []
    for degree in degrees:
        previous: ConvergenceRow | None = None
        for n in divisions:
            numerical, dofs = solve_membrane((n, n), degree)
            errors = relative_errors(numerical)
            h = math.hypot(_A / n, _B / n)
            mean = float(errors.mean())
            order = (
                math.log(previous.mean_relative_error / mean) / math.log(previous.h / h)
                if previous is not None
                else math.nan
            )
            row = ConvergenceRow(degree, n, h, dofs, mean, float(errors.max()), order)
            print(row, flush=True)
            rows.append(row)
            previous = row
    return rows


def _latex(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$p$ & $n$ & $h$ & DOFs & mean rel. error & max rel. error & order \\",
        r"\midrule",
    ]
    for row in df.itertuples(index=False):
        order = "--" if math.isnan(row.observed_order) else f"{row.observed_order:.2f}"
        lines.append(
            f"{row.degree} & {row.divisions} & {row.h:.4f} & {row.dofs} & "
            f"{row.mean_relative_error:.2e} & {row.max_relative_error:.2e} & {order} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(
        figsize=(3 * (1 + math.sqrt(5)) / 2, 3), constrained_layout=True
    )
    for degree, marker in zip(sorted(df["degree"].unique()), ("o", "s")):
        rows = df[df["degree"] == degree]
        h = rows["h"].to_numpy()
        err = rows["mean_relative_error"].to_numpy()
        ax.loglog(h, err, marker=marker, color="k", lw=1.2, ms=4, label=f"P{degree}")
        ref = err[-1] * (h / h[-1]) ** (2 * degree)
        ax.loglog(h, ref, ls="--", color="0.5", lw=0.8, label=rf"$h^{{{2 * degree}}}$")
    ax.set_xlabel(r"$h$ (-)")
    ax.set_ylabel(r"mean relative error (-)")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=8)
    _FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            _FIGURE_DIR / f"membrane_convergence.{ext}", bbox_inches="tight", dpi=330
        )
    plt.close(fig)


def _print_modes(degree: int, n: int) -> None:
    numerical, _ = solve_membrane((n, n), degree)
    analytic = get_analytic_eigenvalues(_NUM_EIG)
    print(f"\nP{degree}, {n} x {n} divisions on [0, {_A}] x [0, {_B}]")
    print(f"{'mode':>4}   {'lambda_num':>12}   {'lambda_ana':>12}   {'rel_err':>10}")
    for i, (num, ana, err) in enumerate(
        zip(numerical, analytic, relative_errors(numerical)), start=1
    ):
        print(f"{i:4d}   {num:12.6e}   {ana:12.6e}   {err:10.2e}")


def main() -> None:
    """Print the mode table of the default case, run the convergence study and write table and figure."""
    _print_modes(*_TABLE_CASE)
    df = pd.DataFrame([asdict(row) for row in convergence_study()])
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUTPUT_DIR / "convergence.csv", index=False)
    (_OUTPUT_DIR / "convergence.tex").write_text(_latex(df), encoding="utf-8")
    _plot(df)
    print(
        f"\nWrote {_OUTPUT_DIR / 'convergence.csv'} and {_FIGURE_DIR / 'membrane_convergence.pdf'}"
    )


if __name__ == "__main__":
    main()
