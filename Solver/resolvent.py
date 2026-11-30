"""LSA-FW Resolvent Solver.

Computes optimal harmonic forcings, responses and gains of the forced linearized system

    M dq/dt = L q + P Q f,

in the kinetic energy norm. The forcing f and the response u = P^T q are velocity fields on the degrees of freedom that
are not fixed by Dirichlet conditions, P extends them by zero to the full velocity-pressure state, and Q is the mass
matrix on these degrees of freedom. At a real angular frequency omega, the resolvent

    R = P^T T^{-1} P Q,    T = i omega M - L,

maps the forcing to the response. The squared gains are the leading eigenvalues of the generalized Hermitian problem

    R^H Q R f = sigma^2 Q f,

whose eigenvectors are the optimal forcings. The optimal responses are R f / sigma. Forcings and responses have unit
energy norm and are returned as vectors of the full state, with zero pressure and zero Dirichlet entries.

Example usage:
    ```python
    cfg = ResolventConfig(num_svd=3, omega_grid=tuple(np.linspace(0.1, 2.0, 40)))
    results = ResolventSolver(L, M, cfg).solve()
    for result in results:
        print(result.omega, result.gains[0])
    ```

The solver requires the complex PETSc build.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from FEM.utils import Scalar, iPETScMatrix, iPETScVector
from lib.loggingutils import log_global

from .utils import (
    KSPType,
    PreconditionerType,
    iEpsProblemType,
    iEpsSolver,
    iEpsWhich,
    iKSP,
)

logger = logging.getLogger(__name__)

_DIRECT_SOLVERS: Final[tuple[str, ...]] = ("mumps", "superlu_dist")


@dataclass(frozen=True)
class ResolventConfig:
    """Resolvent solver configuration."""

    num_svd: int = 3
    """Number of singular triplets per frequency."""
    omega_grid: tuple[float, ...] = ()
    """Real angular frequencies at which the resolvent is analysed."""
    atol: float = 1e-6
    """Convergence tolerance of the eigensolver."""
    max_it: int = 200
    """Maximum number of eigensolver iterations per frequency."""
    ncv: int = 30
    """Subspace dimension of the eigensolver."""


@dataclass(frozen=True)
class ResolventResult:
    """Leading singular triplets of the resolvent at one frequency."""

    omega: float
    """Angular frequency."""
    gains: np.ndarray
    """Gains in descending order."""
    forcings: list[iPETScVector]
    """Optimal forcings, one per gain."""
    responses: list[iPETScVector]
    """Optimal responses, one per gain."""


class ResolventSolver:
    """Resolvent analysis of the linearized Navier-Stokes operator over a frequency grid."""

    def __init__(
        self, L: iPETScMatrix, M: iPETScMatrix, cfg: ResolventConfig | None = None
    ) -> None:
        """Initialize the resolvent solver."""
        if np.dtype(Scalar).kind != "c":
            raise RuntimeError(
                "Resolvent analysis requires the complex PETSc build: "
                "source /usr/local/bin/dolfinx-complex-mode"
            )
        nrows, ncols = L.shape
        if nrows != ncols:
            raise ValueError(f"Operator L must be square, got shape ({nrows}, {ncols})")
        if M.shape != L.shape:
            raise ValueError(
                f"Operator M shape {M.shape} does not match L's shape {L.shape}"
            )

        self._L = L
        self._M = M
        self._cfg = cfg or ResolventConfig()
        self._space = _ForcingSpace(M)

        log_global(
            logger,
            logging.INFO,
            "Initialized resolvent solver: %d DOFs, %d forcing DOFs.",
            nrows,
            self._space.size,
        )

    @property
    def config(self) -> ResolventConfig:
        """Get the solver configuration."""
        return self._cfg

    def solve(self) -> list[ResolventResult]:
        """Compute the leading singular triplets at every frequency of the grid."""
        if not self._cfg.omega_grid:
            log_global(logger, logging.WARNING, "Empty frequency grid.")
            return []

        log_global(
            logger,
            logging.INFO,
            "Started resolvent sweep: %d frequencies, num_svd=%d, tol=%g",
            len(self._cfg.omega_grid),
            self._cfg.num_svd,
            self._cfg.atol,
        )
        operator = _GainOperator(self._space)
        eps = self._eigensolver(operator.mat)
        results = []
        try:
            for omega in self._cfg.omega_grid:
                t0 = time.time()
                result = self._solve_at(omega, operator, eps)
                log_global(
                    logger,
                    logging.INFO,
                    "omega = %.4f: gains %s (%.1f s)",
                    omega,
                    np.array2string(result.gains, precision=6),
                    time.time() - t0,
                )
                results.append(result)
        finally:
            eps.raw.destroy()
            operator.mat.destroy()
        return results

    def _solve_at(
        self, omega: float, operator: _GainOperator, eps: iEpsSolver
    ) -> ResolventResult:
        T = self._shifted_operator(omega)
        ksp = iKSP(iPETScMatrix(T), comm=T.getComm())
        _use_direct_solver(ksp.raw)
        ksp.raw.setUp()
        operator.set_solver(ksp.raw)
        eps.set_operators(iPETScMatrix(operator.mat), self._space.mass)
        eps.solve()

        num = min(eps.get_num_converged(), self._cfg.num_svd)
        if num < self._cfg.num_svd:
            log_global(
                logger,
                logging.WARNING,
                "omega = %.4f: %d of %d singular triplets converged.",
                omega,
                num,
                self._cfg.num_svd,
            )

        gains = []
        forcings = []
        responses = []
        for idx in range(num):
            gain = math.sqrt(max(complex(eps.get_eigenvalue(idx)).real, 0.0))
            forcing = eps.get_eigenvector(idx).real.raw
            forcing.scale(1.0 / self._space.norm(forcing))
            response = forcing.duplicate()
            operator.respond(forcing, response)
            response.scale(1.0 / gain)
            gains.append(gain)
            forcings.append(self._space.extend(forcing))
            responses.append(self._space.extend(response))

        ksp.raw.destroy()
        T.destroy()
        return ResolventResult(omega, np.array(gains), forcings, responses)

    def _shifted_operator(self, omega: float) -> PETSc.Mat:
        T = self._M.raw.duplicate(copy=True)
        T.scale(Scalar(1j * omega))
        T.axpy(
            Scalar(-1.0),
            self._L.raw,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )
        return T

    def _eigensolver(self, mat: PETSc.Mat) -> iEpsSolver:
        eps = iEpsSolver(comm=mat.getComm())
        eps.set_problem_type(iEpsProblemType.GHEP)
        eps.set_which_eigenpairs(iEpsWhich.LARGEST_MAGNITUDE)
        eps.set_dimensions(self._cfg.num_svd, self._cfg.ncv)
        eps.set_tolerances(self._cfg.atol, self._cfg.max_it)
        _use_direct_solver(eps.raw.getST().getKSP())
        return eps


def peak_index(results: list[ResolventResult]) -> int:
    """Return the index of the frequency with the largest leading gain."""
    return int(np.argmax([r.gains[0] if r.gains.size else -np.inf for r in results]))


def export_results(
    results: list[ResolventResult], folder: Path, *, all_modes: bool = False
) -> None:
    """Write the gains to `gains.csv` and the optimal forcings and responses as PETSc binaries.

    Mode files are named `forcing_wXXXX_svY.dat` and `response_wXXXX_svY.dat`, with the frequency index XXXX and the
    triplet index Y. Without `all_modes`, only the leading triplet at the peak frequency is written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    num = max(r.gains.size for r in results)
    table = np.full((len(results), num + 1), np.nan)
    for idx, result in enumerate(results):
        table[idx, 0] = result.omega
        table[idx, 1 : result.gains.size + 1] = result.gains
    header = ",".join(["omega", *(f"sigma_{k + 1}" for k in range(num))])
    if MPI.COMM_WORLD.rank == 0:
        np.savetxt(
            folder / "gains.csv", table, delimiter=",", header=header, comments=""
        )

    indices = range(len(results)) if all_modes else (peak_index(results),)
    for idx in indices:
        result = results[idx]
        num_modes = result.gains.size if all_modes else min(result.gains.size, 1)
        for k in range(num_modes):
            result.forcings[k].export(folder / f"forcing_w{idx:04d}_sv{k}.dat")
            result.responses[k].export(folder / f"response_w{idx:04d}_sv{k}.dat")
    log_global(logger, logging.INFO, "Resolvent results exported to '%s'", folder)


class _ForcingSpace:
    """Velocity DOFs that are not fixed by Dirichlet conditions, with their mass matrix Q.

    They are found from the rows of M. Pressure rows are empty, and Dirichlet rows hold only the unit diagonal entry
    that the assembler sets.
    """

    def __init__(self, M: iPETScMatrix) -> None:
        self._dofs = _forcing_dofs(M.raw)
        self.mass = iPETScMatrix(M.raw.createSubMatrix(self._dofs, self._dofs))
        self._full = M.raw.createVecRight()
        self._reduced = self.mass.raw.createVecRight()
        self._scatter = PETSc.Scatter().create(
            self._full, self._dofs, self._reduced, None
        )

    @property
    def size(self) -> int:
        """Return the number of forcing DOFs."""
        return self._dofs.getSize()

    def create_full(self) -> PETSc.Vec:
        """Create a vector of the full state."""
        return self._full.duplicate()

    def create_reduced(self) -> PETSc.Vec:
        """Create a vector of the forcing space."""
        return self._reduced.duplicate()

    def restrict(self, full: PETSc.Vec, reduced: PETSc.Vec) -> None:
        """Apply P^T."""
        self._scatter.scatter(
            full,
            reduced,
            addv=PETSc.InsertMode.INSERT_VALUES,
            mode=PETSc.ScatterMode.FORWARD,
        )

    def prolong(self, reduced: PETSc.Vec, full: PETSc.Vec) -> None:
        """Apply P."""
        full.zeroEntries()
        self._scatter.scatter(
            reduced,
            full,
            addv=PETSc.InsertMode.INSERT_VALUES,
            mode=PETSc.ScatterMode.REVERSE,
        )

    def extend(self, reduced: PETSc.Vec) -> iPETScVector:
        """Return P x as a new vector."""
        full = self.create_full()
        self.prolong(reduced, full)
        return iPETScVector(full)

    def norm(self, reduced: PETSc.Vec) -> float:
        """Return the energy norm sqrt(x^H Q x)."""
        weighted = reduced.duplicate()
        self.mass.raw.mult(reduced, weighted)
        return math.sqrt(complex(reduced.dot(weighted)).real)


class _GainOperator:
    """Shell operator R^H Q R on the forcing space, with R = P^T T^{-1} P Q.

    One shell matrix serves the whole frequency sweep, so that the eigensolver keeps its factorization of Q. Only the
    solver for T changes from one frequency to the next.
    """

    def __init__(self, space: _ForcingSpace) -> None:
        self._space = space
        self._ksp: PETSc.KSP | None = None
        self._b = space.create_full()
        self._q = space.create_full()
        self._f = space.create_reduced()
        self._u = space.create_reduced()
        size = (self._f.getLocalSize(), self._f.getSize())
        self.mat = PETSc.Mat().createPython(
            (size, size), context=self, comm=self._f.getComm()
        )
        self.mat.setUp()

    def set_solver(self, ksp: PETSc.KSP) -> None:
        """Use the factorized T of a new frequency."""
        self._ksp = ksp
        self.mat.stateIncrease()

    def mult(self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec) -> None:
        """Compute y = R^H Q R x."""
        self.respond(x, self._u)
        self._space.mass.raw.mult(self._u, self._f)
        self._solve(self._f, self._u, adjoint=True)
        self._space.mass.raw.mult(self._u, y)

    def respond(self, forcing: PETSc.Vec, response: PETSc.Vec) -> None:
        """Compute response = R forcing."""
        self._space.mass.raw.mult(forcing, self._f)
        self._solve(self._f, response, adjoint=False)

    def _solve(self, rhs: PETSc.Vec, out: PETSc.Vec, *, adjoint: bool) -> None:
        """Compute out = P^T T^{-1} P rhs, or P^T T^{-H} P rhs if adjoint."""
        if self._ksp is None:
            raise RuntimeError("No frequency set.")
        self._space.prolong(rhs, self._b)
        if adjoint:
            self._b.conjugate()
            self._ksp.solveTranspose(self._b, self._q)
            self._q.conjugate()
        else:
            self._ksp.solve(self._b, self._q)
        self._space.restrict(self._q, out)


def _forcing_dofs(M: PETSc.Mat) -> PETSc.IS:
    start, end = M.getOwnershipRange()
    indptr, _, values = M.getValuesCSR()
    rows = np.repeat(np.arange(end - start), np.diff(indptr))
    count = np.bincount(rows[values != 0], minlength=end - start)
    diagonal = M.getDiagonal().getArray()
    unit_row = (count == 1) & (diagonal == 1)
    dofs = start + np.flatnonzero((count > 0) & ~unit_row)
    return PETSc.IS().createGeneral(dofs.astype(PETSc.IntType), comm=M.getComm())


def _use_direct_solver(ksp: PETSc.KSP) -> None:
    ksp.setType(KSPType.PREONLY.to_petsc())
    pc = ksp.getPC()
    pc.setType(PreconditionerType.LU)
    for package in _DIRECT_SOLVERS:
        if PETSc.Sys.hasExternalPackage(package):
            pc.setFactorSolverType(package)
            break
    ksp.setErrorIfNotConverged(True)
