"""LSA-FW Resolvent Solver.

Implements the resolvent operator R(ω) = (iωM − L)⁻¹ M and computes its
singular value decomposition for a prescribed grid of real frequencies ω.
The leading k singular triplets (σᵢ, φᵢ, ψᵢ) at each frequency represent
the optimal gains, forcings, and responses of the linearized system.

Example usage::

    cfg = ResolventConfig(
        num_svd=3,
        omega_grid=tuple(np.linspace(0.1, 2.0, 40)),
        atol=1e-8,
    )
    solver = ResolventSolver(L, M, cfg)
    results = solver.solve()
    for r in results:
        print(f"ω = {r.omega:.3f}  σ₁ = {r.gains[0]:.4e}")

Requirements
------------
This solver requires a **complex** PETSc/SLEPc scalar build.  If you see a
"real build" error at construction, run ``./switch_build.sh complex`` and
recompile before proceeding.

Architecture notes
------------------
The resolvent R(ω) is never formed explicitly.  Instead, a PETSc MatShell of
type ``python`` is registered with SLEPc's SVD solver.  The shell's ``mult``
callback computes y = T⁻¹(Mx) via a single KSP triangular-solve pass (T has
already been factorized once per frequency point).  The
``multHermitianTranspose`` callback computes y = MᴴT⁻ᴴx using the conjugation
trick for the Hermitian-transpose KSP solve.  Factorization cost is amortised
over all SVD iterations at a given ω.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from petsc4py import PETSc
from slepc4py import SLEPc

from FEM.utils import iComplexPETScVector, iPETScMatrix
from lib.loggingutils import log_global

from .utils import iKSP, KSPType, PreconditionerType

logger = logging.getLogger(__name__)

_Scalar = PETSc.ScalarType


def _require_complex_build() -> None:
    if np.dtype(_Scalar).kind != "c":
        raise RuntimeError(
            "Resolvent analysis requires a complex PETSc scalar build. "
            "Run ./switch_build.sh complex and recompile."
        )


@dataclass(frozen=True)
class ResolventConfig:
    """Configuration for the resolvent frequency-sweep solver."""

    num_svd: int = 3
    """Number of singular triplets to compute per frequency."""
    omega_grid: tuple[float, ...] = ()
    """Frequencies at which to evaluate the resolvent."""
    atol: float = 1e-6
    """Absolute convergence tolerance for the SVD solver."""
    max_it: int = 200
    """Maximum number of SVD iterations per frequency."""
    ncv: int = 30
    """Krylov subspace dimension for the SVD (must satisfy ncv ≥ 2·num_svd)."""


@dataclass(frozen=True)
class ResolventResult:
    """Singular triplets of R(ω) = (iωM − L)⁻¹ M at a single frequency."""

    omega: float
    """Angular frequency at which the SVD was computed."""
    gains: np.ndarray
    """Singular values σ₁ ≥ σ₂ ≥ … in descending order (shape: (k,), real)."""
    forcings: list[iComplexPETScVector]
    """Right singular vectors — optimal forcing modes (length k)."""
    responses: list[iComplexPETScVector]
    """Left singular vectors — optimal response modes (length k)."""


class _ResolventShellContext:
    """PETSc MatShell context that implements the action of R(ω) = T⁻¹ M."""

    def __init__(self, ksp: PETSc.KSP, M: PETSc.Mat) -> None:
        self._ksp = ksp
        self._M = M
        self._tmp1 = M.createVecRight()
        self._tmp2 = M.createVecRight()

    def mult(self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec) -> None:
        # y = R x = T^{-1} (M x)
        self._M.mult(x, self._tmp1)
        self._ksp.solve(self._tmp1, y)

    def multTranspose(self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec) -> None:
        # y = R^T x = M^T (T^{-T} x)
        self._ksp.solveTranspose(x, self._tmp1)
        self._M.multTranspose(self._tmp1, y)

    def multHermitianTranspose(
        self, mat: PETSc.Mat, x: PETSc.Vec, y: PETSc.Vec
    ) -> None:
        # y = R^H x = M^H (T^{-H} x)
        # T^{-H} x = conj( (T^T)^{-1} conj(x) )
        x.copy(self._tmp1)
        self._tmp1.conjugate()
        self._ksp.solveTranspose(self._tmp1, self._tmp2)
        self._tmp2.conjugate()
        self._M.multHermitianTranspose(self._tmp2, y)


class ResolventSolver:
    """Resolvent frequency-sweep solver for the linearized Navier–Stokes operator.

    Computes the SVD of R(ω) = (iωM − L)⁻¹ M for each ω in a prescribed
    frequency grid.  The factorization of (iωM − L) is reused across all SVD
    iterations at a given frequency, so the dominant per-frequency cost is one
    sparse LU factorization (via MUMPS or SuperLU_DIST) plus O(k·ncv) cheap
    triangular solves.

    Parameters
    ----------
    L:
        Linearized Navier–Stokes operator, as assembled by
        ``LinearizedNavierStokesAssembler``.
    M:
        Mass matrix, as assembled by ``LinearizedNavierStokesAssembler``.
    cfg:
        Solver configuration.  Defaults are used when *None*.
    """

    def __init__(
        self,
        L: iPETScMatrix,
        M: iPETScMatrix,
        cfg: ResolventConfig | None = None,
    ) -> None:
        """Initialize the resolvent solver."""
        _require_complex_build()

        n_L, m_L = L.shape
        if n_L != m_L:
            raise ValueError(f"Operator L must be square, got shape ({n_L}, {m_L})")
        if M.shape != (n_L, m_L):
            raise ValueError(
                f"Operator M shape {M.shape} does not match L's shape {L.shape}"
            )

        self._L = L
        self._M = M
        self._cfg = cfg or ResolventConfig()
        self._n = n_L
        self._comm = L.raw.getComm()

        log_global(
            logger, logging.INFO, "Initialized resolvent solver (n=%d).", self._n
        )

    @property
    def config(self) -> ResolventConfig:
        """Return the active solver configuration."""
        return self._cfg

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_shift(self, omega: float) -> tuple[PETSc.Mat, iKSP]:
        """Assemble T = iω M − L and return it with an LU-factorized KSP."""
        # T = iω M − L  (DIFFERENT_NONZERO_PATTERN because M and L may differ)
        T = self._M.raw.duplicate(copy=True)
        T.scale(_Scalar(1j * omega))
        T.axpy(
            _Scalar(-1.0),
            self._L.raw,
            structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN,
        )
        T.assemble()

        ksp = iKSP(comm=self._comm)
        ksp.raw.setOperators(T)
        ksp.raw.setType(PETSc.KSP.Type.PREONLY)
        pc = ksp.raw.getPC()
        pc.setType(PETSc.PC.Type.LU)
        try:
            pc.setFactorSolverType("mumps")
        except Exception:
            try:
                pc.setFactorSolverType("superlu_dist")
            except Exception:
                pass
        ksp.set_from_options(prefix="resolvent_")
        ksp.raw.setUp()

        return T, ksp

    def _make_shell(self, ksp: iKSP) -> PETSc.Mat:
        """Wrap R(ω) = T⁻¹ M as a PETSc Python MatShell."""
        ctx = _ResolventShellContext(ksp.raw, self._M.raw)
        # Carry the local/global sizes from L to ensure correct parallel layout.
        local_m, local_n = self._L.raw.getLocalSize()
        n_global = self._n
        shell = PETSc.Mat().createPython(
            [(local_m, n_global), (local_n, n_global)],
            context=ctx,
            comm=self._comm,
        )
        shell.setUp()
        return shell

    def _retrieve_triplets(
        self, svd: SLEPc.SVD, k: int, shell: PETSc.Mat
    ) -> tuple[np.ndarray, list[iComplexPETScVector], list[iComplexPETScVector]]:
        """Extract k singular triplets from a solved SLEPc SVD object."""
        gains: np.ndarray = np.zeros(k)
        forcings: list[iComplexPETScVector] = []
        responses: list[iComplexPETScVector] = []

        u = shell.createVecLeft()
        v = shell.createVecRight()
        for i in range(k):
            sigma = svd.getSingularTriplet(i, u, v)
            gains[i] = float(sigma.real)
            responses.append(iComplexPETScVector(u.copy()))
            forcings.append(iComplexPETScVector(v.copy()))

        return gains, forcings, responses

    def _solve_at(self, omega: float) -> ResolventResult:
        """Compute the resolvent SVD at a single angular frequency ω."""
        cfg = self._cfg

        T, ksp = self._build_shift(omega)
        shell = self._make_shell(ksp)

        svd: SLEPc.SVD = SLEPc.SVD().create(comm=self._comm)
        svd.setOperator(shell)
        svd.setType(SLEPc.SVD.Type.TRLANCZOS)
        svd.setDimensions(cfg.num_svd, cfg.ncv)
        svd.setTolerances(tol=cfg.atol, max_it=cfg.max_it)
        svd.setFromOptions()
        svd.solve()

        nconv = svd.getConverged()
        k = min(nconv, cfg.num_svd)
        if k < cfg.num_svd:
            log_global(
                logger,
                logging.WARNING,
                "SVD at ω = %.4f: only %d/%d triplets converged.",
                omega,
                k,
                cfg.num_svd,
            )

        gains, forcings, responses = self._retrieve_triplets(svd, k, shell)

        svd.destroy()
        shell.destroy()
        ksp.raw.destroy()
        T.destroy()

        return ResolventResult(
            omega=omega,
            gains=gains,
            forcings=forcings,
            responses=responses,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def solve(self) -> list[ResolventResult]:
        """Sweep over ``cfg.omega_grid`` and compute leading singular triplets.

        For each frequency ω the method:

        1. Builds T = iω M − L.
        2. Factorizes T once with direct LU (MUMPS or SuperLU_DIST).
        3. Wraps R(ω) = T⁻¹ M as a PETSc Python MatShell.
        4. Solves the SVD with SLEPc's thick-restart Lanczos (TRLANCZOS).
        5. Destroys all per-frequency temporaries before moving to the next ω.

        Returns
        -------
        list[ResolventResult]
            One result per entry in ``cfg.omega_grid``, in the same order.
        """
        if not self._cfg.omega_grid:
            log_global(
                logger, logging.WARNING, "omega_grid is empty; nothing to solve."
            )
            return []

        log_global(
            logger,
            logging.INFO,
            "Starting resolvent sweep: %d frequencies, num_svd=%d, ncv=%d.",
            len(self._cfg.omega_grid),
            self._cfg.num_svd,
            self._cfg.ncv,
        )

        results: list[ResolventResult] = []
        for omega in self._cfg.omega_grid:
            log_global(logger, logging.INFO, "  Resolvent at ω = %.4f ...", omega)
            t0 = time.time()
            result = self._solve_at(omega)
            elapsed = time.time() - t0
            sigma_1 = result.gains[0] if len(result.gains) > 0 else float("nan")
            log_global(
                logger,
                logging.INFO,
                "  ω = %.4f: σ₁ = %.6e  (%.2f s)",
                omega,
                sigma_1,
                elapsed,
            )
            results.append(result)

        log_global(logger, logging.INFO, "Resolvent sweep complete.")
        return results
