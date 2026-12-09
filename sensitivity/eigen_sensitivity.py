"""LSA-FW Adjoint-Based Sensitivity module.

This module provides routines to compute eigenvalue sensitivity using adjoint (left) eigenvectors.
It reuses existing FEM assemblers and solvers to compute:
 - The direct eigenpair `(sigma, v)` for a given baseflow and parameter.
 - The adjoint eigenvector `a` corresponding to that eigenpair.
 - The baseflow sensitivity `(u_mu, p_mu)` by solving the steady flow Jacobian linear system.
 - The eigenvalue sensitivity `d sigma / d mu` via the adjoint formula.

Note that, currently, the implementation is limited to `mu = Re`.
"""

import logging

import numpy as np
import dolfinx.fem as dfem
import dolfinx.mesh as dmesh
import dolfinx.fem.petsc as fem_petsc
from petsc4py import PETSc
from mpi4py import MPI
from ufl import FacetNormal, Form, TestFunctions
from ufl.core.expr import Expr

from fem.bcs import BoundaryConditions
from fem.operators import (
    LinearizedNavierStokesAssembler,
    StationaryNavierStokesAssembler,
    VariationalForms,
)
from fem.spaces import FunctionSpaces
from fem.utils import iMeasure, iPETScMatrix, iPETScVector, Scalar
from solver.eigen import EigenSolver, EigensolverConfig
from solver.utils import (
    iEpsProblemType,
    iEpsWhich,
    iKSP,
    iSTType,
    use_direct_solver,
)
from lib.loggingutils import log_global

logger = logging.getLogger(__name__)

_IS_COMPLEX_BUILD: bool = np.dtype(Scalar).kind == "c"


def _hermitian(A: iPETScMatrix) -> iPETScMatrix:
    raw = A.raw.copy()
    raw.transpose()

    # Implementation note: The `iPETScMatrix` wrapper provides functionality to get the Hermitian
    # transpose of a matrix. However, this caused issues in PETSc (matrix type MATTRANSPOSEVIRTUAL),
    # so we explicitly form the transpose here.

    if _IS_COMPLEX_BUILD:
        raw.conjugate()
    return iPETScMatrix(raw)


class EigenSensitivitySolver:
    """Solver for eigenvalue sensitivity using adjoint mode (for parameter Re).

    This class computes the sensitivity of a stability eigenvalue (sigma) to the Reynolds number.
    It reuses assembled matrices across the direct and adjoint solves to avoid redundant computations.
    """

    def __init__(
        self,
        spaces: FunctionSpaces,
        bcs: BoundaryConditions,
        baseflow: dfem.Function,
        re: float,
        *,
        A: iPETScMatrix | None = None,
        M: iPETScMatrix | None = None,
        tags: dmesh.MeshTags | None = None,
        target: float | complex | None = None,
        tol_direct: float = 1e-6,
        tol_adjoint: float = 1e-3,
        max_it: int = 500,
        max_modes: int = 5,
    ) -> None:
        """Initialize the sensitivity solver for a given baseflow and Reynolds number."""
        self._spaces = spaces
        self._bcs = bcs
        self._baseflow = baseflow
        self._re = re
        self._A = A
        self._M = M
        self._tags = tags
        self._target = target
        self._tol_direct = tol_direct
        self._tol_adjoint = tol_adjoint
        self._max_it = max_it
        self._max_modes = max_modes

        # Keep assembler only for BC book-keeping (Dirichlet DOFs) and potential future reuse
        self._lin_assembler = LinearizedNavierStokesAssembler(
            baseflow, spaces, re, bcs=bcs, tags=tags
        )
        self._bf_assembler: StationaryNavierStokesAssembler | None = None
        self._sigma: complex | None = None  # Selected eigenvalue (direct)
        self._v_func: dfem.Function | None = None  # Direct eigenfunction (mixed space)
        self._a_func: dfem.Function | None = None  # Adjoint eigenfunction (mixed space)
        self._baseflow_sensitivity: dfem.Function | None = None
        self._outlet_markers = [tag for tag, _ in bcs.pressure]
        self._ds = iMeasure.ds(spaces.mixed.mesh, tags)

        log_global(
            logger,
            logging.INFO,
            "Initialized eigenvalue sensitivity solver for Re = %.2f",
            re,
        )

    def _ensure_matrices(self) -> tuple[iPETScMatrix, iPETScMatrix]:
        if self._A is None or self._M is None:
            raise RuntimeError(
                "Matrices (A, M) must be provided for sensitivity solve in complex build. "
                "Assemble them upstream (in real) and pass them here."
            )
        return self._A, self._M

    def solve_direct_mode(
        self, target: float | complex | None = None
    ) -> tuple[complex, dfem.Function]:
        """Solve the direct eigenproblem around the baseflow at Re.

        Computes the right eigenpair (sigma, v) for the linearized NS operator, filtering out spurious
        Dirichlet modes.
        """
        if target is None:
            target = self._target

        A, M = self._ensure_matrices()

        cfg = EigensolverConfig(
            num_eig=self._max_modes,
            problem_type=iEpsProblemType.GNHEP,
            atol=self._tol_direct,
            max_it=self._max_it,
        )
        es = EigenSolver(A, M, cfg, check_hermitian=False)

        if target is not None:
            es.solver.set_st_type(iSTType.SINVERT)
            es.solver.set_target(target)
            use_direct_solver(es.solver.raw.getST().getKSP())
        else:
            es.solver.set_which_eigenpairs(iEpsWhich.LARGEST_REAL)

        log_global(
            logger,
            logging.INFO,
            "Solving direct eigenproblem (target=%s, tol=%.1e, max_it=%d, max_modes=%d).",
            target,
            self._tol_direct,
            self._max_it,
            self._max_modes,
        )

        if not (pairs := es.solve()):
            raise RuntimeError("No eigenpairs returned by the eigensolver.")

        # Select the eigenpair: nearest to target if specified, otherwise largest real part
        if target is not None:
            sigma, eigvec = min(pairs, key=lambda p: abs(p[0] - target))
        else:
            sigma, eigvec = max(pairs, key=lambda p: p[0].real)
        self._sigma = sigma

        # Convert eigenvector to a dolfinx Function
        v_func = dfem.Function(self._spaces.mixed)
        if eigvec.imag is None:
            v_values = eigvec.real.raw.getArray(readonly=True)
        else:
            r = eigvec.real.raw.getArray(readonly=True)
            im = eigvec.imag.raw.getArray(readonly=True)
            v_values = r.astype(complex, copy=False) + 1j * im

        v_func.x.array[:] = v_values
        v_func.x.scatter_forward()
        self._v_func = v_func

        log_global(
            logger,
            logging.INFO,
            "Direct eigenpair: sigma = %.4e %s %.4e j",
            sigma.real,
            "+" if sigma.imag >= 0 else "-",
            abs(sigma.imag),
        )

        return sigma, v_func

    def solve_adjoint_mode(
        self, sigma: complex | None = None, v_func: dfem.Function | None = None
    ) -> dfem.Function:
        """Solve the adjoint eigenproblem (left eigenvector) for the previously found sigma, v.

        Computes the left eigenvector `a` (adjoint mode) associated with the conjugate eigenvalue sigma*.
        The eigenpair is filtered for spurious modes and normalized such that a^H B v = 1.
        """
        if sigma is None or v_func is None:
            sigma = self._sigma
            v_func = self._v_func
        if sigma is None or v_func is None:
            raise RuntimeError(
                "Direct eigenpair must be computed before adjoint solve."
            )

        A, M = self._ensure_matrices()
        A_H = _hermitian(A)
        M_H = _hermitian(M)

        cfg = EigensolverConfig(
            num_eig=self._max_modes,
            problem_type=iEpsProblemType.GNHEP,
            atol=self._tol_adjoint,
            max_it=self._max_it,
        )
        es_adj = EigenSolver(A_H, M_H, cfg, check_hermitian=False)

        # Shift-invert around sigma* to converge to the corresponding left eigenvector.
        es_adj.solver.set_st_type(iSTType.SINVERT)
        use_direct_solver(es_adj.solver.raw.getST().getKSP())
        es_adj.solver.set_target(sigma.conjugate())
        es_adj.solver.set_which_eigenpairs(iEpsWhich.TARGET_REAL)

        log_global(
            logger,
            logging.INFO,
            "Solving adjoint eigenproblem (target sigma = %.4e%s%.4ei, tol=%.1e).",
            sigma.real,
            "-" if sigma.imag >= 0 else "+",
            abs(sigma.imag),
            self._tol_adjoint,
        )

        if not (pairs := es_adj.solve()):
            raise RuntimeError("No eigenpairs returned by the adjoint eigensolver.")

        target_star = sigma.conjugate()
        sigma_adj, a_vec = min(pairs, key=lambda p: abs(p[0] - target_star))

        # Normalize the adjoint eigenvector such that a^H B v = 1
        v_petsc = PETSc.Vec().createWithArray(v_func.x.array, comm=MPI.COMM_WORLD)
        Mv = M.raw.createVecRight()
        M.raw.mult(v_petsc, Mv)
        prod = a_vec.dot(iPETScVector(Mv))  # conjugating dot
        if prod == 0:
            raise RuntimeError("Bi-orthonormal normalization failed (a^H B v = 0).")
        a_vec.scale(1.0 / prod)

        # Convert adjoint eigenvector to Function
        a_func = dfem.Function(self._spaces.mixed)
        if a_vec.imag is None:
            a_values = a_vec.real.raw.getArray(readonly=True)
        else:
            r = a_vec.real.raw.getArray(readonly=True)
            im = a_vec.imag.raw.getArray(readonly=True)
            a_values = r.astype(complex, copy=False) + 1j * im
        a_func.x.array[:] = a_values
        a_func.x.scatter_forward()
        self._a_func = a_func

        log_global(
            logger,
            logging.INFO,
            "Adjoint eigenpair computed (sigma* = %.4e %s %.4e j).",
            sigma_adj.real,
            "+" if sigma_adj.imag >= 0 else "-",
            abs(sigma_adj.imag),
        )

        return a_func

    def _viscous(self, u: Expr, v: Expr) -> Form:
        """Re-dependent part K(u, v) of the operator; it scales as 1/Re, so dK/dRe = -K/Re."""
        form = -VariationalForms.viscous(u, v, self._re)
        if self._outlet_markers:
            form += VariationalForms.viscous_outlet(
                u,
                v,
                self._re,
                ds=self._ds,
                n=FacetNormal(self._spaces.mixed.mesh),
                markers=self._outlet_markers,
            )
        return form

    def compute_baseflow_sensitivity(self) -> dfem.Function:
        """Solve J u_Re = -dR/dRe for the base-flow sensitivity, with homogeneous Dirichlet data."""
        if self._bf_assembler is None:
            self._bf_assembler = StationaryNavierStokesAssembler(
                self._spaces,
                self._bcs,
                re=self._re,
                tags=self._tags,
                initial_guess=self._baseflow,
            )
        jacobian_matrix, _ = self._bf_assembler.get_matrix_forms()

        v_test, _ = TestFunctions(self._spaces.mixed)
        rhs_form = dfem.form(
            (1.0 / self._re) * self._viscous(self._baseflow.sub(0), v_test),
            dtype=Scalar,
        )
        rhs_vec = fem_petsc.assemble_vector(rhs_form)
        rhs_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(rhs_vec, list(self._bf_assembler.dirichlet_bcs), alpha=0.0)

        log_global(
            logger,
            logging.INFO,
            "Solving baseflow sensitivity linear system (steady Jacobian solve).",
        )
        ksp = iKSP(jacobian_matrix)
        use_direct_solver(ksp.raw)
        sensitivity_fn = dfem.Function(self._spaces.mixed)
        ksp.raw.solve(rhs_vec, sensitivity_fn.x.petsc_vec)
        sensitivity_fn.x.scatter_forward()
        self._baseflow_sensitivity = sensitivity_fn

        return sensitivity_fn

    def evaluate_sensitivity(
        self,
        v_func: dfem.Function | None = None,
        a_func: dfem.Function | None = None,
        baseflow_sens: dfem.Function | None = None,
    ) -> complex:
        """Evaluate d sigma / d Re = a^H (dL/dRe) v,, split into explicit and base-flow terms."""
        v = self._v_func if v_func is None else v_func
        a = self._a_func if a_func is None else a_func
        s = self._baseflow_sensitivity if baseflow_sens is None else baseflow_sens
        if v is None or a is None or s is None:
            raise RuntimeError(
                "Direct mode, adjoint mode, and baseflow sensitivity are required to evaluate d sigma/d Re."
            )
        v_u = v.sub(0)
        a_u = a.sub(0)
        u_re = s.sub(0)

        form_explicit = -(1.0 / self._re) * self._viscous(v_u, a_u)
        form_base = -VariationalForms.convection_shear(
            v_u, a_u, u_re
        ) - VariationalForms.convection_shear(u_re, a_u, v_u)

        comm = self._spaces.mixed.mesh.comm
        local = dfem.assemble_scalar(dfem.form(form_explicit + form_base, dtype=Scalar))
        return complex(comm.allreduce(local, op=MPI.SUM))

    def evaluate(self, target: float | complex | None = None) -> complex:
        """Compute the eigenvalue sensitivity for the given baseflow at Reynolds number Re."""
        self.solve_direct_mode(target=target)
        self.solve_adjoint_mode()
        self.compute_baseflow_sensitivity()
        d_sigma = self.evaluate_sensitivity()

        log_global(
            logger,
            logging.INFO,
            "Computed eigenvalue sensitivity: %.4e + %.4e * j.",
            d_sigma.real,
            d_sigma.imag,
        )

        return d_sigma
