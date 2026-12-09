"""LSA-FW reactive operator assembly.

Thermal explosion in a Boussinesq fluid (Frank-Kamenetskii approximation), in thermal units: lengths scaled by the
half-height l, time by l^2 / kappa, velocity by kappa / l and temperature by R T_0^2 / E. With e_g the upward unit
vector,

    du/dt + (u.grad)u = -grad p + pr lap u + pr ra theta e_g,    div u = 0,
    dtheta/dt + u.grad theta = lap theta + fk exp(theta).

The flow terms reuse `FEM.operators.VariationalForms` with re = 1 / pr; the extension adds the temperature field, the
buoyancy and heat-advection couplings and the reaction term.
"""

# mypy: disable-error-code="attr-defined, name-defined"

from __future__ import annotations

import logging
from dataclasses import dataclass

import dolfinx.fem as dfem
from dolfinx.fem.petsc import assemble_matrix, assemble_vector
from dolfinx.mesh import MeshTags
from ufl import (  # type: ignore[import-untyped]
    Form,
    TestFunctions,
    TrialFunctions,
    as_vector,
    derivative,
    dx,
    exp,
    inner,
    split,
)
from ufl.argument import Argument  # type: ignore[import-untyped]
from ufl.core.expr import Expr  # type: ignore[import-untyped]

from FEM.operators import BaseAssembler, VariationalForms
from FEM.utils import Scalar, iPETScMatrix, iPETScVector
from lib.loggingutils import log_global, log_rank

from .bcs import ReactiveBoundaryConditions
from .spaces import PRESSURE, TEMPERATURE, VELOCITY, ReactiveFunctionSpaces

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReactiveParameters:
    """Dimensionless parameters of the Boussinesq-reactive problem."""

    fk: float
    """Frank-Kamenetskii parameter."""
    ra: float
    """Rayleigh number based on the half-height and R T_0^2 / E."""
    pr: float = 1.0
    """Prandtl number."""


class ReactiveVariationalForms:
    """Collector for the forms the reactive extension adds to `VariationalForms`."""

    @staticmethod
    def buoyancy(theta: Expr, v: Argument, coeff: Expr) -> Form:
        d = v.ufl_shape[0]
        e_g = as_vector([0.0] * (d - 1) + [1.0])
        return coeff * inner(theta * e_g, v) * dx

    @staticmethod
    def reaction(theta: Expr, s: Argument, fk: Expr) -> Form:
        return fk * inner(exp(theta), s) * dx

    @staticmethod
    def linearized_reaction(
        theta: Expr, s: Argument, theta_base: Expr, fk: Expr
    ) -> Form:
        return fk * inner(exp(theta_base) * theta, s) * dx


def _constant(spaces: ReactiveFunctionSpaces, value: float) -> dfem.Constant:
    return dfem.Constant(spaces.mixed.mesh, Scalar(value))


class ReactiveBaseFlowAssembler(BaseAssembler):
    """Residual and Jacobian of the steady Boussinesq-reactive problem, for `Solver.nonlinear.NewtonSolver`."""

    def __init__(
        self,
        spaces: ReactiveFunctionSpaces,
        bcs: ReactiveBoundaryConditions,
        params: ReactiveParameters,
        *,
        tags: MeshTags | None = None,
        initial_guess: dfem.Function | None = None,
    ) -> None:
        """Initialize."""
        super().__init__(spaces, bcs, tags=tags)
        self._all_bcs = tuple(bcs.all_dirichlet)
        self._params = params
        self._fk = _constant(spaces, params.fk)
        self._buoyancy = _constant(spaces, params.pr * params.ra)

        self._wh = dfem.Function(spaces.mixed)
        if initial_guess is not None:
            self._wh.x.array[:] = initial_guess.x.array
            self._wh.x.scatter_forward()
        self._apply_dirichlet(self._wh)

        self._residual, self._jacobian = self._build_forms()
        log_global(
            logger, logging.INFO, "Reactive base-flow assembler has been initialized."
        )

    @property
    def residual(self) -> dfem.Form:
        return self._residual

    @property
    def jacobian(self) -> dfem.Form:
        return self._jacobian

    @property
    def sol(self) -> dfem.Function:
        return self._wh

    @property
    def dirichlet_bcs(self) -> tuple[dfem.DirichletBC, ...]:
        return self._all_bcs

    @property
    def params(self) -> ReactiveParameters:
        return self._params

    def set_parameters(self, params: ReactiveParameters) -> None:
        """Change fk and ra in place, e.g. for continuation; pr is compiled into the forms and cannot change."""
        if params.pr != self._params.pr:
            raise ValueError("The Prandtl number cannot change after construction.")
        self._fk.value = Scalar(params.fk)
        self._buoyancy.value = Scalar(params.pr * params.ra)
        self._params = params
        self.clear_cache()

    def _build_forms(self) -> tuple[dfem.Form, dfem.Form]:
        w = split(self._wh)
        u, p, theta = w[VELOCITY], w[PRESSURE], w[TEMPERATURE]
        v, q, s = TestFunctions(self._spaces.mixed)
        re = 1.0 / self._params.pr

        form = (
            -VariationalForms.convection_shear(u, v, u)
            - VariationalForms.viscous(u, v, re)
            + VariationalForms.pressure_gradient(p, v)
            + VariationalForms.divergence(u, q)
            + ReactiveVariationalForms.buoyancy(theta, v, self._buoyancy)
            - VariationalForms.convection_shear(theta, s, u)
            - VariationalForms.stiffness(theta, s)
            + ReactiveVariationalForms.reaction(theta, s, self._fk)
        )
        return dfem.form(form, dtype=Scalar), dfem.form(
            derivative(form, self._wh), dtype=Scalar
        )

    def get_matrix_forms(
        self, *, key_jac: str | int | None = None, key_res: str | int | None = None
    ) -> tuple[iPETScMatrix, iPETScVector]:
        """Assemble the Jacobian and residual at the current solution."""
        key_jac = key_jac or f"jac_{id(self._jacobian)}"
        key_res = key_res or f"res_{id(self._residual)}"
        bcs = list(self.dirichlet_bcs)

        if key_jac not in self._mat_cache:
            A = assemble_matrix(self._jacobian, bcs=bcs)
            A.assemble()
            self._mat_cache[key_jac] = iPETScMatrix(A)

        if key_res not in self._vec_cache:
            b = assemble_vector(self._residual)
            dfem.apply_lifting(b.array, [self._jacobian], [bcs])
            self._apply_dirichlet(b)
            self._vec_cache[key_res] = iPETScVector(b)

        return self._mat_cache[key_jac], self._vec_cache[key_res]


class LinearizedReactiveAssembler(BaseAssembler):
    """Linear operator L and mass matrix M of the Boussinesq-reactive problem around a steady state."""

    def __init__(
        self,
        base_flow: dfem.Function,
        spaces: ReactiveFunctionSpaces,
        bcs: ReactiveBoundaryConditions,
        params: ReactiveParameters,
        *,
        tags: MeshTags | None = None,
    ) -> None:
        """Initialize."""
        if base_flow.function_space != spaces.mixed:
            raise ValueError("Base flow must be defined on the mixed function space.")
        super().__init__(spaces, bcs, tags=tags)
        self._all_bcs = tuple(bcs.all_dirichlet)
        self._params = params
        self._base_flow = base_flow

        _, self._dofs_u = spaces.mixed.sub(VELOCITY).collapse()
        _, self._dofs_p = spaces.mixed.sub(PRESSURE).collapse()
        _, self._dofs_t = spaces.mixed.sub(TEMPERATURE).collapse()
        log_global(logger, logging.INFO, "Initialized linearized reactive assembler.")

    @property
    def residual(self) -> dfem.Form:
        raise NotImplementedError("No residual form is defined for eigenproblems.")

    @property
    def jacobian(self) -> dfem.Form:
        raise NotImplementedError("No Jacobian form is defined for eigenproblems.")

    @property
    def sol(self) -> dfem.Function:
        raise NotImplementedError("No solution function is defined for eigenproblems.")

    @property
    def dirichlet_bcs(self) -> tuple[dfem.DirichletBC, ...]:
        return self._all_bcs

    @property
    def dofs(self) -> dict[str, int]:
        """Local number of velocity, pressure and temperature DOFs."""
        return {
            "velocity": len(self._dofs_u),
            "pressure": len(self._dofs_p),
            "temperature": len(self._dofs_t),
        }

    def linear_form(self) -> Form:
        """UFL form of L, the Jacobian of the steady residual at the base flow."""
        u_b, _, theta_b = split(self._base_flow)
        u, p, theta = TrialFunctions(self._spaces.mixed)
        v, q, s = TestFunctions(self._spaces.mixed)
        params = self._params
        re = 1.0 / params.pr

        return (
            -VariationalForms.convection_shear(u_b, v, u)
            - VariationalForms.convection_shear(u, v, u_b)
            - VariationalForms.viscous(u, v, re)
            + VariationalForms.pressure_gradient(p, v)
            + VariationalForms.divergence(u, q)
            + ReactiveVariationalForms.buoyancy(
                theta, v, _constant(self._spaces, params.pr * params.ra)
            )
            - VariationalForms.convection_shear(theta, s, u_b)
            - VariationalForms.convection_shear(theta_b, s, u)
            - VariationalForms.stiffness(theta, s)
            + ReactiveVariationalForms.linearized_reaction(
                theta, s, theta_b, _constant(self._spaces, params.fk)
            )
        )

    def mass_form(self) -> Form:
        """UFL form of M = diag(I, 0, I)."""
        u, _, theta = TrialFunctions(self._spaces.mixed)
        v, _, s = TestFunctions(self._spaces.mixed)
        return VariationalForms.mass(u, v) + VariationalForms.mass(theta, s)

    def assemble_linear_operator(self, *, key: str | int | None = None) -> iPETScMatrix:
        """Assemble L with unit diagonal on Dirichlet rows."""
        key = str(key or f"lin_reactive_{id(self)}")
        if key not in self._mat_cache:
            log_rank(logger, logging.DEBUG, "Assembling reactive linear operator.")
            mat = assemble_matrix(
                dfem.form(self.linear_form(), dtype=Scalar),
                bcs=list(self.dirichlet_bcs),
            )
            mat.assemble()
            self._mat_cache[key] = iPETScMatrix(mat)
        return self._mat_cache[key]

    def assemble_mass_matrix(self, *, key: str | int | None = None) -> iPETScMatrix:
        """Assemble M with zero diagonal on Dirichlet rows, so constrained DOFs map to infinite eigenvalues."""
        key = str(key or f"mass_reactive_{id(self)}")
        if key not in self._mat_cache:
            log_rank(logger, logging.DEBUG, "Assembling reactive mass matrix.")
            mat = assemble_matrix(
                dfem.form(self.mass_form(), dtype=Scalar),
                bcs=list(self.dirichlet_bcs),
                diagonal=0.0,
            )
            mat.assemble()
            self._mat_cache[key] = iPETScMatrix(mat)
        return self._mat_cache[key]

    def assemble_eigensystem(self) -> tuple[iPETScMatrix, iPETScMatrix]:
        """Assemble (L, M) for L x = sigma M x."""
        L = self.assemble_linear_operator()
        M = self.assemble_mass_matrix()
        log_rank(
            logger,
            logging.INFO,
            "Assembled reactive eigensystem: %s local DOFs.",
            self.dofs,
        )
        return L, M

    def get_matrix_forms(self) -> tuple[iPETScMatrix, iPETScMatrix]:
        """Return (L, M)."""
        return self.assemble_eigensystem()
