"""LSA-FW reactive cavity case: mesh, steady state and leading eigenvalues.

The cavity is [0, w] x [0, 2] in half-height units, so the layer of `reactive.reference` is y - 1. The steady state is
reached by Newton continuation in fk from the cold state; a vortex seed in the initial guess selects the convective
branch above the onset of convection.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import dolfinx.fem as dfem
import numpy as np

from fem.utils import Scalar, iComplexPETScVector
from lib.loggingutils import log_global
from meshing.core import Mesher
from meshing.utils import Shape, iCellType
from solver.eigen import EigensolverConfig, EigenSolver
from solver.nonlinear import NewtonSolver
from solver.utils import PreconditionerType, iEpsProblemType, iSTType

from .bcs import ReactiveBoundaryConditions, WallSlip, define_cavity_bcs, mark_cavity
from .operators import (
    LinearizedReactiveAssembler,
    ReactiveBaseFlowAssembler,
    ReactiveParameters,
)
from .spaces import (
    TEMPERATURE,
    VELOCITY,
    ReactiveFunctionSpaces,
    define_reactive_spaces,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CavityConfig:
    """Discretisation and walls of the cavity."""

    cells: int = 32
    """Cells per unit length (structured triangles)."""
    width: float = 2.0
    """Cavity width; the height is 2."""
    side_walls: WallSlip = WallSlip.NO_SLIP
    """Velocity condition on the adiabatic side walls."""
    horizontal_walls: WallSlip = WallSlip.NO_SLIP
    """Velocity condition on the isothermal bottom and top walls."""


@dataclass(frozen=True)
class Cavity:
    """Mesh, spaces and boundary conditions of a cavity."""

    mesher: Mesher
    spaces: ReactiveFunctionSpaces
    bcs: ReactiveBoundaryConditions


@dataclass(frozen=True)
class EigenResult:
    """Leading eigenvalues of a steady state, sorted by decreasing real part."""

    params: ReactiveParameters
    sigma: np.ndarray
    theta_max: float
    velocity_max: float


def build_cavity(cfg: CavityConfig) -> Cavity:
    """Mesh the cavity and define its spaces and boundary conditions."""
    n = (max(1, round(cfg.cells * cfg.width)), 2 * cfg.cells)
    mesher = Mesher(
        shape=Shape.BOX,
        n=n,
        cell_type=iCellType.TRIANGLE,
        domain=((0.0, 0.0), (cfg.width, 2.0)),
    )
    mesher.generate()
    mark_cavity(mesher)
    spaces = define_reactive_spaces(mesher.mesh)
    bcs = define_cavity_bcs(
        mesher, spaces, side_walls=cfg.side_walls, horizontal_walls=cfg.horizontal_walls
    )
    return Cavity(mesher=mesher, spaces=spaces, bcs=bcs)


def vortex_seed(
    spaces: ReactiveFunctionSpaces, width: float, amplitude: float
) -> dfem.Function:
    """Initial guess with one clockwise roll, stream function amplitude * sin(pi x / w) sin(pi y / 2)."""
    w0 = dfem.Function(spaces.mixed)
    kx, ky = math.pi / width, math.pi / 2.0

    def velocity(x: np.ndarray) -> np.ndarray:
        return amplitude * np.vstack(
            (
                ky * np.sin(kx * x[0]) * np.cos(ky * x[1]),
                -kx * np.cos(kx * x[0]) * np.sin(ky * x[1]),
            )
        )

    w0.sub(VELOCITY).interpolate(velocity)
    w0.x.scatter_forward()
    return w0


def solve_steady_state(
    cavity: Cavity,
    params: ReactiveParameters,
    *,
    steps: int = 4,
    initial_guess: dfem.Function | None = None,
    tol: float = 1e-10,
) -> dfem.Function:
    """Newton continuation in fk over `steps` equal increments up to params.fk."""
    assembler = ReactiveBaseFlowAssembler(
        cavity.spaces,
        cavity.bcs,
        ReactiveParameters(fk=params.fk / steps, ra=params.ra, pr=params.pr),
        tags=cavity.mesher.facet_tags,
        initial_guess=initial_guess,
    )
    newton = NewtonSolver(assembler)
    for i in range(1, steps + 1):
        assembler.set_parameters(
            ReactiveParameters(fk=params.fk * i / steps, ra=params.ra, pr=params.pr)
        )
        newton.solve(tol=tol)
        log_global(
            logger,
            logging.INFO,
            "Steady state at fk = %.4f, ra = %.2f.",
            params.fk * i / steps,
            params.ra,
        )
    return assembler.sol


def field_max(state: dfem.Function, index: int) -> float:
    """Largest nodal magnitude of one sub-field (local to this rank)."""
    sub = state.sub(index).collapse()
    values = np.abs(sub.x.array.reshape(-1, sub.function_space.dofmap.index_map_bs))
    return float(np.max(np.linalg.norm(values, axis=1))) if values.size else 0.0


def leading_eigenpairs(
    cavity: Cavity,
    state: dfem.Function,
    params: ReactiveParameters,
    *,
    num: int = 6,
    target: float = 0.5,
    atol: float = 1e-10,
) -> list[tuple[complex, iComplexPETScVector]]:
    """Shift-invert (MUMPS LU) eigenpairs of L x = sigma M x nearest to the target, by decreasing real part."""
    assembler = LinearizedReactiveAssembler(
        state, cavity.spaces, cavity.bcs, params, tags=cavity.mesher.facet_tags
    )
    L, M = assembler.assemble_eigensystem()

    solver = EigenSolver(
        L,
        M,
        EigensolverConfig(num_eig=num, problem_type=iEpsProblemType.GNHEP, atol=atol),
        check_hermitian=False,
    )
    solver.solver.set_st_type(iSTType.SINVERT)
    solver.solver.set_target(Scalar(target))
    solver.solver.set_st_pc_type(PreconditionerType.LU)
    solver.solver.raw.getST().getKSP().getPC().setFactorSolverType("mumps")
    pairs = [(complex(value), vector) for value, vector in solver.solve()]
    return sorted(pairs, key=lambda pair: -pair[0].real)


def leading_eigenvalues(
    cavity: Cavity,
    state: dfem.Function,
    params: ReactiveParameters,
    *,
    num: int = 6,
    target: float = 0.5,
    atol: float = 1e-10,
) -> EigenResult:
    """Eigenvalues of `leading_eigenpairs` with the size of the steady state."""
    pairs = leading_eigenpairs(cavity, state, params, num=num, target=target, atol=atol)
    return EigenResult(
        params=params,
        sigma=np.array([value for value, _ in pairs]),
        theta_max=field_max(state, TEMPERATURE),
        velocity_max=field_max(state, VELOCITY),
    )
