"""LSA-FW reactive boundary conditions for the closed cavity.

The cavity [x0, x1] x [y0, y1] has isothermal (theta = 0) bottom and top walls and adiabatic side walls. Each pair
is either no-slip or free-slip (zero normal velocity, zero tangential pseudo-traction). The pressure is pinned at the
lower left corner, since a closed cavity fixes it only up to a constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum, auto

import dolfinx.fem as dfem
import numpy as np

from FEM.bcs import BoundaryConditions
from FEM.utils import Scalar
from Meshing.core import Mesher

from .spaces import PRESSURE, TEMPERATURE, VELOCITY, ReactiveFunctionSpaces


class CavityWall(IntEnum):
    """Facet markers of the cavity walls."""

    BOTTOM = 1
    RIGHT = 2
    TOP = 3
    LEFT = 4


class WallSlip(StrEnum):
    """Velocity condition on a pair of walls."""

    NO_SLIP = auto()
    FREE_SLIP = auto()


@dataclass
class ReactiveBoundaryConditions(BoundaryConditions):
    """Flow boundary conditions plus temperature Dirichlet conditions and a pressure pin."""

    temperature: list[tuple[int, dfem.DirichletBC]] = field(default_factory=list)
    """Strong temperature Dirichlet BCs."""
    pressure_pin: list[dfem.DirichletBC] = field(default_factory=list)
    """Point Dirichlet BC that fixes the pressure constant."""

    @property
    def all_dirichlet(self) -> list[dfem.DirichletBC]:
        """Every strong BC of the mixed problem."""
        return [
            *(bc for _, bc in self.velocity),
            *(bc for _, bc in self.pressure),
            *(bc for _, bc in self.temperature),
            *self.pressure_pin,
        ]


def mark_cavity(mesher: Mesher, *, tol: float = 1e-10) -> None:
    """Tag the cavity walls with `CavityWall` markers."""
    (x0, y0), (x1, y1) = (mesher.domain[0][:2], mesher.domain[1][:2])

    def marker(p: np.ndarray) -> int:
        if np.isclose(p[1], y0, atol=tol):
            return CavityWall.BOTTOM
        if np.isclose(p[1], y1, atol=tol):
            return CavityWall.TOP
        if np.isclose(p[0], x1, atol=tol):
            return CavityWall.RIGHT
        if np.isclose(p[0], x0, atol=tol):
            return CavityWall.LEFT
        raise ValueError(f"Facet midpoint {p} is not on the cavity boundary.")

    mesher.mark_boundary_facets(marker)


def define_cavity_bcs(
    mesher: Mesher,
    spaces: ReactiveFunctionSpaces,
    *,
    side_walls: WallSlip = WallSlip.NO_SLIP,
    horizontal_walls: WallSlip = WallSlip.NO_SLIP,
) -> ReactiveBoundaryConditions:
    """Build the boundary conditions of the cavity; `mark_cavity` must have tagged the mesh."""
    tags = mesher.facet_tags
    if tags is None:
        raise ValueError("Mesh boundaries are not tagged; call mark_cavity first.")

    mixed = spaces.mixed
    fdim = mixed.mesh.topology.dim - 1
    bcs = ReactiveBoundaryConditions(
        velocity=[],
        pressure=[],
        velocity_neumann=[],
        pressure_neumann=[],
        robin_data=[],
        velocity_periodic_map=[],
        pressure_periodic_map=[],
    )

    zero_velocity = dfem.Function(spaces.velocity)
    zero_temperature = dfem.Function(spaces.temperature)
    walls = (
        ((CavityWall.BOTTOM, CavityWall.TOP), horizontal_walls, 1),
        ((CavityWall.LEFT, CavityWall.RIGHT), side_walls, 0),
    )
    for markers, slip, normal in walls:
        for wall in markers:
            facets = tags.find(wall)
            if slip is WallSlip.NO_SLIP:
                bc = _sub_dirichlet(mixed.sub(VELOCITY), zero_velocity, fdim, facets)
            else:
                bc = _component_zero(mixed.sub(VELOCITY).sub(normal), fdim, facets)
            bcs.velocity.append((wall, bc))

    for wall in (CavityWall.BOTTOM, CavityWall.TOP):
        bc = _sub_dirichlet(
            mixed.sub(TEMPERATURE), zero_temperature, fdim, tags.find(wall)
        )
        bcs.temperature.append((wall, bc))

    bcs.pressure_pin.append(_corner_pin(spaces, mesher.domain[0]))
    return bcs


def _sub_dirichlet(
    subspace: dfem.FunctionSpace, value: dfem.Function, fdim: int, facets: np.ndarray
) -> dfem.DirichletBC:
    dofs = dfem.locate_dofs_topological((subspace, value.function_space), fdim, facets)
    return dfem.dirichletbc(value, dofs, subspace)


def _component_zero(
    subspace: dfem.FunctionSpace, fdim: int, facets: np.ndarray
) -> dfem.DirichletBC:
    dofs = dfem.locate_dofs_topological(subspace, fdim, facets)
    return dfem.dirichletbc(dfem.Constant(subspace.mesh, Scalar(0.0)), dofs, subspace)


def _corner_pin(
    spaces: ReactiveFunctionSpaces, corner: tuple[float, ...]
) -> dfem.DirichletBC:
    subspace = spaces.mixed.sub(PRESSURE)
    value = dfem.Function(spaces.pressure)
    dofs = dfem.locate_dofs_geometrical(
        (subspace, spaces.pressure),
        lambda x: np.isclose(x[0], corner[0]) & np.isclose(x[1], corner[1]),
    )
    return dfem.dirichletbc(value, dofs, subspace)
