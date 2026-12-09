"""LSA-FW reactive function spaces.

Taylor-Hood velocity and pressure as in `fem.spaces`, plus a temperature space of the velocity degree.
"""

from __future__ import annotations

from dataclasses import dataclass

import dolfinx.mesh as dmesh
from basix.ufl import element, mixed_element
from dolfinx.fem import FunctionSpace, functionspace

from fem.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from fem.utils import iElementFamily
from meshing.utils import iCellType

VELOCITY: int = 0
PRESSURE: int = 1
TEMPERATURE: int = 2


@dataclass(frozen=True)
class ReactiveFunctionSpaces(FunctionSpaces):
    """Function spaces of the Boussinesq-reactive problem; `mixed` holds (velocity, pressure, temperature)."""

    temperature: FunctionSpace
    """Temperature function space."""


def define_reactive_spaces(
    mesh: dmesh.Mesh, *, temperature_degree: int = 2
) -> ReactiveFunctionSpaces:
    """Define Taylor-Hood (P2-P1) flow spaces and a continuous Lagrange temperature space."""
    flow = define_spaces(mesh, FunctionSpaceType.TAYLOR_HOOD)
    cell = iCellType.from_dolfinx(mesh.topology.cell_type).to_basix()
    temperature = functionspace(
        mesh,
        element(
            family=iElementFamily.LAGRANGE.to_dolfinx(),
            cell=cell,
            degree=temperature_degree,
        ),
    )
    mixed = functionspace(
        mesh,
        mixed_element(
            [
                flow.velocity.ufl_element(),
                flow.pressure.ufl_element(),
                temperature.ufl_element(),
            ]
        ),
    )
    return ReactiveFunctionSpaces(
        velocity=flow.velocity,
        pressure=flow.pressure,
        mixed=mixed,
        temperature=temperature,
    )
