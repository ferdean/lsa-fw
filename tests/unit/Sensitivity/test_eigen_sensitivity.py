"""Tests for Sensitivity.eigen_sensitivity."""

from dataclasses import dataclass

import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse as sp
from petsc4py import PETSc

from config import BoundaryConditionsConfig
from FEM.bcs import BoundaryConditions, BoundaryConditionType, define_bcs
from FEM.operators import LinearizedNavierStokesAssembler
from FEM.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from FEM.utils import iPETScMatrix
from Meshing.core import Mesher
from Meshing.utils import Shape, iCellType
from Sensitivity import EigenSensitivitySolver
from Solver.baseflow import BaseFlowSolver

complex_only = pytest.mark.skipif(
    not np.issubdtype(PETSc.ScalarType, np.complexfloating),
    reason="Complex-valued PETSc build required",
)

_RE = 20.0
_DRE = 1e-2
_LENGTH = 2.0


@dataclass(frozen=True)
class Channel:
    mesher: Mesher
    spaces: FunctionSpaces
    bcs: BoundaryConditions
    perturbation_bcs: BoundaryConditions


def _markers(x: np.ndarray) -> int:
    if np.isclose(x[0], 0.0):
        return 1
    if np.isclose(x[0], _LENGTH):
        return 2
    return 3


def _bcs(
    mesher: Mesher, spaces: FunctionSpaces, inflow: float, pressure_outlet: bool
) -> BoundaryConditions:
    configs = [
        BoundaryConditionsConfig(
            marker=3, type=BoundaryConditionType.DIRICHLET_VELOCITY, value=(0.0, 0.0)
        ),
        BoundaryConditionsConfig(
            marker=1,
            type=BoundaryConditionType.DIRICHLET_VELOCITY,
            value=(inflow, 0.0),
        ),
    ]
    if pressure_outlet:
        configs.append(
            BoundaryConditionsConfig(
                marker=2, type=BoundaryConditionType.DIRICHLET_PRESSURE, value=0.0
            )
        )
    return define_bcs(mesher, spaces, configs)


@pytest.fixture(
    scope="module", params=[False, True], ids=["natural-outlet", "pressure-outlet"]
)
def channel(request: pytest.FixtureRequest) -> Channel:
    """Developing channel flow behind a plug inflow; the pressure outlet adds the viscous outlet term."""
    mesher = Mesher(
        shape=Shape.BOX,
        n=(10, 5),
        cell_type=iCellType.TRIANGLE,
        domain=((0.0, 0.0), (_LENGTH, 1.0)),
    )
    mesher.generate()
    mesher.mark_boundary_facets(_markers)
    spaces = define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)
    return Channel(
        mesher,
        spaces,
        _bcs(mesher, spaces, 1.0, request.param),
        _bcs(mesher, spaces, 0.0, request.param),
    )


def _dense(mat: iPETScMatrix) -> np.ndarray:
    indptr, indices, values = mat.raw.getValuesCSR()
    n = mat.raw.getSize()[0]
    return sp.csr_matrix((values, indices, indptr), shape=(n, n)).toarray()


def _system(channel: Channel, re: float):
    base_flow = BaseFlowSolver(
        channel.spaces, re=re, bcs=channel.bcs, tags=channel.mesher.facet_tags
    ).solve(tol=1e-11)
    A, M = LinearizedNavierStokesAssembler(
        base_flow,
        channel.spaces,
        re,
        bcs=channel.perturbation_bcs,
        tags=channel.mesher.facet_tags,
    ).assemble_eigensystem()
    return base_flow, A, M


def _spectrum(A: iPETScMatrix, M: iPETScMatrix) -> np.ndarray:
    eigs = sla.eigvals(_dense(A), _dense(M))
    finite = np.isfinite(eigs) & (np.abs(eigs) < 1e6)
    return eigs[finite & ~np.isclose(eigs, 1.0)]


def _nearest(eigs: np.ndarray, target: complex) -> complex:
    return complex(eigs[np.argmin(np.abs(eigs - target))])


@complex_only
def test_sensitivity_matches_finite_difference(channel: Channel) -> None:
    """d sigma / d Re from the adjoint formula matches a central difference of the eigenvalue."""
    base_flow, A, M = _system(channel, _RE)
    eigs = _spectrum(A, M)
    oscillatory = eigs[eigs.imag > 1e-3]
    sigma = complex(oscillatory[np.argmax(oscillatory.real)])

    solver = EigenSensitivitySolver(
        channel.spaces,
        channel.bcs,
        base_flow,
        _RE,
        A=A,
        M=M,
        tags=channel.mesher.facet_tags,
        target=sigma,
        tol_direct=1e-12,
        tol_adjoint=1e-12,
    )
    d_sigma = solver.evaluate(target=sigma)

    sigma_plus = _nearest(_spectrum(*_system(channel, _RE + _DRE)[1:]), sigma)
    sigma_minus = _nearest(_spectrum(*_system(channel, _RE - _DRE)[1:]), sigma)
    d_sigma_fd = (sigma_plus - sigma_minus) / (2 * _DRE)

    assert abs(d_sigma - d_sigma_fd) <= 1e-5 * abs(d_sigma_fd)
