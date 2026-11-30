"""Tests for Solver.resolvent."""

from typing import Callable

import dolfinx.fem as dfem
import numpy as np
import pytest
import scipy.linalg as sla
from petsc4py import PETSc

from config import BoundaryConditionsConfig
from FEM.bcs import BoundaryConditions, BoundaryConditionType, define_bcs
from FEM.operators import LinearizedNavierStokesAssembler
from FEM.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from FEM.utils import iPETScMatrix
from Meshing.core import Mesher
from Meshing.utils import Shape, iCellType
from Solver.resolvent import ResolventConfig, ResolventResult, ResolventSolver

_complex_build = np.issubdtype(PETSc.ScalarType, np.complexfloating)

complex_only = pytest.mark.skipif(
    not _complex_build, reason="Complex-valued PETSc build required"
)

real_only = pytest.mark.skipif(
    _complex_build, reason="Real-valued PETSc build required"
)

_OMEGA = 0.5
_CONFIG = ResolventConfig(num_svd=3, omega_grid=(_OMEGA,), atol=1e-12)

Channel = tuple[Mesher, FunctionSpaces, BoundaryConditions]


def _channel_markers(x: np.ndarray) -> int:
    if np.isclose(x[0], 0.0):
        return 1
    if np.isclose(x[0], 1.0):
        return 2
    return 3


@pytest.fixture(scope="module")
def channel() -> Channel:
    """Unit square with no-slip inlet and walls and a natural outlet at x = 1."""
    mesher = Mesher(shape=Shape.UNIT_SQUARE, n=(8, 8), cell_type=iCellType.TRIANGLE)
    mesher.generate()
    mesher.mark_boundary_facets(_channel_markers)
    spaces = define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)
    configs = [
        BoundaryConditionsConfig(
            marker=marker,
            type=BoundaryConditionType.DIRICHLET_VELOCITY,
            value=(0.0, 0.0),
        )
        for marker in (1, 3)
    ]
    return mesher, spaces, define_bcs(mesher, spaces, configs)


def _operators(
    channel: Channel, re: float, velocity: Callable[[np.ndarray], np.ndarray]
) -> tuple[iPETScMatrix, iPETScMatrix]:
    mesher, spaces, bcs = channel
    space, dofs = spaces.mixed.sub(0).collapse()
    u = dfem.Function(space)
    u.interpolate(velocity)
    base_flow = dfem.Function(spaces.mixed)
    base_flow.x.array[dofs] = u.x.array
    assembler = LinearizedNavierStokesAssembler(
        base_flow, spaces, re, bcs=bcs, tags=mesher.facet_tags
    )
    return assembler.assemble_eigensystem()


def _rest(x: np.ndarray) -> np.ndarray:
    return np.zeros((2, x.shape[1]))


def _poiseuille(x: np.ndarray) -> np.ndarray:
    return np.stack((4.0 * x[1] * (1.0 - x[1]), np.zeros(x.shape[1])))


def _dirichlet_dofs(channel: Channel) -> np.ndarray:
    _, _, bcs = channel
    return np.concatenate([bc.dof_indices()[0] for _, bc in bcs.velocity])


def _free_velocity_dofs(channel: Channel) -> np.ndarray:
    _, spaces, _ = channel
    _, velocity = spaces.mixed.sub(0).collapse()
    return np.setdiff1d(velocity, _dirichlet_dofs(channel))


def _dense(mat: iPETScMatrix) -> np.ndarray:
    return mat.as_scipy_array().toarray()


@real_only
def test_requires_complex_build() -> None:
    """Test that the solver refuses the real build."""
    eye = iPETScMatrix.from_matrix(np.eye(2))
    with pytest.raises(RuntimeError):
        ResolventSolver(eye, eye)


@complex_only
def test_stokes_gains_are_inverse_distances_to_spectrum(channel: Channel) -> None:
    """Test the energy norm on a normal operator, where sigma_k = 1 / |i omega - lambda_k|."""
    L, M = _operators(channel, 1.0, _rest)
    result = ResolventSolver(L, M, _CONFIG).solve()[0]

    keep = np.setdiff1d(np.arange(L.shape[0]), _dirichlet_dofs(channel))
    L_dense, M_dense = _dense(L), _dense(M)
    eigenvalues = sla.eig(
        L_dense[np.ix_(keep, keep)], M_dense[np.ix_(keep, keep)], right=False
    )
    eigenvalues = eigenvalues[np.isfinite(eigenvalues)]
    distances = np.sort(np.abs(1j * _OMEGA - eigenvalues))[: _CONFIG.num_svd]

    assert result.gains == pytest.approx(1.0 / distances, rel=1e-8)


@complex_only
def test_triplets_match_dense_svd(channel: Channel) -> None:
    """Test gains, forcings and responses against a dense energy-norm SVD."""
    L, M = _operators(channel, 20.0, _poiseuille)
    result: ResolventResult = ResolventSolver(L, M, _CONFIG).solve()[0]

    free = _free_velocity_dofs(channel)
    L_dense, M_dense = _dense(L), _dense(M)
    Q = M_dense[np.ix_(free, free)]
    forcing_to_state = np.zeros((L.shape[0], free.size), dtype=complex)
    forcing_to_state[free] = Q
    R = np.linalg.solve(1j * _OMEGA * M_dense - L_dense, forcing_to_state)[free]
    W = np.linalg.cholesky(Q).conj().T
    expected = np.linalg.svd(W @ R @ np.linalg.inv(W), compute_uv=False)

    assert result.gains == pytest.approx(expected[: _CONFIG.num_svd], rel=1e-8)

    fixed = np.setdiff1d(np.arange(L.shape[0]), free)
    for gain, forcing, response in zip(result.gains, result.forcings, result.responses):
        f, u = forcing.as_array(), response.as_array()
        assert np.all(f[fixed] == 0) and np.all(u[fixed] == 0)
        f, u = f[free], u[free]
        assert np.vdot(f, Q @ f).real == pytest.approx(1.0)
        assert np.vdot(u, Q @ u).real == pytest.approx(1.0)
        assert np.allclose(R @ f, gain * u, atol=1e-8 * gain)
