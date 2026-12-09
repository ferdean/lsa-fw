"""Tests for the Reactive assemblers and the cavity case (DOLFINx)."""

import math

import dolfinx.fem as dfem
import numpy as np
import pytest

from fem.utils import iPETScMatrix
from reactive.bcs import WallSlip
from reactive.cavity import (
    Cavity,
    CavityConfig,
    build_cavity,
    leading_eigenvalues,
    solve_steady_state,
)
from reactive.operators import (
    LinearizedReactiveAssembler,
    ReactiveBaseFlowAssembler,
    ReactiveParameters,
)
from reactive.reference import ConductionState, box_spectrum
from reactive.spaces import PRESSURE, TEMPERATURE, VELOCITY

_PARAMS = ReactiveParameters(fk=0.6, ra=1500.0, pr=1.0)


@pytest.fixture(scope="module")
def free_slip() -> Cavity:
    """Coarse cavity with free-slip side walls."""
    return build_cavity(CavityConfig(cells=8, side_walls=WallSlip.FREE_SLIP))


@pytest.fixture(scope="module")
def no_slip() -> Cavity:
    """Coarse cavity with no-slip side walls."""
    return build_cavity(CavityConfig(cells=6, side_walls=WallSlip.NO_SLIP))


@pytest.fixture(scope="module")
def conduction(free_slip: Cavity) -> dfem.Function:
    """Steady conduction state at fk = 0.6."""
    return solve_steady_state(free_slip, _PARAMS, steps=2)


def _smooth_state(cavity: Cavity) -> dfem.Function:
    state = dfem.Function(cavity.spaces.mixed)
    state.sub(VELOCITY).interpolate(
        lambda x: np.vstack(
            (np.sin(math.pi * x[0] / 2) * x[1], np.cos(x[0]) * x[1] * (2 - x[1]))
        )
    )
    state.sub(TEMPERATURE).interpolate(
        lambda x: 0.3 * np.sin(math.pi * x[1] / 2) * (1 + 0.2 * x[0])
    )
    state.x.scatter_forward()
    return state


def test_mixed_space_has_three_fields(free_slip: Cavity) -> None:
    spaces = free_slip.spaces
    assert spaces.mixed.num_sub_spaces == 3
    assert spaces.temperature.ufl_element().degree == 2
    assert spaces.mixed.sub(PRESSURE).ufl_element().degree == 1


@pytest.mark.parametrize("side_walls", list(WallSlip))
@pytest.mark.parametrize("horizontal_walls", list(WallSlip))
def test_cavity_bcs(side_walls: WallSlip, horizontal_walls: WallSlip) -> None:
    cfg = CavityConfig(
        cells=4, side_walls=side_walls, horizontal_walls=horizontal_walls
    )
    bcs = build_cavity(cfg).bcs
    assert len(bcs.velocity) == 4
    assert len(bcs.temperature) == 2
    assert len(bcs.pressure_pin) == 1
    assert len(bcs.all_dirichlet) == 7


def test_linear_operator_is_newton_jacobian(no_slip: Cavity) -> None:
    params = ReactiveParameters(fk=0.5, ra=300.0, pr=0.7)
    base = ReactiveBaseFlowAssembler(
        no_slip.spaces, no_slip.bcs, params, initial_guess=_smooth_state(no_slip)
    )
    jacobian, _ = base.get_matrix_forms()
    linear = LinearizedReactiveAssembler(
        base.sol, no_slip.spaces, no_slip.bcs, params
    ).assemble_linear_operator()
    difference = jacobian - linear
    assert difference.norm < 1e-10 * jacobian.norm


def test_mass_matrix_has_no_pressure_and_no_constrained_rows(
    free_slip: Cavity, conduction: dfem.Function
) -> None:
    assembler = LinearizedReactiveAssembler(
        conduction, free_slip.spaces, free_slip.bcs, _PARAMS
    )
    mass = assembler.assemble_mass_matrix()
    _, dofs_p = free_slip.spaces.mixed.sub(PRESSURE).collapse()
    for row in dofs_p[:20]:
        _, values = mass.get_row(int(row))
        assert np.allclose(values, 0.0)
    constrained = np.concatenate(
        [bc.dof_indices()[0] for bc in free_slip.bcs.all_dirichlet]
    )
    for row in constrained[:20]:
        assert mass.get_value(int(row), int(row)) == pytest.approx(0.0)
    assert isinstance(mass, iPETScMatrix)


def test_conduction_state_matches_slab(
    free_slip: Cavity, conduction: dfem.Function
) -> None:
    theta = conduction.sub(TEMPERATURE).collapse()
    exact = dfem.Function(theta.function_space)
    state = ConductionState.from_fk(_PARAMS.fk)
    exact.interpolate(lambda x: state.theta(x[1] - 1.0))
    assert np.max(np.abs(theta.x.array - exact.x.array)) < 1e-3
    velocity = conduction.sub(VELOCITY).collapse()
    assert np.max(np.abs(velocity.x.array)) < 2e-5 * _PARAMS.pr * _PARAMS.ra


def test_free_slip_spectrum_matches_reference(
    free_slip: Cavity, conduction: dfem.Function
) -> None:
    result = leading_eigenvalues(free_slip, conduction, _PARAMS, num=4, target=0.5)
    expected = box_spectrum(_PARAMS.fk, _PARAMS.ra, _PARAMS.pr, num=3).real
    assert result.sigma[:3].real == pytest.approx(expected, abs=2e-2)
    assert np.allclose(result.sigma[:3].imag, 0.0, atol=1e-8)


def test_stress_free_spectrum_matches_reference() -> None:
    cavity = build_cavity(
        CavityConfig(
            cells=8, side_walls=WallSlip.FREE_SLIP, horizontal_walls=WallSlip.FREE_SLIP
        )
    )
    params = ReactiveParameters(fk=0.4, ra=1200.0)
    state = solve_steady_state(cavity, params, steps=2)
    result = leading_eigenvalues(cavity, state, params, num=4, target=0.5)
    expected = box_spectrum(
        params.fk, params.ra, params.pr, num=3, stress_free=True
    ).real
    assert result.sigma[:3].real == pytest.approx(expected, abs=2e-2)


def test_thermal_mode_is_independent_of_side_walls(no_slip: Cavity) -> None:
    params = ReactiveParameters(fk=0.8, ra=0.0)
    state = solve_steady_state(no_slip, params, steps=3)
    result = leading_eigenvalues(no_slip, state, params, num=2, target=0.0)
    assert result.sigma[0].real == pytest.approx(
        box_spectrum(0.8, 0.0, 1.0)[0].real, abs=1e-2
    )
