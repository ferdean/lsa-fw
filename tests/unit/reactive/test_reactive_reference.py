"""Tests for reactive.reference (numpy and scipy only)."""

import math

import numpy as np
import pytest

from reactive.reference import (
    FK_CRITICAL,
    ConductionState,
    box_spectrum,
    coupled_spectrum,
    critical_rayleigh,
    critical_rayleigh_layer,
    thermal_spectrum,
)


def test_slab_critical_parameter() -> None:
    assert FK_CRITICAL == pytest.approx(0.878458, abs=1e-6)
    assert ConductionState.from_fk(FK_CRITICAL).theta_max == pytest.approx(
        1.186842, abs=1e-5
    )


def test_conduction_state_solves_slab_equation() -> None:
    state = ConductionState.from_fk(0.6)
    y = np.linspace(-1.0, 1.0, 2001)
    h = y[1] - y[0]
    theta = state.theta(y)
    residual = (theta[2:] - 2 * theta[1:-1] + theta[:-2]) / h**2 + 0.6 * np.exp(
        theta[1:-1]
    )
    assert np.max(np.abs(residual)) < 1e-5
    assert theta[0] == pytest.approx(0.0, abs=1e-14)


def test_thermal_spectrum_cold_limit() -> None:
    sigma = thermal_spectrum(0.0, num=2)
    assert sigma.real == pytest.approx([-(math.pi**2) / 4, -(math.pi**2)], rel=1e-10)


def test_thermal_eigenvalue_vanishes_at_explosion_limit() -> None:
    assert thermal_spectrum(0.6)[0].real < 0.0
    assert abs(thermal_spectrum(FK_CRITICAL * (1 - 1e-8))[0]) < 1e-2


def test_rayleigh_benard_rigid_rigid() -> None:
    n = 60
    ra = 1707.762 / 16.0
    sigma = coupled_spectrum(0.0, ra, 1.0, 3.117 / 2.0, n=n, dtheta=-np.ones(n + 1))
    assert abs(sigma[0]) < 1e-4


def test_small_fk_limit_is_internally_heated_layer() -> None:
    ra, k = critical_rayleigh_layer(1e-3)
    assert 32.0 * ra * 1e-3 == pytest.approx(37300.0, rel=5e-3)
    assert 2.0 * k == pytest.approx(4.0, abs=0.01)


def test_rayleigh_benard_stress_free() -> None:
    n = 60
    k = math.pi / (2.0 * math.sqrt(2.0))
    ra = 27.0 * math.pi**4 / 4.0 / 16.0
    sigma = coupled_spectrum(
        0.0, ra, 1.0, k, n=n, dtheta=-np.ones(n + 1), stress_free=True
    )
    assert abs(sigma[0]) < 1e-6


def test_small_fk_limit_stress_free_layer() -> None:
    ra, _ = critical_rayleigh_layer(1e-3, stress_free=True)
    assert ra * 1e-3 / 2.0 == pytest.approx(265.5, rel=5e-3)


def test_onset_is_stationary() -> None:
    ra = critical_rayleigh(0.6, math.pi / 2)
    sigma = coupled_spectrum(0.6, ra, 1.0, math.pi / 2)[0]
    assert ra == pytest.approx(1237.913, rel=1e-6)
    assert abs(sigma) < 1e-6


def test_box_spectrum_at_zero_rayleigh_is_shifted_thermal_spectrum() -> None:
    sigma0 = thermal_spectrum(0.6)[0].real
    sigma = box_spectrum(0.6, 0.0, 1.0).real
    assert sigma[0] == pytest.approx(sigma0)
    assert np.any(np.isclose(sigma, sigma0 - (math.pi / 2) ** 2, atol=1e-8))
