"""LSA-FW reactive reference solutions.

One-dimensional Chebyshev collocation reference for the conduction state of the thermal explosion problem in a layer
-1 <= y <= 1 with isothermal (theta = 0) walls that are no-slip or stress-free. The conduction state is the exact slab
solution

    theta_0(y) = 2 ln(cosh(b) / cosh(b y)),    fk = 2 b^2 / cosh(b)^2,

and perturbations proportional to cos(k x) obey, in thermal units,

    sigma Phi = (D^2 - k^2) Phi + fk exp(theta_0) Phi - theta_0' V,
    sigma (D^2 - k^2) V = pr (D^2 - k^2)^2 V - pr ra k^2 Phi,

with Phi = V = 0 and DV = 0 (no-slip) or D^2 V = 0 (stress-free) at y = +-1. In a box of width w with adiabatic,
free-slip side walls the two-dimensional spectrum is the union of these spectra over k = n pi / w, n = 0, 1, 2, ...,
where n = 0 contains the thermal modes only. Those thermal modes are also exact eigenmodes of the box with no-slip side
walls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from scipy.linalg import eig
from scipy.optimize import brentq, minimize_scalar

_B_CRITICAL: Final[float] = 1.1996786402577338
"""Root of b tanh(b) = 1, where fk(b) = 2 b^2 / cosh(b)^2 has its maximum."""

FK_CRITICAL: Final[float] = 2.0 * _B_CRITICAL**2 / math.cosh(_B_CRITICAL) ** 2
"""Critical Frank-Kamenetskii parameter of the slab, half-width scaling (0.87846)."""


@dataclass(frozen=True)
class ConductionState:
    """Exact lower-branch conduction state of the slab."""

    fk: float
    """Frank-Kamenetskii parameter."""
    b: float
    """Shape parameter, 0 <= b <= b_cr."""

    @classmethod
    def from_fk(cls, fk: float) -> ConductionState:
        """Return the lower-branch state for 0 <= fk <= FK_CRITICAL."""
        if not 0.0 <= fk <= FK_CRITICAL:
            raise ValueError(f"fk must lie in [0, {FK_CRITICAL:.5f}], got {fk}.")
        if fk == 0.0:
            return cls(fk=0.0, b=0.0)
        b = brentq(lambda b: 2.0 * b * b / math.cosh(b) ** 2 - fk, 0.0, _B_CRITICAL)
        return cls(fk=fk, b=b)

    def theta(self, y: np.ndarray) -> np.ndarray:
        """Temperature, y in [-1, 1]."""
        return 2.0 * np.log(np.cosh(self.b) / np.cosh(self.b * y))

    def dtheta(self, y: np.ndarray) -> np.ndarray:
        """Temperature gradient d theta / dy."""
        return -2.0 * self.b * np.tanh(self.b * y)

    @property
    def theta_max(self) -> float:
        """Centre temperature."""
        return float(2.0 * np.log(np.cosh(self.b)))


def chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the Chebyshev differentiation matrix and the n + 1 Gauss-Lobatto points (Trefethen 2000, cheb.m)."""
    y = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.hstack([2.0, np.ones(n - 1), 2.0]) * (-1.0) ** np.arange(n + 1)
    dy = y[:, None] - y[None, :]
    d = np.outer(c, 1.0 / c) / (dy + np.eye(n + 1))
    return d - np.diag(d.sum(axis=1)), y


def thermal_spectrum(
    fk: float, k: float = 0.0, *, n: int = 60, num: int = 4
) -> np.ndarray:
    """Leading eigenvalues of the thermal operator D^2 - k^2 + fk exp(theta_0) (velocity decoupled)."""
    d, y = chebyshev(n)
    state = ConductionState.from_fk(fk)
    op = d @ d + np.diag(fk * np.exp(state.theta(y)) - k * k)
    sigma = np.linalg.eigvals(op[1:-1, 1:-1])
    return sigma[np.argsort(-sigma.real)][:num]


def coupled_spectrum(
    fk: float,
    ra: float,
    pr: float,
    k: float,
    *,
    n: int = 60,
    num: int = 4,
    dtheta: np.ndarray | None = None,
    stress_free: bool = False,
) -> np.ndarray:
    """Leading eigenvalues of the coupled temperature-velocity problem for wavenumber k > 0.

    If `dtheta` is given (values at the collocation points), it replaces the conduction gradient and the reaction term
    is dropped, which turns the problem into Rayleigh-Benard convection for a linear profile.
    """
    if k <= 0.0:
        raise ValueError(
            "The coupled problem needs k > 0; use thermal_spectrum for k = 0."
        )
    d, y = chebyshev(n)
    m = n + 1
    eye = np.eye(m)
    lap = d @ d - k * k * eye
    if dtheta is None:
        state = ConductionState.from_fk(fk)
        source, grad = fk * np.exp(state.theta(y)), state.dtheta(y)
    else:
        source, grad = np.zeros(m), dtheta

    a = np.zeros((2 * m, 2 * m))
    b = np.zeros((2 * m, 2 * m))
    a[:m, :m] = lap + np.diag(source)
    a[:m, m:] = -np.diag(grad)
    b[:m, :m] = eye
    a[m:, m:] = pr * lap @ lap
    a[m:, :m] = -pr * ra * k * k * eye
    b[m:, m:] = lap

    for row, values in (
        (0, eye[0]),
        (m - 1, eye[-1]),
    ):
        a[row], b[row] = np.hstack([values, np.zeros(m)]), 0.0
    wall = d @ d if stress_free else d
    for row, values in (
        (m, eye[0]),
        (2 * m - 1, eye[-1]),
        (m + 1, wall[0]),
        (2 * m - 2, wall[-1]),
    ):
        a[row], b[row] = np.hstack([np.zeros(m), values]), 0.0

    sigma = eig(a, b, right=False)
    sigma = sigma[np.isfinite(sigma) & (np.abs(sigma) < 1e8)]
    return sigma[np.argsort(-sigma.real)][:num]


def box_spectrum(
    fk: float,
    ra: float,
    pr: float,
    *,
    width: float = 2.0,
    n_max: int = 4,
    num: int = 6,
    stress_free: bool = False,
) -> np.ndarray:
    """Leading eigenvalues of a box of the given width with adiabatic free-slip side walls (half-height units)."""
    parts = [thermal_spectrum(fk, num=num)]
    parts += [
        coupled_spectrum(
            fk, ra, pr, j * math.pi / width, num=num, stress_free=stress_free
        )
        for j in range(1, n_max + 1)
    ]
    sigma = np.concatenate(parts)
    return sigma[np.argsort(-sigma.real)][:num]


def critical_rayleigh(
    fk: float,
    k: float,
    *,
    pr: float = 1.0,
    ra_max: float = 1e7,
    stress_free: bool = False,
) -> float:
    """Rayleigh number at which the leading eigenvalue for wavenumber k crosses zero."""

    def growth(ra: float) -> float:
        return float(
            coupled_spectrum(fk, ra, pr, k, num=1, stress_free=stress_free)[0].real
        )

    if growth(ra_max) < 0.0:
        raise ValueError(f"No onset below ra = {ra_max:g} for fk = {fk}, k = {k}.")
    return brentq(growth, 0.0, ra_max, xtol=1e-8)


def critical_rayleigh_layer(
    fk: float, *, pr: float = 1.0, stress_free: bool = False
) -> tuple[float, float]:
    """Minimum over k of the critical Rayleigh number of the unbounded layer, as (ra_c, k_c)."""
    res = minimize_scalar(
        lambda k: critical_rayleigh(fk, k, pr=pr, stress_free=stress_free),
        bounds=(0.5, 4.0),
        method="bounded",
    )
    return float(res.fun), float(res.x)
