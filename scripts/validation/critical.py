"""Critical Reynolds and Strouhal numbers of the primary instability, interpolated from an eigenvalue sweep."""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

_CUBIC_POINTS: int = 4


@dataclass(frozen=True)
class CriticalPoint:
    """Zero crossing of the leading growth rate."""

    re_c: float
    """Critical Reynolds number."""
    st_c: float
    """Strouhal number Im(lambda) / (2 pi) at re_c."""
    re_lo: float
    """Last swept Reynolds number with negative growth rate."""
    re_hi: float
    """First swept Reynolds number with non-negative growth rate."""
    method: str
    """Interpolation method."""


def _bracket(re: np.ndarray, growth: np.ndarray) -> int:
    crossings = np.flatnonzero((growth[:-1] < 0.0) & (growth[1:] >= 0.0))
    if crossings.size != 1:
        raise ValueError(
            f"Expected exactly one sign change of the growth rate, found {crossings.size}."
        )
    return int(crossings[0])


def _sorted_sweep(sweep: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = sweep.sort_values("re").drop_duplicates("re")
    return (
        df["re"].to_numpy(float),
        df["growth"].to_numpy(float),
        df["omega"].to_numpy(float),
    )


def linear_critical_point(sweep: pd.DataFrame) -> CriticalPoint:
    """Interpolate linearly between the two swept Reynolds numbers that bracket the zero growth rate.

    The sweep needs the columns `re`, `growth` (real part of the leading eigenvalue) and `omega` (its imaginary part).
    """
    re, growth, omega = _sorted_sweep(sweep)
    i = _bracket(re, growth)
    weight = -growth[i] / (growth[i + 1] - growth[i])
    re_c = re[i] + weight * (re[i + 1] - re[i])
    omega_c = omega[i] + weight * (omega[i + 1] - omega[i])
    return CriticalPoint(
        float(re_c), float(omega_c) / math.tau, float(re[i]), float(re[i + 1]), "linear"
    )


def cubic_critical_point(sweep: pd.DataFrame) -> CriticalPoint:
    """Fit cubics in Re through the four swept points closest to the bracket and take the root inside it.

    The difference to `linear_critical_point` estimates the interpolation error.
    """
    re, growth, omega = _sorted_sweep(sweep)
    i = _bracket(re, growth)
    if re.size < _CUBIC_POINTS:
        raise ValueError(f"A cubic fit needs {_CUBIC_POINTS} swept Reynolds numbers.")
    start = min(max(i - 1, 0), re.size - _CUBIC_POINTS)
    window = slice(start, start + _CUBIC_POINTS)
    growth_fit = np.polynomial.Polynomial.fit(re[window], growth[window], 3)
    roots = growth_fit.roots()
    inside = [
        r.real for r in roots if abs(r.imag) < 1e-12 and re[i] <= r.real <= re[i + 1]
    ]
    if len(inside) != 1:
        raise ValueError(f"Cubic fit has {len(inside)} roots in the bracket.")
    re_c = float(inside[0])
    omega_fit = np.polynomial.Polynomial.fit(re[window], omega[window], 3)
    return CriticalPoint(
        re_c, float(omega_fit(re_c)) / math.tau, float(re[i]), float(re[i + 1]), "cubic"
    )
