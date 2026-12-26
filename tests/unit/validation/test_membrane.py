"""Tests of the vibrating membrane benchmark on coarse meshes."""

import pytest

from tests.benchmark.vibrating_membrane import relative_errors, solve_membrane


@pytest.mark.parametrize("degree, divisions, bound", [(1, 32, 0.05), (2, 8, 0.05)])
def test_solve_membrane_returns_only_the_physical_spectrum(
    degree: int, divisions: int, bound: float
) -> None:
    """The first eigenvalues match the analytical ones, with no contribution of the Dirichlet rows."""
    eigenvalues, _ = solve_membrane((divisions, divisions), degree)
    assert relative_errors(eigenvalues).max() < bound
