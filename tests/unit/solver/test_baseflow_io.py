"""Tests for the function export and load of solver.baseflow."""

from pathlib import Path

import dolfinx.fem as dfem
import numpy as np
import pytest
from petsc4py import PETSc

from fem.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from meshing.core import Mesher
from meshing.utils import Shape, iCellType
from solver.baseflow import export_function, load_function

_complex_build = np.issubdtype(PETSc.ScalarType, np.complexfloating)


@pytest.fixture(scope="module")
def spaces() -> FunctionSpaces:
    """Taylor-Hood spaces on a coarse unit square."""
    mesher = Mesher(shape=Shape.UNIT_SQUARE, n=(4, 4), cell_type=iCellType.TRIANGLE)
    mesher.generate()
    return define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)


def _random_function(spaces: FunctionSpaces) -> dfem.Function:
    function = dfem.Function(spaces.mixed)
    rng = np.random.default_rng(0)
    size = function.x.array.size
    values = rng.standard_normal(size)
    if _complex_build:
        values = values + 1j * rng.standard_normal(size)
    function.x.array[:] = values
    return function


def test_export_load_round_trip(spaces: FunctionSpaces, tmp_path: Path) -> None:
    function = _random_function(spaces)
    export_function(function, tmp_path, name="mode")
    loaded = load_function(tmp_path, spaces, name="mode")
    np.testing.assert_array_equal(loaded.x.array, function.x.array)


@pytest.mark.skipif(not _complex_build, reason="Complex-valued PETSc build required")
def test_export_keeps_imaginary_part(spaces: FunctionSpaces, tmp_path: Path) -> None:
    function = _random_function(spaces)
    export_function(function, tmp_path, name="mode")
    data = np.load(tmp_path / "mode_npz.npz")
    assert {"u_imag", "p_imag"} <= set(data.files)
    assert np.abs(data["u_imag"]).max() > 0.0
