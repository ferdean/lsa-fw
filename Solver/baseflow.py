"""LSA-FW Baseflow Solver.

This module provides the BaseFlowSolver class to compute the steady-state (base) flow solution of the incompressible
Navier-Stokes equations. Under the hood, it:

  - Assembles and solves a Stokes problem to generate a robust initial guess.
  - Optionally ramps the Reynolds number from 1.0 to the user-specified target over multiple steps to improve
  convergence.
  - Solves the stationary Navier-Stokes equations using Newton's method with an adjustable damping factor.
  - Can plot the resulting mixed velocity-pressure field for visualization.

The computed baseflow can then be used as the background state for linear stability analyses or perturbation solvers.

Example:
```python
# Upstream: build mesh, define FunctionSpaces and BoundaryConditions...
solver = BaseFlowSolver(spaces, re=100.0, bcs=bcs, tags=tags)

# Compute baseflow at Re = 100 with 5-step ramp and 0.8 damping, and show plot
baseflow = solver.solve(
    ramp=True,
    steps=5,
    damping_factor=0.8,
    show_plot=True,
)
"""

import logging
from pathlib import Path

from FEM.utils import Scalar
import dolfinx.fem as dfem
from dolfinx.mesh import MeshTags
from dolfinx import la
from mpi4py import MPI
import numpy as np
from dolfinx.io import XDMFFile

from ufl import Identity, FacetNormal, as_vector, sym, grad, dot, ds

from FEM.bcs import BoundaryConditions
from FEM.operators import StationaryNavierStokesAssembler, StokesAssembler
from FEM.plot import plot_mixed_function, PlotMode
from FEM.spaces import FunctionSpaces, FunctionSpaceType, define_spaces
from lib.cache import CacheStore
from lib.loggingutils import log_global

from .linear import LinearSolver
from .nonlinear import NewtonSolver

logger = logging.getLogger(__name__)


def _linspace(start: float, stop: float, num: int) -> list[float]:
    if num < 2:
        return [stop]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]


class BaseFlowSolver:
    """Solves for the base (stationary) flow."""

    def __init__(
        self,
        spaces: FunctionSpaces,
        *,
        re: float,
        bcs: BoundaryConditions,
        tags: MeshTags | None = None,
    ) -> None:
        """Initialize."""
        self._spaces = spaces
        self._re = re
        self._bcs = bcs
        self._initial_guess: dfem.Function | None = None
        self._tags = tags

    def _solve_stokes_flow(self) -> dfem.Function:
        """Assemble and solve the stokes flow, to be used as initial guess for the stationary NS flow."""
        log_global(
            logger,
            logging.INFO,
            "Assembling and solving Stokes flow, to be used as Newton's initial guess.",
        )
        stokes_assembler = StokesAssembler(self._spaces, re=self._re, bcs=self._bcs)
        stokes_solver = LinearSolver(stokes_assembler)
        return stokes_solver.gmres_solve(show_plot=False)

    def solve(
        self,
        *,
        ramp: bool = False,
        steps: int = 3,
        max_it: int = 1_000,
        tol: float = 1e-6,
        damping_factor: float = 1.0,
        show_plot: bool = False,
        plot_scale: float = 0.01,
        cache: CacheStore | None = None,
        key: str | None = None,
    ) -> dfem.Function:
        """Assemble and solve the stationary Navier-Stokes equations for a given Reynolds number.

        If `cache` and `key` are provided, the solver attempts to read a cached
        solution before computing. After solving, the result is stored in the cache.
        """
        if cache is not None and key is not None:
            cached = cache.load_function(key, self._spaces.mixed)
            if cached is not None:
                self._initial_guess = cached
                return cached
        if self._initial_guess is None:
            # Use Stokes flow as initial guess for the Newton solver
            self._initial_guess = self._solve_stokes_flow()
            self._initial_guess.x.scatter_forward()

        if ramp and steps > 1:
            re_ramp = _linspace(1.0, self._re, steps)
        else:
            re_ramp = [self._re]

        sol = self._initial_guess
        for re in re_ramp:
            log_global(
                logger, logging.INFO, "Solving stationary Navier-Stokes at Re=%.2f", re
            )
            ns_assembler = StationaryNavierStokesAssembler(
                self._spaces,
                re=re,
                bcs=self._bcs,
                initial_guess=sol,
                tags=self._tags,
            )
            newton = NewtonSolver(ns_assembler, damping=damping_factor)

            sol.x.scatter_reverse(mode=la.InsertMode.add)
            sol = newton.solve(max_it=max_it, tol=tol)
            sol.x.scatter_forward()

        if show_plot:
            plot_mixed_function(
                sol,
                PlotMode.INTERACTIVE,
                scale=plot_scale,
                title=f"Baseflow (Re = {re:.2f})",
            )

        if cache is not None and key is not None:
            cache.save_function(key, sol)

        return sol


def compute_recirculation_length(
    baseflow: dfem.Function,
    *,
    restrict_to_centreline: bool = False,
    centreline_tol: float = 1e-6,
) -> float:
    """Compute the recirculation length behind a cylinder or object in a channel flow.

    Assumes that the object axis is located at the coordinate origin.
    This function defines the recirculation length as the maximum x-coordinate where u_x < 0.
    As per definition, if the computation is restricted to the center line, only nodes with abs(y) <= tol are
    considered.
    """
    u = baseflow.sub(0).collapse()
    gdim = u.function_space.mesh.geometry.dim
    with u.x.petsc_vec.localForm() as u_local:
        uv = u_local.getArray().real.reshape((-1, gdim))  # (u_x, u_y)

    coords = u.function_space.tabulate_dof_coordinates()[:, :gdim]

    # Find all dofs where u_x < 0
    mask = uv[:, 0] < 0.0
    if restrict_to_centreline:
        mask &= np.abs(coords[:, 1]) <= centreline_tol

    if not np.any(mask):
        raise RuntimeError("No negative u_x found; no recirculation detected.")

    return float(max(coords[mask, 0]))


def compute_drag(
    baseflow: dfem.Function,
    *,
    re: float,
    facet_tags: MeshTags,
    cylinder_marker: int,
) -> float:
    """Compute non-dimensional drag Fx over the cylinder boundary."""
    mesh = baseflow.function_space.mesh
    gdim = mesh.geometry.dim
    if gdim not in (2, 3):
        raise ValueError("Only 2D/3D supported.")

    u, p = baseflow.split()

    n = FacetNormal(mesh)
    identity = Identity(gdim)
    sym_grad = sym(grad(u))
    sigma = -p * identity + (2.0 / re) * sym_grad  # Cauchy stress (nondimensional)
    traction = dot(sigma, n)

    ex = as_vector([1.0] + [0.0] * (gdim - 1))
    Fx_form = dot(traction, ex) * ds(subdomain_data=facet_tags)(cylinder_marker)

    Fx = dfem.assemble_scalar(dfem.form(Fx_form, dtype=Scalar))
    return abs(float(np.real(Fx)))


def export_function(
    function: dfem.Function,
    output_folder: Path,
    *,
    linear_velocity_ok: bool = False,
    name: str = "baseflow",
) -> None:
    """Export a mixed (u, p) function as numpy arrays + subspace DOF maps, safe across real/complex builds.

    Real parts are stored as `u` and `p`. In the complex build, imaginary parts are stored as `u_imag` and `p_imag`, so
    that complex fields such as eigenmodes survive the round trip.
    """
    if MPI.COMM_WORLD.size > 1:
        log_global(
            logger,
            logging.WARNING,
            "Function export is not supported in parallel (MPI size = %d); please run in serial.",
            MPI.COMM_WORLD.size,
        )
    output_folder.mkdir(parents=True, exist_ok=True)
    mesh = function.function_space.mesh

    u_p2, _ = function.split()
    _, dofs_u = function.function_space.sub(0).collapse()
    _, dofs_p = function.function_space.sub(1).collapse()
    mixed = np.asarray(function.x.array)

    if u_p2.function_space.ufl_element().degree > 1 and linear_velocity_ok:
        linear_spaces = define_spaces(mesh, type=FunctionSpaceType.SIMPLE)
        u_linear = dfem.Function(linear_spaces.velocity)
        u_linear.interpolate(u_p2)
        log_global(
            logger,
            logging.WARNING,
            "Interpolated P2 velocity to P1 for export; expect some precision loss.",
        )
        u_values = np.asarray(u_linear.x.array)
    else:
        u_values = mixed[dofs_u]
    p_values = mixed[dofs_p]

    arrays = {
        "u": u_values.real.astype(np.float64),
        "p": p_values.real.astype(np.float64),
        "dofs_u": dofs_u,
        "dofs_p": dofs_p,
    }
    if np.iscomplexobj(mixed):
        arrays["u_imag"] = u_values.imag.astype(np.float64)
        arrays["p_imag"] = p_values.imag.astype(np.float64)
    np.savez(output_folder / f"{name}_npz.npz", **arrays)

    with XDMFFile(mesh.comm, str(output_folder / "mesh.xdmf"), "w") as xdmf:
        xdmf.write_mesh(mesh)
    log_global(
        logger, logging.INFO, "Function '%s' exported to '%s'", name, output_folder
    )


def load_function(
    input_folder: Path, spaces: FunctionSpaces, *, name: str = "baseflow"
) -> dfem.Function:
    """Load a function written by `export_function` into the mixed space.

    Imaginary parts are restored in the complex build if they were exported, and set to zero otherwise. In the real
    build, exported imaginary parts are dropped with a warning.
    """
    if MPI.COMM_WORLD.size > 1:
        log_global(
            logger,
            logging.WARNING,
            "Function load is not supported in parallel (MPI size = %d); please run in serial.",
            MPI.COMM_WORLD.size,
        )
    if not input_folder.is_dir():
        raise ValueError(f"Input path {input_folder!r} is not a valid folder.")

    function = dfem.Function(spaces.mixed)
    values = function.x.array

    data = np.load(input_folder / f"{name}_npz.npz", allow_pickle=False)
    u_values = data["u"].astype(values.dtype)
    p_values = data["p"].astype(values.dtype)
    has_imag = "u_imag" in data.files and "p_imag" in data.files
    if has_imag and np.iscomplexobj(values):
        u_values = u_values + 1j * data["u_imag"]
        p_values = p_values + 1j * data["p_imag"]
    elif has_imag:
        log_global(
            logger,
            logging.WARNING,
            "Function '%s' has imaginary parts, which the real build drops.",
            name,
        )

    values[data["dofs_u"]] = u_values
    values[data["dofs_p"]] = p_values
    function.x.scatter_forward()
    log_global(
        logger, logging.INFO, "Function '%s' loaded from '%s'", name, input_folder
    )
    return function
