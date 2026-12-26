"""Temperature field and convection roll of the reactive cavity (Sec. 4.2).

Computes two steady states at the same (fk, ra) on the same mesh: the conduction state, which is unstable above the
onset of convection, and the stable convective state that Newton reaches from the conduction state plus its leading
eigenmode. The growth rate of each is printed. Run serially from the repository root, for example

    python3 -m scripts.figures.plotreactiveflow --fk 0.6 --ra 2500
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import dolfinx.fem as dfem
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI
from scipy.integrate import cumulative_simpson  # type: ignore[import-untyped]

from fem.plot import seal_contours
from lib.loggingutils import setup_logging
from reactive.bcs import WallSlip
from reactive.cavity import (
    Cavity,
    CavityConfig,
    EigenResult,
    build_cavity,
    field_max,
    leading_eigenpairs,
    leading_eigenvalues,
    solve_steady_state,
)
from reactive.operators import ReactiveBaseFlowAssembler, ReactiveParameters
from reactive.spaces import TEMPERATURE, VELOCITY
from solver.nonlinear import NewtonSolver

from scripts.figures.style import add_colorbar

_OUTPUT_DIR: Final[Path] = Path(__file__).parents[2] / "out" / "figures"
_EXTENSIONS: Final[tuple[str, ...]] = ("png", "pdf")
_WIDTH: Final[float] = 2.0
_AMPLITUDES: Final[tuple[float, ...]] = (2.0, 4.0, 8.0, 16.0)
_MIN_ROLL_VELOCITY: Final[float] = 0.1
_MAX_RESIDUAL: Final[float] = 1e-6
_STREAMLINES: Final[int] = 6
_TICKS: Final[tuple[float, ...]] = (0.0, 0.5, 1.0, 1.5, 2.0)


@dataclass(frozen=True)
class FlowField:
    """Steady state on the uniform grid of the P2 nodes, arrays indexed (y, x)."""

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    velocity_x: np.ndarray

    @property
    def stream_function(self) -> np.ndarray:
        """Integral of the horizontal velocity from the bottom wall; negative in a clockwise roll."""
        return cumulative_simpson(self.velocity_x, x=self.y, axis=0, initial=0.0)


def _grid_order(function: dfem.Function) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.round(function.function_space.tabulate_dof_coordinates()[:, :2], 10)
    order = np.lexsort((points[:, 0], points[:, 1]))
    return np.unique(points[:, 0]), np.unique(points[:, 1]), order


def sample(state: dfem.Function) -> FlowField:
    """Read the nodal values of a state on the structured cavity mesh."""
    theta = state.sub(TEMPERATURE).collapse()
    velocity = state.sub(VELOCITY).collapse()
    x, y, order_theta = _grid_order(theta)
    _, _, order_velocity = _grid_order(velocity)
    shape = (y.size, x.size)
    return FlowField(
        x=x,
        y=y,
        theta=theta.x.array.real[order_theta].reshape(shape),
        velocity_x=velocity.x.array.real[::2][order_velocity].reshape(shape),
    )


def _report(label: str, result: EigenResult) -> None:
    print(
        f"{label}: theta_max = {result.theta_max:.4f}, velocity_max = {result.velocity_max:.4f}, "
        f"growth rate = {result.sigma[0].real:.4f}"
    )


def _residual_norm(assembler: ReactiveBaseFlowAssembler) -> float:
    residual = dfem.assemble_vector(assembler.residual).array
    for bc in assembler.dirichlet_bcs:
        residual[bc.dof_indices()[0]] = 0.0
    return float(np.linalg.norm(residual))


def leading_mode(
    cavity: Cavity, state: dfem.Function, params: ReactiveParameters
) -> dfem.Function:
    """Leading eigenmode of a state, real, with unit largest vertical velocity; a single roll turns clockwise."""
    _, vector = leading_eigenpairs(cavity, state, params)[0]
    values = vector.real.as_array()
    space, dofs = cavity.spaces.mixed.sub(VELOCITY).sub(1).collapse()
    dofs = np.asarray(dofs)
    values = (values / values[dofs][np.argmax(np.abs(values[dofs]))]).real
    left = space.tabulate_dof_coordinates()[:, 0] < _WIDTH / 2
    if values[dofs[left]].sum() < 0.0:
        values = -values
    mode = dfem.Function(cavity.spaces.mixed)
    mode.x.array[:] = values
    return mode


def solve_convection(
    cavity: Cavity, conduction: dfem.Function, params: ReactiveParameters
) -> dfem.Function:
    """Stable convective state, by Newton from the conduction state plus its leading mode at growing amplitudes."""
    mode = leading_mode(cavity, conduction, params)
    for amplitude in _AMPLITUDES:
        guess = dfem.Function(cavity.spaces.mixed)
        guess.x.array[:] = conduction.x.array + amplitude * mode.x.array
        assembler = ReactiveBaseFlowAssembler(
            cavity.spaces,
            cavity.bcs,
            params,
            tags=cavity.mesher.facet_tags,
            initial_guess=guess,
        )
        state = NewtonSolver(assembler).solve(max_it=50, tol=1e-10)
        converged = _residual_norm(assembler) < _MAX_RESIDUAL
        if not converged or field_max(state, VELOCITY) < _MIN_ROLL_VELOCITY:
            continue
        result = leading_eigenvalues(cavity, state, params)
        if result.sigma[0].real < 0.0:
            _report("Convection", result)
            return state
    raise SystemExit("No stable convective state found: try another --ra or --fk.")


def _draw_streamlines(ax: plt.Axes, field: FlowField) -> None:
    """Draw streamlines at even stream function levels, every other one with an arrow above the roll centre."""
    psi = field.stream_function
    row, column = np.unravel_index(np.argmax(np.abs(psi)), psi.shape)
    peak = psi[row, column]
    positive = (np.arange(_STREAMLINES) + 0.5) / _STREAMLINES
    levels = np.concatenate((-positive[::-1], positive))
    ax.contour(
        field.x,
        field.y,
        psi / peak,
        levels=levels,
        colors="k",
        linewidths=0.8,
        linestyles="solid",
    )
    above = psi[row:, column] / peak
    half_length = math.copysign(0.04, -peak)
    for y in np.interp(positive[::2], above[::-1], field.y[row:][::-1]):
        ax.annotate(
            "",
            xy=(field.x[column] + half_length, y),
            xytext=(field.x[column] - half_length, y),
            arrowprops={"arrowstyle": "-|>", "color": "k", "linewidth": 0.8},
        )


def plot_flow(conduction: FlowField, convection: FlowField, cmap: str) -> plt.Figure:
    """Draw the temperature of both states on one colour scale, with the streamlines of the roll."""
    theta_max = max(conduction.theta.max(), convection.theta.max())
    levels = np.linspace(0.0, theta_max * (1 + 1e-9), 33)
    fig, axs = plt.subplots(
        1, 2, figsize=(5.8, 2.75), constrained_layout=True, sharey=True
    )
    for ax, field, title in zip(
        axs, (conduction, convection), ("Conduction", "Convection")
    ):
        mappable = ax.contourf(
            field.x,
            field.y,
            np.maximum(field.theta, 0.0),
            levels=levels,
            cmap=cmap,
        )
        seal_contours(mappable)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel(r"$x$ (-)")
        ax.set_xticks(_TICKS)
        ax.set_yticks(_TICKS)
    axs[0].set_ylabel(r"$y$ (-)")
    _draw_streamlines(axs[1], convection)
    add_colorbar(fig, axs[1], mappable, r"$\theta$ (-)")
    return fig


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flow field of the reactive cavity",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--fk", type=float, default=0.6, help="Frank-Kamenetskii parameter"
    )
    parser.add_argument("--ra", type=float, default=2500.0, help="Rayleigh number")
    parser.add_argument("--pr", type=float, default=1.0, help="Prandtl number")
    parser.add_argument("--cells", type=int, default=32, help="Cells per unit length")
    parser.add_argument(
        "--side-walls", type=WallSlip, choices=list(WallSlip), default=WallSlip.NO_SLIP
    )
    parser.add_argument("--cmap", default="YlOrRd", help="Matplotlib colour map")
    return parser.parse_args()


def main() -> None:
    """Compute both states and save the figure."""
    args = _parse_args()
    setup_logging(verbose=False)
    if MPI.COMM_WORLD.size != 1:
        raise SystemExit("Run this script serially.")

    params = ReactiveParameters(fk=args.fk, ra=args.ra, pr=args.pr)
    cavity = build_cavity(
        CavityConfig(cells=args.cells, width=_WIDTH, side_walls=args.side_walls)
    )
    conduction = solve_steady_state(cavity, params)
    result = leading_eigenvalues(cavity, conduction, params)
    _report("Conduction", result)
    if result.sigma[0].real <= 0.0:
        raise SystemExit("The conduction state is stable: raise --ra above the onset.")
    convection = solve_convection(cavity, conduction, params)

    fig = plot_flow(sample(conduction), sample(convection), args.cmap)
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in _EXTENSIONS:
        path = _OUTPUT_DIR / f"reactive_flow.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Wrote '{path}'.")
    plt.close(fig)


if __name__ == "__main__":
    main()
