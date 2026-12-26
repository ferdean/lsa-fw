"""Resolvent figures: the gains against the Strouhal number and the leading optimal forcing and response.

Reads the folder written by `python -m solver resolvent --export <folder>` and maps the forcing and response at the
frequency of the largest gain onto the mixed function space of the geometry the operators were assembled on. Run from
the repository root in the complex build, for example

    python3 -m scripts.figures.plotresolvent out/resolvent/re40 config_files/2D/cylinder/geometry.toml
"""

import argparse
import math
from pathlib import Path
from typing import Final

import dolfinx.fem as dfem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import load_cylinder_flow_config
from fem.plot import (
    as_real,
    filled_contours,
    linear_triangulation,
    linearize_mixed_function,
)
from fem.spaces import define_spaces
from fem.utils import iPETScVector
from lib.loggingutils import setup_logging
from meshing.core import Mesher
from meshing.utils import Geometry

from scripts.figures.style import add_colorbar, style_axis

setup_logging(verbose=False)

_OUTPUT_DIR: Final[Path] = Path(__file__).parents[2] / "out" / "figures"
_GR: Final[float] = (1 + math.sqrt(5)) / 2
_EXTENSIONS: Final[tuple[str, ...]] = ("png", "pdf")
_DOMAIN: Final[tuple[tuple[float, float], tuple[float, float]]] = (
    (-5.0, -2.5),
    (20.0, 2.5),
)


def _plot_gains(gains: pd.DataFrame, ext: str) -> None:
    """Plot every gain column against the Strouhal number, from black (leading) to light gray."""
    columns = [column for column in gains.columns if column.startswith("sigma_")]
    strouhal = gains["omega"] / math.tau

    fig, ax = plt.subplots(figsize=(_GR * 3, 3), constrained_layout=True)
    for k, column in enumerate(columns):
        ax.semilogy(
            strouhal,
            gains[column],
            marker="o",
            markersize=3,
            linewidth=1.2,
            color=f"{0.6 * k / max(len(columns) - 1, 1):.3f}",
            label=rf"$\sigma_{{{k + 1}}}(\omega)$",
        )
    ax.set_xlabel(r"$\mathrm{St} = \omega/(2\pi)$ (-)")
    ax.set_ylabel(r"$\sigma$ (-)")
    style_axis(ax)
    if len(columns) > 1:
        ax.legend(frameon=False, fontsize=8)

    fig.savefig(_OUTPUT_DIR / f"resolvent_gains.{ext}", bbox_inches="tight", dpi=330)
    plt.close(fig)


def _load_pair(
    folder: Path, index: int, space: dfem.FunctionSpace
) -> tuple[dfem.Function, dfem.Function]:
    """Load the leading forcing and response, with the phase that makes the largest forcing entry real."""
    forcing = iPETScVector.from_file(folder / f"forcing_w{index:04d}_sv0.dat")
    response = iPETScVector.from_file(folder / f"response_w{index:04d}_sv0.dat")
    f, u = forcing.as_array(), response.as_array()

    num_dofs = dfem.Function(space).x.array.size
    if f.size != num_dofs:
        raise ValueError(
            f"The mode vectors have {f.size} entries but the mixed space has {num_dofs}. "
            "Use the geometry the operators were assembled on."
        )

    peak = f[np.argmax(np.abs(f))]
    phase = peak / abs(peak)
    functions = []
    for values in (f, u):
        function = dfem.Function(space)
        function.x.array[:] = values / phase
        functions.append(function)
    return functions[0], functions[1]


def _plot_modes(forcing: dfem.Function, response: dfem.Function, ext: str) -> None:
    """Plot the normalized streamwise velocity of the forcing (top) and the response (bottom)."""
    (xmin, ymin), (xmax, ymax) = _DOMAIN
    fig, axs = plt.subplots(2, 1, figsize=(6, 3), constrained_layout=True, sharex=True)
    for ax, mode, label in zip(
        axs,
        (forcing, response),
        (r"$\tilde{\phi}_{1,x}$", r"$\tilde{\psi}_{1,x}$"),
    ):
        velocity, _ = linearize_mixed_function(mode)
        tri, _ = linear_triangulation(velocity.function_space)
        ux = as_real(velocity.x.array.reshape((-1, 2))[:, 0])
        tpc = filled_contours(ax, tri, ux / np.max(np.abs(ux)), signed=True)
        ax.set_ylabel(r"$y$ (-)")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="in")
        add_colorbar(fig, ax, tpc, label)
    axs[1].set_xlabel(r"$x$ (-)")

    fig.savefig(_OUTPUT_DIR / f"resolvent_modes.{ext}", bbox_inches="tight", dpi=330)
    plt.close(fig)


def main() -> None:
    """Write `resolvent_gains` and `resolvent_modes` to `out/figures/`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="Export folder of the resolvent CLI")
    parser.add_argument("geometry", type=Path, help="Cylinder geometry config (TOML)")
    args = parser.parse_args()
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    gains = pd.read_csv(args.folder / "gains.csv")
    peak = int(gains["sigma_1"].idxmax())
    print(
        f"Largest gain {gains['sigma_1'][peak]:.6e} at omega = {gains['omega'][peak]:.4f}"
    )

    mesher = Mesher.from_geometry(
        Geometry.CYLINDER_FLOW, load_cylinder_flow_config(args.geometry)
    )
    space = define_spaces(mesher.mesh).mixed
    forcing, response = _load_pair(args.folder, peak, space)

    for ext in _EXTENSIONS:
        _plot_gains(gains, ext)
        _plot_modes(forcing, response, ext)


if __name__ == "__main__":
    main()
