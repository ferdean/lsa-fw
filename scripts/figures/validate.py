"""Generic script generating all framework-validation plots and quantities."""

import math
from pathlib import Path
from typing import Final, Literal, Sequence

import dolfinx.fem as dfem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dolfinx.plot import vtk_mesh
from FEM.plot import as_real, plot_mixed_function
from FEM.spaces import FunctionSpaceType, define_spaces
from Meshing.core import Mesher
from Meshing.plot import PlotMode
from Meshing.utils import Geometry
from Solver.baseflow import load_function
from config import load_cylinder_flow_config
from lib.loggingutils import setup_logging
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from matplotlib.tri import Triangulation
from mpl_toolkits.axes_grid1 import make_axes_locatable

from scripts.figures.mesh_quality import print_mesh_summary

setup_logging(verbose=False)

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["LM Sans 10"],
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)

_ROOT: Final[Path] = Path(__file__).parents[2]
_CASE_DIR: Final[Path] = _ROOT / "cases" / "cylinder" / "reynolds_60.0_plots"
_CONFIG_DIR: Final[Path] = _ROOT / "config_files" / "2D" / "cylinder"
_DATA_DIR: Final[Path] = Path(__file__).parent / "data"
_OUTPUT_DIR: Final[Path] = _ROOT / "out" / "figures"
_GR: Final[float] = (1 + math.sqrt(5)) / 2


def _style_axis(ax: plt.Axes) -> None:
    """Apply common axis styling for line/scatter plots."""
    ax.margins(x=0.02, y=0.05)
    ax.tick_params(direction="in")
    ax.minorticks_on()
    ax.grid(which="major", ls="-", lw=0.5, color="0.7")
    ax.grid(which="minor", ls="--", lw=0.3, color="0.7")


def _read_csv_if_exists(path: Path | None) -> pd.DataFrame | None:
    """Return DataFrame if CSV exists, otherwise None."""
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def _plot_baseflow_data(
    file_path: Path,
    ext: Literal["pdf", "png"] = "png",
    expected_drag_csv: Path | None = None,
    expected_recirc_csv: Path | None = None,
) -> None:
    """Plot baseflow validation data."""
    df = pd.read_csv(file_path)
    expected_drag = _read_csv_if_exists(expected_drag_csv)
    expected_recirc = _read_csv_if_exists(expected_recirc_csv)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(_GR * 3, 3), constrained_layout=True
    )

    ax_top.plot(
        df["re"],
        df["drag_x"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        color="k",
        label="computed",
    )

    if expected_drag is not None:
        ax_top.plot(
            expected_drag["re"],
            expected_drag["drag_x"],
            color="0.7",
            alpha=0.7,
            linewidth=0.0,
            marker="s",
            markersize=4,
            markerfacecolor="0.7",
            markeredgecolor="0.7",
            label="reference",
        )

    ax_top.set_ylabel(r"$F_{\mathrm{x}}$ (-)")
    _style_axis(ax_top)
    ax_top.legend(frameon=False, fontsize=8, loc="best")

    ax_bot.plot(
        df["re"],
        df["recirculation_length"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        color="k",
        label="computed",
    )

    if expected_recirc is not None:
        ax_bot.plot(
            expected_recirc["re"],
            expected_recirc["recirculation_length"],
            color="0.7",
            alpha=0.7,
            linewidth=0.0,
            marker="s",
            markersize=4,
            markerfacecolor="0.7",
            markeredgecolor="0.7",
            label="reference",
        )

    ax_bot.set_xlabel(r"$\mathrm{Re}$ (-)")
    ax_bot.set_ylabel(r"$L_{\mathrm{recirc}}$ (-)")
    _style_axis(ax_bot)
    ax_bot.legend(frameon=False, fontsize=8, loc="best")

    fig.savefig(
        _OUTPUT_DIR / f"drag_and_recirculation_subplots_vs_re.{ext}",
        bbox_inches="tight",
        dpi=330,
    )
    plt.close(fig)


def _plot_unstable_eig(
    file_path: Path, ext: Literal["pdf", "png"] = "png", expected: Path | None = None
) -> None:
    """Plot most unstable eigenvalue as a function of Re."""
    df = pd.read_csv(file_path)
    expected_df = _read_csv_if_exists(expected)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, sharex=True, figsize=(_GR * 3, 3), constrained_layout=True
    )

    ax_top.plot(
        df["re"],
        df["growth"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        color="k",
        label="computed",
    )
    ax_top.set_ylabel(r"$\Re(\lambda)$ (-)")
    _style_axis(ax_top)

    ax_bot.plot(
        df["re"],
        df["strouhal"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        color="k",
        label="computed",
    )
    ax_bot.set_xlabel(r"$\mathrm{Re}$ (-)")
    ax_bot.set_ylabel(r"$\mathrm{St} = \Im(\lambda)/(2\pi)$ (-)")
    _style_axis(ax_bot)

    if expected_df is not None:
        ax_top.plot(
            expected_df["re"],
            expected_df["growth"],
            color="0.7",
            alpha=0.7,
            linewidth=0.0,
            marker="s",
            markersize=4,
            markerfacecolor="0.7",
            markeredgecolor="0.7",
            label="reference",
        )
        ax_bot.plot(
            expected_df["re"],
            expected_df["strouhal"],
            color="0.7",
            alpha=0.7,
            linewidth=0.0,
            marker="s",
            markersize=4,
            markerfacecolor="0.7",
            markeredgecolor="0.7",
            label="reference",
        )

    ax_top.legend(frameon=False, fontsize=8, loc="best")
    ax_bot.legend(frameon=False, fontsize=8, loc="best")

    fig.savefig(
        _OUTPUT_DIR / f"eig_vs_re.{ext}",
        bbox_inches="tight",
        dpi=330,
    )
    plt.close(fig)


def _plot_spectra(
    file_paths: Sequence[Path], ext: Literal["pdf", "png"] = "png"
) -> None:
    """Plot spectra."""
    df1, df2, df3, df4 = (pd.read_csv(path) for path in file_paths)

    fig, ax = plt.subplots(1, 1, figsize=(3 * _GR, 3), constrained_layout=True)

    ax.scatter(
        df1["re"],
        df1["im"],
        marker="o",
        s=45,
        color="k",
        alpha=0.7,
        label="Re = 40",
    )
    ax.scatter(
        df2["re"],
        df2["im"],
        s=45,
        marker="s",
        color="0.75",
        facecolor="0.7",
        alpha=0.6,
        label="Re = 47",
    )
    ax.scatter(
        df3["re"],
        df3["im"],
        s=45,
        marker="D",
        color="0.4",
        facecolor="0.4",
        alpha=0.6,
        label="Re = 50",
    )
    ax.scatter(
        df4["re"],
        df4["im"],
        s=45,
        marker="^",
        color="0.125",
        facecolor="0.125",
        alpha=0.6,
        label="Re = 60",
    )

    ax.axvline(0, color="k", linestyle="--", linewidth=0.8)
    ax.axhline(0, color="k", linestyle="-", linewidth=0.8)

    ax.text(0.4, 0.7, "Stable", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.text(
        0.65, 0.7, "Unstable", transform=ax.transAxes, ha="left", va="top", fontsize=8
    )

    ax.set_ylabel(r"$\Im(\lambda)$ (-)")
    ax.set_xlabel(r"$\Re(\lambda)$ (-)")
    _style_axis(ax)
    ax.legend(frameon=False, fontsize=8, loc="best")

    fig.savefig(
        _OUTPUT_DIR / f"spectra.{ext}",
        bbox_inches="tight",
        dpi=330,
    )
    plt.close(fig)


def _plot_receptivity(
    mixed_function: dfem.Function,
    output_path: Path,
    domain: tuple[tuple[float, float], tuple[float, float]] | None = None,
    fig_size: tuple[float, float] = (6, 1.5),
) -> None:
    """Plot receptivity."""
    mesh = mixed_function.function_space.mesh
    if mesh.geometry.dim != 2:
        raise ValueError("Only 2D domains are supported for static plots.")

    unused_h, receptivity_h = mixed_function.split()

    if unused_h.function_space.ufl_element().degree > 1:
        linear = define_spaces(mesh, type=FunctionSpaceType.SIMPLE)
        unused = dfem.Function(linear.velocity)
        receptivity = dfem.Function(linear.pressure)
        unused.interpolate(unused_h)
        receptivity.interpolate(receptivity_h)
    else:
        unused, receptivity = unused_h, receptivity_h

    cells, cell_types, coords = vtk_mesh(unused.function_space)

    triangle_cells: list[np.ndarray] = []
    i = 0
    cell_id = 0
    while i < len(cells):
        n = cells[i]
        if cell_types[cell_id] == 5:
            triangle_cells.append(cells[i + 1 : i + 1 + n])
        i += n + 1
        cell_id += 1

    if not triangle_cells:
        raise RuntimeError("No linear triangle cells found.")

    triangles = np.array(triangle_cells)
    xy = coords[:, :2]
    tri = Triangulation(xy[:, 0], xy[:, 1], triangles)

    receptivity_vals = as_real(receptivity.x.array)

    if domain is not None:
        (xmin, ymin), (xmax, ymax) = domain
    else:
        xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
        ymin, ymax = xy[:, 1].min(), xy[:, 1].max()

    fig, ax = plt.subplots(1, 1, figsize=fig_size, constrained_layout=True, sharex=True)

    tpc = ax.tricontourf(tri, receptivity_vals, levels=21, cmap="binary")
    ax.set_xlabel(r"$x$ (-)")
    ax.set_ylabel(r"$y$ (-)")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    circle = Circle(
        (0.0, 0.0), 0.5, fill=False, linewidth=0.8, edgecolor="black", zorder=10
    )
    ax.add_patch(circle)

    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(direction="in")

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.2)
    cbar = fig.colorbar(tpc, cax=cax, spacing="proportional")
    cbar.set_label(r"$S_w$", fontsize=9)

    cbar.locator = MaxNLocator(nbins=3)
    cbar.formatter = ScalarFormatter(useMathText=True)
    cbar.update_ticks()
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=8, direction="in")

    ext = output_path.suffix.lower().lstrip(".")
    if ext not in {"pdf", "svg", "png"}:
        raise ValueError("Output format must be one of: pdf, svg, png")
    dpi = 330 if ext == "png" else None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate the validation figures and print the Table 4.1 mesh summary."""
    _OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    mesher_cfg = load_cylinder_flow_config(_CONFIG_DIR / "geometry_fine.toml")
    mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, mesher_cfg)
    spaces = define_spaces(mesher.mesh)

    baseflow = load_function(_CASE_DIR / "baseflow", spaces)
    direct_mode = load_function(_CASE_DIR / "direct_mode", spaces, name="direct_mode")
    adjoint_mode = load_function(
        _CASE_DIR / "adjoint_mode", spaces, name="adjoint_mode"
    )
    receptivity = load_function(_CASE_DIR / "receptivity", spaces, name="receptivity")

    plot_mixed_function(
        baseflow,
        PlotMode.STATIC,
        output_path=_OUTPUT_DIR / "baseflow.pdf",
        domain=((-3, -3), (20, 3)),
        streamline_density=0,
        normalize=False,
    )
    plot_mixed_function(
        baseflow,
        PlotMode.STATIC,
        output_path=_OUTPUT_DIR / "baseflow.png",
        domain=((-3, -3), (20, 3)),
        streamline_density=0,
        normalize=False,
    )

    for ext in ("png", "pdf"):
        _plot_baseflow_data(
            _CASE_DIR.parent / "recirculation_lengths_reduced.csv",
            ext=ext,
            expected_drag_csv=_DATA_DIR / "expected_drag_x.csv",
            expected_recirc_csv=_DATA_DIR / "expected_recirc_length.csv",
        )

    for ext in ("png", "pdf"):
        plot_mixed_function(
            direct_mode,
            PlotMode.STATIC,
            output_path=_OUTPUT_DIR / f"direct_mode.{ext}",
            domain=((-3, -3), (20, 3)),
            streamline_density=0,
            normalize=True,
        )

    for ext in ("png", "pdf"):
        plot_mixed_function(
            adjoint_mode,
            PlotMode.STATIC,
            output_path=_OUTPUT_DIR / f"adjoint_mode.{ext}",
            domain=((-20, -3), (3, 3)),
            streamline_density=0,
            normalize=True,
        )

    for ext in ("png", "pdf"):
        _plot_unstable_eig(
            _CASE_DIR.parent / "sigma_vs_re.csv",
            expected=_DATA_DIR / "expected_sigma_vs_re.csv",
            ext=ext,
        )

    eigs_files = [
        _CASE_DIR.parent / "eigs_40.csv",
        _CASE_DIR.parent / "eigs_47.csv",
        _CASE_DIR.parent / "eigs_50.csv",
        _CASE_DIR.parent / "eigs_60.csv",
    ]
    for ext in ("png", "pdf"):
        _plot_spectra(eigs_files, ext=ext)

    for ext in ("png", "pdf"):
        _plot_receptivity(
            receptivity,
            output_path=_OUTPUT_DIR / f"receptivity.{ext}",
            domain=((-3, -3), (20, 3)),
        )

    num_vel_dofs, _ = spaces.velocity_dofs
    num_prs_dofs, _ = spaces.pressure_dofs
    print_mesh_summary(mesher.mesh, num_vel_dofs, num_prs_dofs)


if __name__ == "__main__":
    main()
