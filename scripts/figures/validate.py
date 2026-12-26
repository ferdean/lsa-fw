"""Validation figures of Ch. 4 and the Table 4.1 mesh summary, from the outputs of `scripts.campaign.cylinder`.

Run from the repository root:

    python3 -m scripts.figures.validate --sweep-mesh geometry --field-mesh geometry_fine
"""

import argparse
import math
from pathlib import Path
from typing import Final, Literal

import dolfinx.fem as dfem
import matplotlib.pyplot as plt
import pandas as pd
from fem.plot import (
    as_real,
    filled_contours,
    linear_triangulation,
    linearize_mixed_function,
    plot_mixed_function,
)
from fem.spaces import define_spaces
from meshing.core import Mesher
from meshing.plot import PlotMode
from meshing.utils import Geometry
from solver.baseflow import load_function
from config import load_cylinder_flow_config
from lib.loggingutils import setup_logging
from matplotlib.patches import Circle

from scripts.figures.mesh_quality import print_mesh_summary
from scripts.figures.style import add_colorbar, style_axis

setup_logging(verbose=False)

_ROOT: Final[Path] = Path(__file__).parents[2]
_CASES_DIR: Final[Path] = _ROOT / "cases" / "cylinder"
_CONFIG_DIR: Final[Path] = _ROOT / "config_files" / "2D" / "cylinder"
_LITERATURE_CSV: Final[Path] = Path(__file__).parent / "data" / "literature.csv"
_OUTPUT_DIR: Final[Path] = _ROOT / "out" / "figures"
_BASEFLOW_RE_MAX: Final[float] = 50.0
_SPECTRA_MARKERS: Final[tuple[tuple[str, str], ...]] = (
    ("o", "k"),
    ("s", "0.7"),
    ("D", "0.4"),
    ("^", "0.125"),
)
_GR: Final[float] = (1 + math.sqrt(5)) / 2
_EXTENSIONS: Final[tuple[Literal["png", "pdf"], ...]] = ("png", "pdf")


def _literature(quantity: str) -> pd.DataFrame:
    """Literature values of one quantity, in the conventions of the code."""
    df = pd.read_csv(_LITERATURE_CSV)
    return df[df["quantity"] == quantity]


def _plot_baseflow_data(file_path: Path, ext: Literal["pdf", "png"] = "png") -> None:
    """Plot drag and recirculation length against Re with the literature values."""
    df = pd.read_csv(file_path)
    df = df[df["re"] <= _BASEFLOW_RE_MAX]
    expected_drag = _literature("drag_x")
    expected_recirc = _literature("recirculation_length")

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

    if not expected_drag.empty:
        ax_top.plot(
            expected_drag["re"],
            expected_drag["value"],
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
    style_axis(ax_top)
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

    if not expected_recirc.empty:
        ax_bot.plot(
            expected_recirc["re"],
            expected_recirc["value"],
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
    style_axis(ax_bot)
    ax_bot.legend(frameon=False, fontsize=8, loc="best")

    fig.savefig(
        _OUTPUT_DIR / f"drag_and_recirculation_subplots_vs_re.{ext}",
        bbox_inches="tight",
        dpi=330,
    )
    plt.close(fig)


def _plot_unstable_eig(file_path: Path, ext: Literal["pdf", "png"] = "png") -> None:
    """Plot the leading eigenvalue against Re, with the literature critical points (zero growth, St_c)."""
    df = pd.read_csv(file_path)
    re_c = _literature("re_c").set_index("source")["value"]
    st_c = _literature("st_c").set_index("source")["value"]
    sources = re_c.index.intersection(st_c.index)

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
    style_axis(ax_top)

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
    style_axis(ax_bot)

    if not sources.empty:
        ax_top.plot(
            re_c[sources],
            [0.0] * len(sources),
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
            re_c[sources],
            st_c[sources],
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
    spectra: dict[float, Path], ext: Literal["pdf", "png"] = "png"
) -> None:
    """Plot the physical eigenvalues nearest to the shift, the same number for every Reynolds number.

    The solver returns eigenvalues around a shift in the upper half-plane. The operators are real, so their complex
    conjugates are eigenvalues too and are drawn as well. The spurious lambda = 1 modes are removed.
    """
    data = {re: pd.read_csv(path) for re, path in spectra.items()}
    data = {re: df[~df["spurious"]] for re, df in data.items()}
    count = min(len(df) for df in data.values())
    fig, ax = plt.subplots(1, 1, figsize=(3 * _GR, 3), constrained_layout=True)

    for (re, df), (marker, color) in zip(data.items(), _SPECTRA_MARKERS):
        nearest = df.head(count)
        ax.scatter(
            pd.concat([nearest["real"], nearest["real"]]),
            pd.concat([nearest["imag"], -nearest["imag"]]),
            marker=marker,
            s=45,
            color=color,
            facecolor=color,
            alpha=0.6,
            label=f"Re = {re:g}",
        )

    ax.axvline(0, color="k", linestyle="--", linewidth=0.8)
    ax.axhline(0, color="k", linestyle="-", linewidth=0.8)

    for label, offset, alignment in (
        ("Stable", -12, "right"),
        ("Unstable", 12, "left"),
    ):
        ax.annotate(
            label,
            xy=(0.0, 0.7),
            xycoords=ax.get_xaxis_transform(),
            xytext=(offset, 0),
            textcoords="offset points",
            ha=alignment,
            va="top",
            fontsize=8,
        )

    ax.set_ylabel(r"$\Im(\lambda)$ (-)")
    ax.set_xlabel(r"$\Re(\lambda)$ (-)")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=8, loc="center left")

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

    unused, receptivity = linearize_mixed_function(mixed_function)
    tri, xy = linear_triangulation(unused.function_space)

    receptivity_vals = as_real(receptivity.x.array)

    if domain is not None:
        (xmin, ymin), (xmax, ymax) = domain
    else:
        xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
        ymin, ymax = xy[:, 1].min(), xy[:, 1].max()

    fig, ax = plt.subplots(1, 1, figsize=fig_size, constrained_layout=True, sharex=True)

    tpc = filled_contours(ax, tri, receptivity_vals, signed=False)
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

    add_colorbar(fig, ax, tpc, r"$S_w$")

    ext = output_path.suffix.lower().lstrip(".")
    if ext not in {"pdf", "svg", "png"}:
        raise ValueError("Output format must be one of: pdf, svg, png")
    dpi = 330 if ext == "png" else None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=Path, default=_CASES_DIR)
    parser.add_argument("--sweep-mesh", default="geometry")
    parser.add_argument("--field-mesh", default="geometry_fine")
    parser.add_argument("--field-re", type=float, default=60.0)
    parser.add_argument(
        "--spectra-re", type=float, nargs="+", default=[40.0, 47.0, 50.0, 60.0]
    )
    return parser


def main() -> None:
    """Generate the validation figures and print the Table 4.1 mesh summary."""
    args = _parser().parse_args()
    _OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    sweep_dir = args.cases / args.sweep_mesh
    field_dir = args.cases / args.field_mesh / f"re{args.field_re:g}"

    mesher_cfg = load_cylinder_flow_config(_CONFIG_DIR / f"{args.field_mesh}.toml")
    mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, mesher_cfg)
    spaces = define_spaces(mesher.mesh)

    baseflow = load_function(field_dir / "baseflow", spaces)
    direct_mode = load_function(field_dir / "direct_mode", spaces, name="direct_mode")
    adjoint_mode = load_function(
        field_dir / "adjoint_mode", spaces, name="adjoint_mode"
    )
    receptivity = load_function(field_dir / "receptivity", spaces, name="receptivity")

    for ext in _EXTENSIONS:
        plot_mixed_function(
            baseflow,
            PlotMode.STATIC,
            output_path=_OUTPUT_DIR / f"baseflow.{ext}",
            domain=((-3, -3), (20, 3)),
            streamline_density=0,
            signed_velocity=False,
            normalize=False,
        )
        _plot_baseflow_data(sweep_dir / "baseflow_quantities.csv", ext=ext)
        plot_mixed_function(
            direct_mode,
            PlotMode.STATIC,
            output_path=_OUTPUT_DIR / f"direct_mode.{ext}",
            domain=((-3, -3), (20, 3)),
            streamline_density=0,
            normalize=True,
        )
        plot_mixed_function(
            adjoint_mode,
            PlotMode.STATIC,
            output_path=_OUTPUT_DIR / f"adjoint_mode.{ext}",
            domain=((-20, -3), (3, 3)),
            streamline_density=0,
            normalize=True,
        )
        _plot_unstable_eig(sweep_dir / "leading_eigenvalues.csv", ext=ext)
        _plot_spectra(
            {re: sweep_dir / f"re{re:g}" / "eigenvalues.csv" for re in args.spectra_re},
            ext=ext,
        )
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
