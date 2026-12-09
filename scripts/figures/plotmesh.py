import logging
from pathlib import Path

import numpy as np
from fem.bcs import define_bcs
from fem.spaces import FunctionSpaceType, define_spaces
from solver.baseflow import BaseFlowSolver
from dolfinx.mesh import Mesh
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator, AutoMinorLocator

from meshing.core import Mesher
from meshing.utils import Geometry
from meshing.plot import gather_mesh_from_ranks
from meshing.adapt import adapt_mesh
from config import load_bc_config, load_cylinder_flow_config, load_facet_config
from lib.loggingutils import log_global, setup_logging


logger = logging.getLogger(__name__)
setup_logging(verbose=False)

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["LM Sans 10"],
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)


def _mesh_segments_2d(mesh: Mesh) -> np.ndarray:
    if mesh.topology.dim != 2:
        raise NotImplementedError("Only 2D meshes supported.")
    comm = mesh.comm
    if comm.size > 1:
        gathered, _ = gather_mesh_from_ranks(mesh, tags=None)
        if comm.rank != 0:
            return np.empty((0, 2, 2))
        mesh = gathered  # type: ignore[assignment]
    mesh.topology.create_connectivity(1, 0)
    conn = mesh.topology.connectivity(1, 0)
    xy = (
        mesh.geometry.x[:, :2]
        if mesh.geometry.dim >= 2
        else np.c_[mesh.geometry.x[:, 0], 0.0]
    )
    segs: list[np.ndarray] = []
    n_facets = mesh.topology.index_map(1).size_local
    for f in range(n_facets):
        vids = conn.links(f)
        if vids.size < 2:
            continue
        pts = xy[np.asarray(vids, dtype=np.int64)]
        if pts.shape[0] == 2:
            segs.append(pts)
        else:
            segs.extend([pts[i : i + 2] for i in range(pts.shape[0] - 1)])
    return np.asarray(segs)


def _axes_style(
    ax: plt.Axes,
    *,
    show_ticks=True,
    spine_width=0.8,
    in_tick_length=3.0,
    minor_ticks=True,
    tick_labelsize=8,
):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(spine_width)
        spine.set_color("black")
    if show_ticks:
        ax.tick_params(
            which="both",
            direction="in",
            length=in_tick_length,
            top=True,
            right=True,
            labelsize=tick_labelsize,
            colors="black",
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins="auto"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins="auto"))
        if minor_ticks:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.yaxis.set_minor_locator(AutoMinorLocator())
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def _draw_mesh_on_ax(
    ax: plt.Axes,
    segments: np.ndarray,
    *,
    bounds: tuple[float, float, float, float] | None,
    margin_frac: float,
    linewidth: float,
):
    if bounds is None:
        xmin = float(segments[:, :, 0].min())
        xmax = float(segments[:, :, 0].max())
        ymin = float(segments[:, :, 1].min())
        ymax = float(segments[:, :, 1].max())
    else:
        xmin, xmax, ymin, ymax = map(float, bounds)
    dx, dy = xmax - xmin, ymax - ymin
    if dx <= 0 or dy <= 0:
        raise ValueError("Invalid bounds: non-positive width/height.")
    xmin -= dx * margin_frac
    xmax += dx * margin_frac
    ymin -= dy * margin_frac
    ymax += dy * margin_frac
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("none")
    lc = LineCollection(
        segments,  # type: ignore[arg-type]
        linewidths=linewidth,
        colors="black",
        antialiased=True,
        clip_on=True,
    )
    ax.add_collection(lc)
    return dx, dy


def save_two_meshes_subplots(
    mesh_top: Mesh,
    mesh_bottom: Mesh,
    *,
    outfile: Path,
    bounds_top: tuple[float, float, float, float] | None = None,
    bounds_bottom: tuple[float, float, float, float] | None = None,
    sharex: bool = True,
    figure_width_in: float = 6.0,
    margin_frac: float = 0.02,
    linewidth: float = 0.25,
    xlabel: str = r"$x$ (-)",
    ylabel_top: str = r"$y$ (-)",
    ylabel_bottom: str = r"$y$ (-)",
) -> None:
    seg_top = _mesh_segments_2d(mesh_top)
    seg_bot = _mesh_segments_2d(mesh_bottom)
    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(figure_width_in, 4.0), sharex=sharex, constrained_layout=False
    )
    fig.patch.set_alpha(0.0)
    dx0, dy0 = _draw_mesh_on_ax(
        ax0, seg_top, bounds=bounds_top, margin_frac=margin_frac, linewidth=linewidth
    )
    dx1, dy1 = _draw_mesh_on_ax(
        ax1, seg_bot, bounds=bounds_bottom, margin_frac=margin_frac, linewidth=linewidth
    )
    _axes_style(ax0, show_ticks=False)
    _axes_style(ax1, show_ticks=False)
    ax0.set_ylabel(ylabel_top)
    ax1.set_ylabel(ylabel_bottom)
    ax1.set_xlabel(xlabel)
    aspect0 = dy0 / dx0 if dx0 > 0 else 1.0
    aspect1 = dy1 / dx1 if dx1 > 0 else 1.0
    total_h = figure_width_in * (aspect0 + aspect1)
    fig.set_size_inches(figure_width_in, max(total_h, 0.5))
    fig.tight_layout(pad=0.3)
    ext = outfile.suffix.lower()
    if ext not in {".pdf", ".svg"}:
        raise ValueError("Use .pdf or .svg for vector output.")
    fig.savefig(
        outfile,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=300,
        metadata={"Creator": "LSA-FW matplotlib mesh plotter (subplots)"},
    )
    plt.close(fig)
    log_global(logger, logging.INFO, "Saved mesh subplot to %s", outfile)


def save_mesh(
    mesh: Mesh,
    *,
    outfile: Path,
    bounds: tuple[float, float, float, float] | None = None,
    figure_width_in: float = 6.0,
    margin_frac: float = 0.02,
    linewidth: float = 0.25,
    show_ticks: bool = False,
    xlabel: str = r"$x$ (-)",
    ylabel: str = r"$y$ (-)",
) -> None:
    """Save a single 2D mesh as a vector line drawing (.pdf/.svg)."""
    segments = _mesh_segments_2d(mesh)

    fig, ax = plt.subplots(figsize=(figure_width_in, 1.0))
    fig.patch.set_alpha(0.0)

    dx, dy = _draw_mesh_on_ax(
        ax,
        segments,
        bounds=bounds,
        margin_frac=margin_frac,
        linewidth=linewidth,
    )

    # Style & labels
    _axes_style(ax, show_ticks=show_ticks, minor_ticks=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Size the figure to the mesh aspect
    aspect = dy / dx if dx > 0 else 1.0
    fig.set_size_inches(figure_width_in, max(figure_width_in * aspect, 0.5))
    fig.tight_layout(pad=0.3)

    ext = outfile.suffix.lower()
    if ext not in {".pdf", ".svg"}:
        raise ValueError("Use .pdf or .svg for vector output.")

    fig.savefig(
        outfile,
        transparent=True,
        bbox_inches="tight",
        pad_inches=0.02,
        dpi=300,
        metadata={"Creator": "LSA-FW matplotlib mesh plotter (single)"},
    )
    plt.close(fig)
    log_global(logger, logging.INFO, "Saved mesh to %s", outfile)


_ROOT = Path(__file__).parents[2]
_INPUT_PATH = _ROOT / "config_files" / "2D" / "cylinder"
_OUTPUT_PATH = _ROOT / "out" / "figures"


def main() -> None:
    """Plot the fine cylinder mesh and its adaptation to the Re 60 base flow, as in Table 4.1."""
    _OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    cylinder_cfg = load_cylinder_flow_config(_INPUT_PATH / "geometry_fine.toml")
    facet_cfg = load_facet_config(_INPUT_PATH / "facets.toml")
    bcs_cfg = load_bc_config(_INPUT_PATH / "bcs.toml")

    mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, cylinder_cfg)
    mesher.mark_boundary_facets(facet_cfg)
    spaces = define_spaces(mesher.mesh, FunctionSpaceType.TAYLOR_HOOD)
    bcs = define_bcs(mesher, spaces, bcs_cfg)
    bf_solver = BaseFlowSolver(spaces, re=60.0, bcs=bcs, tags=mesher.facet_tags)
    baseflow = bf_solver.solve(ramp=True, show_plot=False, steps=2)

    refined_mesh = adapt_mesh(mesher, baseflow, min_size=0.05, max_size=0.75)

    save_two_meshes_subplots(
        mesher.mesh,
        refined_mesh.mesh,
        outfile=_OUTPUT_PATH / "meshes.pdf",
        bounds_top=(-5, 20, 0, 5),
        bounds_bottom=(-5, 20, 0, 5),
    )


if __name__ == "__main__":
    main()
