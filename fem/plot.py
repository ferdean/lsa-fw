"""LSA-FW FEM plotter.

Provides helper functions for visualizing FEM data, such as matrix sparsity patterns and mixed function fields.
"""

import logging
from pathlib import Path
from typing import assert_never, Final

import matplotlib.pyplot as plt
from matplotlib.contour import ContourSet
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pyvista
from dolfinx.plot import vtk_mesh
from dolfinx import fem as dfem
from matplotlib.tri import TriContourSet, Triangulation
from mpi4py import MPI
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from fem.spaces import FunctionSpaces, define_spaces, FunctionSpaceType
from meshing.plot import PlotMode
from lib.loggingutils import log_global

from .utils import iPETScBlockMatrix, iPETScMatrix

for log in ("matplotlib", "PIL.PngImagePlugin"):
    logging.getLogger(log).setLevel(logging.ERROR)
logger = logging.getLogger(__name__)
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
        "savefig.bbox": "tight",
    }
)

_DEFAULT_FIGSIZE: Final[tuple[float, float]] = (6, 3)
_SIGNED_CMAP: Final[str] = "RdBu_r"
_MAGNITUDE_CMAP: Final[str] = "turbo"
_SIGNED_BANDS: Final[int] = 33
_MAGNITUDE_BANDS: Final[int] = 32
_BODY_COLOR: Final[str] = "0.6"


def as_real(a: np.ndarray, *, part: str = "real") -> np.ndarray:
    """Represent array as real array."""
    if np.iscomplexobj(a):
        return a.real if part == "real" else a.imag
    return np.asarray(a, dtype=np.float64)


def seal_contours(contours: ContourSet) -> None:
    """Draw the band edges in the band colour, which hides the white seams that PDF viewers show between bands."""
    contours.set_edgecolor("face")
    contours.set_linewidth(0.2)


def filled_contours(
    ax: plt.Axes, tri: Triangulation, values: np.ndarray, *, signed: bool
) -> TriContourSet:
    """Draw a scalar field in colour.

    Signed fields (modes, pressure) use a blue-white-red map symmetric about zero, with zero inside the white band.
    Other fields (base flow velocity, wavemaker) use a blue-to-red rainbow map over their own range.
    Solid bodies, which the mesh leaves out, appear in grey.
    """
    if signed:
        bound = float(np.max(np.abs(values))) or 1.0
        levels = np.linspace(-bound, bound, _SIGNED_BANDS + 1)
    else:
        lower, upper = float(np.min(values)), float(np.max(values))
        levels = np.linspace(lower, upper, _MAGNITUDE_BANDS + 1)
    contours = ax.tricontourf(
        tri, values, levels=levels, cmap=_SIGNED_CMAP if signed else _MAGNITUDE_CMAP
    )
    seal_contours(contours)
    ax.set_facecolor(_BODY_COLOR)
    return contours


def spy(
    matrix_a: iPETScMatrix | iPETScBlockMatrix,
    matrix_b: iPETScMatrix | iPETScBlockMatrix,
    out_path: Path,
    *,
    spaces: FunctionSpaces | None = None,
) -> None:
    """Plot sparsity patterns of two (block) PETSc matrices side by side and export as vector graphics."""
    suffix = out_path.suffix.lower()
    if suffix not in {".pdf", ".svg"}:
        raise ValueError(
            f"Only vector formats .pdf and .svg are supported (got {suffix!r})."
        )

    if isinstance(matrix_a, iPETScBlockMatrix):
        matrix_a = matrix_a.to_aij()
    if isinstance(matrix_b, iPETScBlockMatrix):
        matrix_b = matrix_b.to_aij()

    comm_petsc = matrix_a.comm
    if matrix_b.comm != comm_petsc:
        raise RuntimeError("Both matrices must live on the same MPI communicator.")
    comm = comm_petsc.tompi4py()

    if comm.size > 1:
        log_global(
            logger,
            logging.WARNING,
            "DOF block-wise reordering for sparsity plots is only available in serial runs. "
            "This plot will show the distributed PETSc ordering instead. "
            "For block-ordered sparsity patterns, rerun with a single MPI rank.",
        )

    perm: np.ndarray | None = None
    if spaces is not None:
        _, dofs_u_loc = spaces.mixed.sub(0).collapse()
        _, dofs_p_loc = spaces.mixed.sub(1).collapse()
        dofs_u = comm.gather(dofs_u_loc, root=0)
        dofs_p = comm.gather(dofs_p_loc, root=0)
        if comm.rank == 0:
            global_dofs_u = np.sort(np.concatenate(dofs_u))
            global_dofs_p = np.sort(np.concatenate(dofs_p))
            perm = np.concatenate([global_dofs_u, global_dofs_p])

    csr_a = _to_csr_global(matrix_a)
    csr_b = _to_csr_global(matrix_b)
    if csr_a is None or csr_b is None:
        return  # Non-root ranks exit

    if perm is not None:
        csr_a = csr_a[perm, :][:, perm]
        csr_b = csr_b[perm, :][:, perm]

    fig, axes = plt.subplots(1, 2, figsize=(6, 4))
    ax_left, ax_right = axes

    ax_left.spy(csr_a, color="k", markersize=1, rasterized=True)
    ax_right.spy(csr_b, color="k", markersize=1, rasterized=True)

    ax_left.set_title(r"Linearized operator")
    ax_right.set_title(r"Mass matrix")

    for ax in (ax_left, ax_right):
        ax.set_xlabel(r"column index")
        ax.set_ylabel(r"row index")
        ax.ticklabel_format(style="plain", useOffset=False, axis="both")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    if comm.rank == 0:
        log_global(logger, logging.INFO, "Sparsity plot written to %s", out_path)


def plot_mixed_function(
    mixed_function: dfem.Function,
    mode: PlotMode,
    *,
    output_path: Path | None = None,
    title: str | None = None,
    domain: tuple[tuple[float, float], tuple[float, float]] | None = None,
    fig_size: tuple[float, float] = _DEFAULT_FIGSIZE,
    scale: float = 1.0,
    streamline_density: float = 1.0,
    signed_velocity: bool = True,
    normalize: bool = True,
) -> None:
    """Plot a function defined in a mixed velocity-pressure space.

    Set `signed_velocity` to False for a base flow, whose streamwise velocity is mostly of one sign.
    """
    match mode:
        case PlotMode.INTERACTIVE:
            _plot_mixed_function_pyvista(
                mixed_function, title=title, scale=scale, domain=domain
            )
        case PlotMode.STATIC:
            if output_path is None:
                raise ValueError("Output path must be provided for static mode.")
            _plot_mixed_function_matplotlib(
                mixed_function,
                output_path,
                domain=domain,
                fig_size=fig_size,
                streamline_density=streamline_density,
                signed_velocity=signed_velocity,
                normalize=normalize,
            )
        case _:
            assert_never(mode)


def _plot_mixed_function_pyvista(
    mixed_function: dfem.Function,
    title: str | None = None,
    scale: float = 1.0,
    domain: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    comm = mixed_function.function_space.mesh.comm

    u = mixed_function.sub(0).collapse()
    p = mixed_function.sub(1).collapse()

    cu, ctu, xu = vtk_mesh(u.function_space)
    cp, ctp, xp = vtk_mesh(p.function_space)
    gdim = u.function_space.mesh.geometry.dim

    u_vec = np.zeros((len(u.x.array) // gdim, 3))
    u_vec[:, :gdim] = u.x.array.real.reshape((-1, gdim))
    p_vec = p.x.array.real

    cu_list = comm.gather(cu, root=0)
    ctu_list = comm.gather(ctu, root=0)
    xu_list = comm.gather(xu, root=0)
    u_list = comm.gather(u_vec, root=0)

    cp_list = comm.gather(cp, root=0)
    ctp_list = comm.gather(ctp, root=0)
    xp_list = comm.gather(xp, root=0)
    p_list = comm.gather(p_vec, root=0)

    if comm.rank != 0:
        return

    c_u, ct_u, x_u = _flatten_mesh(cu_list, ctu_list, xu_list)
    c_p, ct_p, x_p = _flatten_mesh(cp_list, ctp_list, xp_list)
    u_all = np.vstack(u_list)
    p_all = np.hstack(p_list)

    grid_u = pyvista.UnstructuredGrid(c_u, ct_u, x_u)
    grid_u["velocity"] = u_all
    grid_u["u_x"] = u_all[:, 0]
    glyphs = grid_u.glyph(orient="velocity", factor=scale)

    if domain is not None:
        mask = (
            (grid_u.points[:, 0] >= domain[0][0])
            & (grid_u.points[:, 0] <= domain[1][0])
            & (grid_u.points[:, 1] >= domain[0][1])
            & (grid_u.points[:, 1] <= domain[1][1])
        )
        idx = np.nonzero(mask)[0]
        grid_u = grid_u.extract_points(
            idx, adjacent_cells=True  # type: ignore[arg-type]
        )

    plotter_u = pyvista.Plotter()
    if title:
        plotter_u.add_text(f"{title} — Velocity", position="upper_edge", font_size=12)

    ux_max = float(np.abs(grid_u["u_x"]).max())
    plotter_u.add_mesh(
        grid_u,
        scalars="u_x",
        show_edges=False,
        show_scalar_bar=True,
        clim=[-ux_max, ux_max],
        cmap=_SIGNED_CMAP,
    )
    plotter_u.add_mesh(glyphs)
    plotter_u.view_xy()  # type: ignore[call-arg]
    plotter_u.show()

    grid_p = pyvista.UnstructuredGrid(c_p, ct_p, x_p)
    grid_p["pressure"] = p_all

    if domain is not None:
        mask = (
            (grid_p.points[:, 0] >= domain[0][0])
            & (grid_p.points[:, 0] <= domain[1][0])
            & (grid_p.points[:, 1] >= domain[0][1])
            & (grid_p.points[:, 1] <= domain[1][1])
        )
        idx = np.nonzero(mask)[0]
        grid_p = grid_p.extract_points(
            idx, adjacent_cells=True  # type: ignore[arg-type]
        )
    plotter_p = pyvista.Plotter()
    if title:
        plotter_p.add_text(f"{title} — Pressure", position="upper_edge", font_size=12)
    plotter_p.add_mesh(
        grid_p,
        scalars="pressure",
        show_edges=False,
        cmap=_SIGNED_CMAP,  # type: ignore[arg-type]
        clim=[-np.abs(p_all).max(), np.abs(p_all).max()],
    )
    plotter_p.view_xy()  # type: ignore[call-arg]
    plotter_p.show()


def _normalize_to_unit_abs(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    m = np.max(np.abs(a))
    if m == 0 or not np.isfinite(m):
        return np.zeros_like(a)
    return np.clip(a / m, -1.0, 1.0)


def linearize_mixed_function(
    mixed_function: dfem.Function,
) -> tuple[dfem.Function, dfem.Function]:
    """Split a mixed function and interpolate both parts onto P1 if they are of higher degree."""
    u_h, p_h = mixed_function.split()
    if u_h.function_space.ufl_element().degree <= 1:
        return u_h, p_h

    linear = define_spaces(
        mixed_function.function_space.mesh, type=FunctionSpaceType.SIMPLE
    )
    u = dfem.Function(linear.velocity)
    p = dfem.Function(linear.pressure)
    u.interpolate(u_h)
    p.interpolate(p_h)
    return u, p


def linear_triangulation(
    function_space: dfem.FunctionSpace,
) -> tuple[Triangulation, np.ndarray]:
    """Build a matplotlib triangulation from the linear triangle cells of a function space."""
    cells, cell_types, coords = vtk_mesh(function_space)
    triangle_cells = []
    i = 0
    for cell_type in cell_types:
        n = cells[i]
        if cell_type == 5:
            triangle_cells.append(cells[i + 1 : i + 1 + n])
        i += n + 1
    if not triangle_cells:
        raise RuntimeError("No linear triangle cells found.")

    xy = coords[:, :2]
    return Triangulation(xy[:, 0], xy[:, 1], np.array(triangle_cells)), xy


def _plot_mixed_function_matplotlib(
    mixed_function: dfem.Function,
    output_path: Path,
    domain: tuple[tuple[float, float], tuple[float, float]] | None = None,
    fig_size: tuple[float, float] = _DEFAULT_FIGSIZE,
    streamline_density: float | int = 0,
    signed_velocity: bool = True,
    normalize: bool = True,
) -> None:
    mesh = mixed_function.function_space.mesh
    if mesh.geometry.dim != 2:
        raise ValueError("Only 2D domains are supported for static plots.")
    if MPI.COMM_WORLD.size > 1:
        log_global(
            logger, logging.WARNING, "Static plotting requires serial execution."
        )

    u, p = linearize_mixed_function(mixed_function)
    tri, xy = linear_triangulation(u.function_space)

    u_vals = as_real(u.x.array.reshape((-1, 2)))
    ux_vals = u_vals[:, 0]  # Only x-component is visualized
    p_vals = as_real(p.x.array)

    if normalize:
        ux_vals = _normalize_to_unit_abs(ux_vals)
        p_vals = _normalize_to_unit_abs(p_vals)

    if domain:
        (xmin, ymin), (xmax, ymax) = domain
    else:
        xmin, xmax = xy[:, 0].min(), xy[:, 0].max()
        ymin, ymax = xy[:, 1].min(), xy[:, 1].max()

    fig, axs = plt.subplots(
        2, 1, figsize=fig_size, constrained_layout=True, sharex=True
    )
    ax0, ax1 = axs

    tpc_u = filled_contours(ax0, tri, ux_vals, signed=signed_velocity)
    ax0.set_ylabel(r"$y$ (-)")
    ax0.set_xlim(xmin, xmax)
    ax0.set_ylim(ymin, ymax)

    if streamline_density > 0:
        try:
            nx, ny = 300, 300
            gx, gy = np.meshgrid(
                np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
            )
            ug = griddata(xy, u_vals[:, 0], (gx, gy), method="linear")
            vg = griddata(xy, u_vals[:, 1], (gx, gy), method="linear")
            mask = np.isnan(ug) | np.isnan(vg) | (np.hypot(ug, vg) < 1e-10)
            ug = np.ma.array(ug, mask=mask)
            vg = np.ma.array(vg, mask=mask)
            ax0.streamplot(
                gx,
                gy,
                ug,
                vg,
                color="lightgray",
                density=streamline_density,
                linewidth=0.5,
            )
        except Exception:
            log_global(
                logger,
                logging.WARNING,
                "Skipping streamlines (scipy.interpolate failed).",
            )

    tpc_p = filled_contours(ax1, tri, p_vals, signed=True)
    ax1.tricontour(tri, p_vals, levels=8, colors="k", linewidths=0.3)
    ax1.set_xlabel(r"$x$ (-)")
    ax1.set_ylabel(r"$y$ (-)")
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)

    for ax, tpc, label in zip(
        axs,
        [tpc_u, tpc_p],
        [r"$\mathbf{\tilde{u}}_{x}$", r"$\tilde{p}$"],
    ):
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(direction="in")
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="3%", pad=0.2)
        cbar = fig.colorbar(tpc, cax=cax, spacing="proportional")
        cbar.set_label(label, fontsize=9)
        cbar.solids.set_edgecolor("face")

        # Fewer, clean ticks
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


def _to_csr_global(matrix: iPETScMatrix) -> csr_matrix | None:
    mat = matrix.raw
    if "aij" not in matrix.type.lower():
        raise NotImplementedError("Only AIJ-type supported.")

    m, n = matrix.shape
    comm = mat.comm.tompi4py()
    i0, i1 = mat.getOwnershipRange()

    indptr_loc, indices_loc, data_loc = mat.getValuesCSR()

    chunks = comm.gather((i0, i1, indptr_loc, indices_loc, data_loc), root=0)
    if comm.rank != 0:
        return None

    global_indptr = np.empty(m + 1, dtype=indptr_loc.dtype)
    all_idx = []
    all_dat = []
    nnz_off = 0

    for r0, r1, ip, idx, dat in chunks:
        global_indptr[r0 : r1 + 1] = ip + nnz_off
        nnz_off += ip[-1]
        all_idx.append(idx)
        all_dat.append(dat)

    global_indptr[m] = nnz_off
    global_idx = np.concatenate(all_idx)
    global_dat = np.concatenate(all_dat)

    return csr_matrix((global_dat, global_idx, global_indptr), shape=(m, n))


def _flatten_mesh(cells, cell_types, points):
    offsets = np.cumsum([0] + [len(p) for p in points[:-1]])
    cell_data = []
    for off, blk in zip(offsets, cells):
        i = 0
        while i < len(blk):
            n = blk[i]
            cell_data.append(n)
            cell_data.extend(blk[i + 1 : i + 1 + n] + off)
            i += n + 1
    return np.array(cell_data), np.hstack(cell_types), np.vstack(points)
