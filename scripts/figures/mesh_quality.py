"""Mesh quality metrics for 2D triangular meshes, as reported in Table 4.1.

Print the summary of cylinder meshes from the repository root:

    python3 -m scripts.figures.mesh_quality config_files/2D/cylinder/geometry.toml \\
        config_files/2D/cylinder/geometry_fine.toml
"""

import argparse
from pathlib import Path

import dolfinx.mesh as dmesh
import numpy as np
from mpi4py import MPI

from config import load_cylinder_flow_config
from fem.spaces import define_spaces
from meshing.core import Mesher
from meshing.plot import get_mesh_summary
from meshing.utils import Geometry


def get_triangle_quality(mesh: dmesh.Mesh) -> tuple[float, float]:
    """Return the global minimum and mean of the radius ratio q = 2 r / R."""
    comm = mesh.comm
    tdim = mesh.topology.dim
    if tdim != 2:
        raise ValueError("triangle_quality only implemented for 2D triangular meshes.")

    mesh.topology.create_connectivity(tdim, 0)

    cell_map = mesh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local

    qualities = []

    conn = mesh.topology.connectivity(tdim, 0)
    X = mesh.geometry.x

    for cell in range(num_cells_local):
        verts = conn.links(cell)
        coords = X[verts]

        a = np.linalg.norm(coords[1] - coords[0])
        b = np.linalg.norm(coords[2] - coords[1])
        c = np.linalg.norm(coords[0] - coords[2])

        s = 0.5 * (a + b + c)
        area_sq = max(s * (s - a) * (s - b) * (s - c), 0.0)
        if area_sq <= 0.0:
            qualities.append(0.0)
            continue

        area = np.sqrt(area_sq)
        R = (a * b * c) / (4.0 * area)
        r = area / s

        q = 2.0 * r / R if R > 0 else 0.0
        qualities.append(q)

    if num_cells_local == 0:
        return 0.0, 0.0

    q_local = np.array(qualities, dtype=float)
    q_min_local = float(np.min(q_local))
    q_sum_local = float(np.sum(q_local))

    q_min_global = comm.allreduce(q_min_local, op=MPI.MIN)
    num_cells_global = comm.allreduce(num_cells_local, op=MPI.SUM)
    q_sum_global = comm.allreduce(q_sum_local, op=MPI.SUM)

    q_avg_global = q_sum_global / num_cells_global if num_cells_global > 0 else 0.0

    return q_min_global, q_avg_global


def get_mesh_dims(mesh: dmesh.Mesh) -> tuple[float, float]:
    """Return the global minimum and maximum cell size, with h the longest edge of a cell."""
    tdim = mesh.topology.dim
    if tdim != 2:
        raise ValueError("get_mesh_dims only implemented for 2D meshes.")

    mesh.topology.create_connectivity(tdim, 0)

    cell_map = mesh.topology.index_map(tdim)
    num_cells_local = cell_map.size_local

    hmin_local = np.inf
    hmax_local = 0.0

    if num_cells_local > 0:
        conn = mesh.topology.connectivity(tdim, 0)
        X = mesh.geometry.x

        for cell in range(num_cells_local):
            verts = conn.links(cell)
            coords = X[verts]

            a = np.linalg.norm(coords[1] - coords[0])
            b = np.linalg.norm(coords[2] - coords[1])
            c = np.linalg.norm(coords[0] - coords[2])

            h_cell = max(a, b, c)
            hmin_local = min(hmin_local, h_cell)
            hmax_local = max(hmax_local, h_cell)

    comm = mesh.comm
    h_min = comm.allreduce(hmin_local, op=MPI.MIN)
    h_max = comm.allreduce(hmax_local, op=MPI.MAX)

    return h_min, h_max


def print_mesh_summary(
    mesh: dmesh.Mesh, velocity_dofs: int, pressure_dofs: int
) -> None:
    """Print the mesh statistics of Table 4.1."""
    summary = get_mesh_summary(mesh)
    min_quality, avg_quality = get_triangle_quality(mesh)
    h_min, h_max = get_mesh_dims(mesh)

    print("\nMesh Summary")
    print(f"\t[>] Number of vertices: {summary['num_vertices']:,}")
    print(f"\t[>] Number of elements: {summary['num_cells']:,}")
    print(f"\t[>] Velocity DoFs (P2): {velocity_dofs:,}")
    print(f"\t[>] Pressure DoFs (P1): {pressure_dofs:,}")
    print(f"\t[>] Total DoFs: {velocity_dofs + pressure_dofs:,}")
    print(f"\t[>] Minimum quality: {min_quality:.5f}")
    print(f"\t[>] Average quality: {avg_quality:.5f}")
    print(f"\t[>] Minimum cell size h_min: {h_min:.6f}")
    print(f"\t[>] Maximum cell size h_max: {h_max:.6f}")


def main() -> None:
    """Print the Table 4.1 statistics of each given cylinder geometry config."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("geometries", type=Path, nargs="+")
    for geometry in parser.parse_args().geometries:
        mesher = Mesher.from_geometry(
            Geometry.CYLINDER_FLOW, load_cylinder_flow_config(geometry)
        )
        spaces = define_spaces(mesher.mesh)
        print(f"\n{geometry}")
        print_mesh_summary(
            mesher.mesh, spaces.velocity_dofs[1], spaces.pressure_dofs[1]
        )


if __name__ == "__main__":
    main()
