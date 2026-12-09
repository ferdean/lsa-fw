"""Adapt the Table 4.1 baseline mesh to the Re 60 base flow and print the refined mesh summary."""

from pathlib import Path
from typing import Final

from config import load_cylinder_flow_config
from fem.spaces import define_spaces
from lib.loggingutils import setup_logging
from meshing.adapt import adapt_mesh
from meshing.core import Mesher
from meshing.plot import get_mesh_summary
from meshing.utils import Geometry
from solver.baseflow import load_function

from scripts.figures.mesh_quality import print_mesh_summary

_ROOT: Final[Path] = Path(__file__).parents[2]
_CASE_DIR: Final[Path] = _ROOT / "cases" / "cylinder" / "geometry_fine" / "re60"
_CONFIG_DIR: Final[Path] = _ROOT / "config_files" / "2D" / "cylinder"


def main() -> None:
    """Adapt the mesh with the sizes used for Table 4.1 and print its statistics."""
    setup_logging(verbose=False)

    mesher_cfg = load_cylinder_flow_config(_CONFIG_DIR / "geometry_fine.toml")
    mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, mesher_cfg)
    spaces = define_spaces(mesher.mesh)

    baseflow = load_function(_CASE_DIR / "baseflow", spaces)

    adapted_mesher = adapt_mesh(mesher, baseflow, min_size=0.05, max_size=0.75)
    adapted_spaces = define_spaces(adapted_mesher.mesh)

    num_vel_dofs, _ = adapted_spaces.velocity_dofs
    num_prs_dofs, _ = adapted_spaces.pressure_dofs
    print_mesh_summary(adapted_mesher.mesh, num_vel_dofs, num_prs_dofs)
    old_cells = get_mesh_summary(mesher.mesh)["num_cells"]
    print(f"\t[>] Number of elements (old): {old_cells:,}")


if __name__ == "__main__":
    main()
