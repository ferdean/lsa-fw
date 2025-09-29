from pathlib import Path
from typing import Final
import dolfinx.fem as dfem
import numpy as np
from FEM.bcs import define_bcs
from FEM.plot import plot_mixed_function
from FEM.spaces import define_spaces
from FEM.utils import Scalar, iPETScMatrix
from Meshing.core import Mesher
from Meshing.plot import PlotMode
from Meshing.utils import Geometry
from Sensitivity import EigenSensitivitySolver
from Solver.baseflow import export_function, load_function
from Solver.eigen import EigenSolver
from Solver.utils import PreconditionerType, iSTType
from config import load_bc_config, load_cylinder_flow_config, load_facet_config
from lib.loggingutils import setup_logging

setup_logging(verbose=True)

if Scalar is np.float64:
    raise RuntimeError("This script requires a complex (complex128) PETSc/SLEPc build.")

__example_name = "wide_domain"

SAVE_DIR: Final[Path] = Path("cases") / "cylinder"
CFG_DIR: Final[Path] = Path("config_files") / "2D" / "cylinder"

cylinder_cfg = load_cylinder_flow_config(CFG_DIR / "geometry.toml")
bcs_cfg = load_bc_config(CFG_DIR / "bcs.toml")
facet_cfg = load_facet_config(CFG_DIR / "facets.toml")

mesher = Mesher.from_geometry(Geometry.CYLINDER_FLOW, cylinder_cfg)
mesher.mark_boundary_facets(facet_cfg)

spaces = define_spaces(mesher.mesh)
bcs = define_bcs(mesher, spaces, bcs_cfg)

baseflow = load_function(SAVE_DIR / f"{__example_name}" / "baseflow", spaces=spaces)
plot_mixed_function(baseflow, PlotMode.INTERACTIVE, scale=0.0)

A = iPETScMatrix.from_path(SAVE_DIR / "matrices" / f"{__example_name}" / "A.mtx")
M = iPETScMatrix.from_path(SAVE_DIR / "matrices" / f"{__example_name}" / "M.mtx")
A.assemble()
M.assemble()


es = EigenSolver(A, M)
es.solver.set_st_type(iSTType.SINVERT)
es.solver.set_target(-0.04 + 0.76j)
es.solver.set_st_pc_type(PreconditionerType.LU)
eigen_pairs = es.solve()

for eval, evec in eigen_pairs:
    efunc = dfem.Function(spaces.mixed)
    efunc.x.array[:] = evec.real.as_array()
    plot_mixed_function(
        efunc,
        PlotMode.STATIC,
        scale=0.0,
        output_path=SAVE_DIR / "figs" / f"eig_{eval.real:.4f}_{eval.imag:.4f}.pdf",
    )

# sense_solver = EigenSensitivitySolver(
#     spaces, bcs, baseflow, 60, A=A, M=M, tags=mesher.facet_tags, target=-0.04 + 0.72j
# )

# sigma, direct_mode = sense_solver.solve_direct_mode(-0.04 + 0.72j)
# adjoint_mode = sense_solver.solve_adjoint_mode(sigma, direct_mode)

# export_function(direct_mode, SAVE_DIR / "sens_eigs", name="direct_mode")
# export_function(adjoint_mode, SAVE_DIR / "sens_eigs", name="adjoint_mode")

# plot_mixed_function(direct_mode, PlotMode.INTERACTIVE, scale=0.0)
# plot_mixed_function(adjoint_mode, PlotMode.INTERACTIVE, scale=0.0)
