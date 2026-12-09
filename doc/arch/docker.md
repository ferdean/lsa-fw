# Docker Setup for LSA-FW

This document explains how to configure and run the LSA-FW project inside a pre-configured Docker container using Visual Studio Code.


## Overview

The recommended way to run the LSA-FW project is inside a VS Code DevContainer.  
This ensures that all required dependencies (e.g., FEniCSx, GMSH, PyVista, MPI) are available and correctly configured.


## Prerequisites

Ensure the following tools are installed on your machine:

- **Docker**  
  [Download Docker](https://www.docker.com/products/docker-desktop)

- **Visual Studio Code**  
  [Download VS Code](https://code.visualstudio.com/)

- **VS Code Extensions**:
  - [Remote - Containers](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers) (`ms-vscode-remote.remote-containers`)
  - [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) (`ms-python.python`)


## Getting Started

### Clone the Repository

Run the following commands in your terminal:

```bash
git clone https://github.com/ferdean/lsa-fw.git
cd lsa-fw
```

### Reopen in DevContainer

- Open the project in VS Code.
- When prompted, click:  
  **“Reopen in Container”**

If no prompt appears, press `F1` → **“Reopen in Container”**

VS Code will now:

- Build a Docker image based on `.devcontainer/devcontainer.json`
- Mount your project folder into the container
- Open a terminal inside the container, with all tools preinstalled

## Environment Details

The image is built from the root `Dockerfile` on top of `dolfinx/dolfinx:v0.9.0` and provides:

- DOLFINx 0.9.0 with PETSc and SLEPc 3.22, in real and complex builds
- `GMSH` (for mesh generation)
- `PyVista` (for visualization)
- The Python packages declared in `pyproject.toml` and pinned in `uv.lock`, installed with [uv](https://docs.astral.sh/uv/)
- Preconfigured Python interpreter in `.vscode/settings.json`

## Python Environments

The image holds two Python environments on the same interpreter (Python 3.12):

| Environment | Managed by | Contents |
|---|---|---|
| `/dolfinx-env` | the base image | DOLFINx, Basix, UFL, FFCx, `mpi4py`, `petsc4py`, `slepc4py`, NumPy 2.0.2 |
| `/opt/lsa-fw-env` | uv | everything in `uv.lock` (dependencies and the `dev` group) |

`/opt/lsa-fw-env` is the active environment (`VIRTUAL_ENV`, first on `PATH`, and `UV_PROJECT_ENVIRONMENT`).
A `.pth` file appends `/dolfinx-env/lib/python3.12/site-packages` to its search path, so the FEniCSx stack is importable while uv never sees or changes it.
The DOLFINx module itself is selected by `PYTHONPATH`, which the mode scripts below switch.
The FEniCSx stack is not declared in `pyproject.toml`: DOLFINx is not on PyPI, and PETSc, SLEPc and their bindings are only published there as source distributions.
NumPy is pinned to the version the image built `petsc4py` against.

Common commands, from the repository root inside the container:

```bash
uv run pytest tests              # sync the environment if needed, then run
uv add <package>==<version>      # add a runtime dependency, update uv.lock and sync
uv add --dev <package>==<version>
uv lock --upgrade-package <package>
uv sync --locked                 # reinstall exactly what uv.lock lists
```

`python ...` and `python -m ...` work as before, since `/opt/lsa-fw-env/bin` is first on `PATH`.
Rebuild the container after changing `pyproject.toml` or `uv.lock` if the change should persist in the image.

The container starts in complex mode. To switch the current shell to real mode, or back, run

```bash
source /usr/local/bin/dolfinx-real-mode
source /usr/local/bin/dolfinx-complex-mode
```

`python diagnose_build.py` shows the active mode.

The same image can be used without VS Code:

```bash
docker build -t lsa-fw .
docker run --rm -it -v "$PWD":/workspaces/lsa-fw -w /workspaces/lsa-fw lsa-fw bash
```

## Verifying Installation

Run the test suite in both modes:

```bash
python -m pytest tests
bash -c "source /usr/local/bin/dolfinx-real-mode && python -m pytest tests"
```

## Tips and Troubleshooting

- As the project becomes larger, consider increasing Docker memory in Docker Desktop settings.
- To install extra Python packages, use `uv add` (see above), commit `pyproject.toml` and `uv.lock`, and rebuild the container.

## Manual Setup (Optional)

If you prefer to run outside Docker, you must install:

- `dolfinx` via `conda` or `pip`
- `gmsh` (with `gmsh-sdk`)
- `pyvista`, `vtk`, `mpi4py`, `scipy`

See: https://fenicsproject.org/ for detailed installation instructions.
