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
- The Python packages pinned in `requirements.txt`
- Preconfigured Python interpreter in `.vscode/settings.json`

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
- To install extra Python packages, add them with a pinned version to `requirements.txt` and rebuild the container.

## Manual Setup (Optional)

If you prefer to run outside Docker, you must install:

- `dolfinx` via `conda` or `pip`
- `gmsh` (with `gmsh-sdk`)
- `pyvista`, `vtk`, `mpi4py`, `scipy`

See: https://fenicsproject.org/ for detailed installation instructions.
