"""Reactive cavity figures: explosion-limit verification and neutral curves of the onset of convection.

Reads the CSV files of `python -m reactive sweep` (ra = 0) and `python -m reactive neutral` and draws them over the
one-dimensional reference of `reactive.reference`. Run from the repository root, for example

    python3 -m scripts.figures.plotreactive --sweep out/reactive/fk_sweep.csv \
        --neutral out/reactive/neutral_free_slip.csv out/reactive/neutral_no_slip.csv
"""

import argparse
import math
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reactive.reference import FK_CRITICAL, critical_rayleigh, thermal_spectrum

from scripts.figures.style import style_axis

_OUTPUT_DIR: Final[Path] = Path(__file__).parents[2] / "out" / "figures"
_GR: Final[float] = (1 + math.sqrt(5)) / 2
_EXTENSIONS: Final[tuple[str, ...]] = ("png", "pdf")
_MARKERS: Final[tuple[str, ...]] = ("o", "s", "^", "D")


def _save(fig: plt.Figure, name: str) -> None:
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in _EXTENSIONS:
        fig.savefig(_OUTPUT_DIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_explosion_limit(sweep: pd.DataFrame | None) -> None:
    """Leading eigenvalue of the conduction state against fk."""
    fk = np.linspace(0.0, FK_CRITICAL * (1 - 1e-9), 200)
    sigma = [thermal_spectrum(f, num=1)[0].real for f in fk]

    fig, ax = plt.subplots(figsize=(_GR * 3, 3), constrained_layout=True)
    ax.plot(fk, sigma, color="k", linewidth=1.2, label="1D reference")
    if sweep is not None:
        ax.plot(
            sweep["fk"], sweep["re_0"], "o", color="0.4", markersize=4, label="LSA-FW"
        )
    ax.axvline(FK_CRITICAL, color="0.6", linestyle="--", linewidth=0.8)
    ax.set_xlabel(r"$\delta$ (-)")
    ax.set_ylabel(r"$\mathrm{Re}(\lambda_1)$ (-)")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "reactive_explosion_limit")


def plot_neutral_curves(
    neutral: list[pd.DataFrame], labels: list[str], width: float, stress_free: bool
) -> None:
    """Critical Rayleigh number against fk, reference modes n = 1, 2 and LSA-FW runs."""
    fk = np.linspace(0.05, 0.86, 30)
    fig, ax = plt.subplots(figsize=(_GR * 3, 3), constrained_layout=True)
    for n, style in ((1, "-"), (2, "--")):
        ra = [
            critical_rayleigh(f, n * math.pi / width, stress_free=stress_free)
            for f in fk
        ]
        ax.semilogy(
            fk, ra, style, color="k", linewidth=1.2, label=rf"1D reference, $n = {n}$"
        )
    for data, label, marker in zip(neutral, labels, _MARKERS):
        ax.semilogy(
            data["fk"],
            data["ra_c"],
            marker,
            color="0.4",
            markersize=4,
            linestyle="none",
            label=label,
        )
    ax.set_xlabel(r"$\delta$ (-)")
    ax.set_ylabel(r"$\mathrm{Ra}_c$ (-)")
    style_axis(ax)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "reactive_neutral_curves")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reactive cavity figures")
    parser.add_argument(
        "--sweep", type=Path, help="CSV of `python -m reactive sweep` at ra = 0"
    )
    parser.add_argument(
        "--neutral",
        type=Path,
        nargs="*",
        default=[],
        help="CSVs of `python -m reactive neutral`",
    )
    parser.add_argument(
        "--labels", nargs="*", default=None, help="Legend labels of the neutral CSVs"
    )
    parser.add_argument("--width", type=float, default=2.0, help="Cavity width")
    parser.add_argument(
        "--stress-free",
        action="store_true",
        help="Reference with stress-free bottom and top walls",
    )
    args = parser.parse_args()

    plot_explosion_limit(pd.read_csv(args.sweep) if args.sweep else None)
    labels = args.labels or [path.stem.replace("_", " ") for path in args.neutral]
    plot_neutral_curves(
        [pd.read_csv(path) for path in args.neutral],
        labels,
        args.width,
        args.stress_free,
    )


if __name__ == "__main__":
    main()
