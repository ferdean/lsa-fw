"""Resolvent analysis visualisation helpers."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np

from lib.loggingutils import log_global

from .resolvent import ResolventResult

logger = logging.getLogger(__name__)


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

_GR: Final[float] = (1 + math.sqrt(5)) / 2
_SIZE: Final[tuple[float, float]] = (_GR * 4, 4)


def _gray_shade(i: int, n: int) -> str:
    """Return a grayscale level for curve ``i`` out of ``n``.

    The leading curve (i=0) is black; subsequent curves get progressively
    lighter shades so the figure stays monochrome.
    """
    if n <= 1:
        return "k"
    # Spread shades in [0.0, 0.6] so even the lightest stays readable.
    level = 0.6 * (i / (n - 1))
    return f"{level:.3f}"


def plot_amplification_curve(
    results: list[ResolventResult],
    output: Path | None = None,
    *,
    num_curves: int = 1,
    show: bool = False,
    use_strouhal: bool = True,
    positive_only: bool = True,
) -> None:
    """Plot the leading singular value curves σ_k(ω) vs ω.

    Parameters
    ----------
    results:
        Output of ``ResolventSolver.solve()``.
    output:
        If given, save the figure to this path (parent directories are created
        automatically).
    num_curves:
        Number of σ_k curves to draw (1 = leading gain only).
    show:
        Display the interactive Matplotlib window.
    use_strouhal:
        If True, plot vs St = ω/(2π) instead of ω.
    positive_only:
        If True, drop ω < 0 entries (the curve is symmetric for real operators).
    """
    if not results:
        log_global(logger, logging.WARNING, "No resolvent results to plot.")
        return

    filtered = (
        [r for r in results if (r.omega >= 0)] if positive_only else list(results)
    )
    filtered.sort(key=lambda r: r.omega)
    if not filtered:
        log_global(logger, logging.WARNING, "No results in the requested range.")
        return

    omegas = np.array([r.omega for r in filtered])
    x = omegas / math.tau if use_strouhal else omegas
    max_k = max(len(r.gains) for r in filtered)
    k = min(num_curves, max_k)
    if k == 0:
        log_global(logger, logging.WARNING, "No converged gains to plot.")
        return

    fig, ax = plt.subplots(figsize=_SIZE, constrained_layout=True)
    for i in range(k):
        gains_i = np.array(
            [r.gains[i] if i < len(r.gains) else float("nan") for r in filtered]
        )
        ax.semilogy(
            x,
            gains_i,
            marker="o",
            markersize=3,
            linewidth=1.2,
            color=_gray_shade(i, k),
            label=rf"$\sigma_{{{i + 1}}}(\omega)$",
        )

    ax.set_xlabel(
        r"$\mathrm{St} = \omega/(2\pi)$ (-)" if use_strouhal else r"$\omega$ (-)"
    )
    ax.set_ylabel(r"$\sigma$ (-)")
    ax.margins(x=0.02, y=0.05)
    ax.tick_params(direction="in")
    ax.minorticks_on()
    ax.grid(which="major", ls="-", lw=0.5, color="0.7")
    ax.grid(which="minor", ls="--", lw=0.3, color="0.7")
    if k > 1:
        ax.legend(frameon=False)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(output.with_suffix(".png"), bbox_inches="tight", dpi=150)
        log_global(logger, logging.INFO, "Amplification curve saved to %s.", output)

    if show:
        plt.show()
    else:
        plt.close(fig)


def peak_frequency(results: list[ResolventResult]) -> tuple[float, float]:
    """Return the (ω, σ₁) pair where the leading gain is maximised.

    Parameters
    ----------
    results:
        Output of ``ResolventSolver.solve()``.

    Returns
    -------
    tuple[float, float]
        ``(omega_peak, sigma_peak)``
    """
    if not results:
        raise ValueError("results list is empty")
    idx = int(np.argmax([r.gains[0] if len(r.gains) > 0 else 0.0 for r in results]))
    r = results[idx]
    return r.omega, float(r.gains[0])
