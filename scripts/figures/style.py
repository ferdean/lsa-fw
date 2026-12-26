"""Plot style shared by the figure scripts."""

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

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


def style_axis(ax: plt.Axes) -> None:
    """Apply common axis styling for line/scatter plots."""
    ax.margins(x=0.02, y=0.05)
    ax.tick_params(direction="in")
    ax.minorticks_on()
    ax.grid(which="major", ls="-", lw=0.5, color="0.7")
    ax.grid(which="minor", ls="--", lw=0.3, color="0.7")


def add_colorbar(
    fig: plt.Figure, ax: plt.Axes, mappable: ScalarMappable, label: str
) -> None:
    """Attach a slim colorbar with three ticks to the right of a field plot."""
    cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.2)
    cbar = fig.colorbar(mappable, cax=cax, spacing="proportional")
    cbar.set_label(label, fontsize=9)
    cbar.solids.set_edgecolor("face")
    cbar.locator = MaxNLocator(nbins=3)
    cbar.formatter = ScalarFormatter(useMathText=True)
    cbar.update_ticks()
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=8, direction="in")
