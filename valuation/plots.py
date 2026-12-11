"""Shared chart style for the notebooks."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .config import FIGURES

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, GREY, GRID, PALE = "#191919", "#666666", "#e4e4e4", "#b6d5f8"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#519ced", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "figure.constrained_layout.use": True,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]), "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def usd(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
