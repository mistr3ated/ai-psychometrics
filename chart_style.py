"""Shared look for the book's data charts (matplotlib).

Matches diagrams/book_style.py: Helvetica Neue, pastel coral / peach / yellow,
no leading zeros. Import it, draw with the colours below, then save().
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Same values as diagrams/book_style.py
CORAL = dict(strong="#F4A3A0", fill="#FDE8E6", accent="#DE5A52")
PEACH = dict(strong="#F8C18C", fill="#FEF0E1", accent="#E58A35")
YELLOW = dict(strong="#F7DE7E", fill="#FEF8DD", accent="#C9A21C")
INK = "#222222"
GREY = "#6B6B6B"
GRID = "#E6E6E6"

# Order for charts with several series
SERIES = [CORAL["accent"], PEACH["accent"], YELLOW["accent"], "#7A9CC6", "#8DBF8B", "#B58DB6"]

# Sequential map for heatmaps: white -> coral accent
SEQ = mpl.colors.LinearSegmentedColormap.from_list("book_seq", ["#FFFFFF", CORAL["fill"], CORAL["strong"], CORAL["accent"]])
# Diverging map for signed values: peach accent <- white -> coral accent... use blue-free pair
DIV = mpl.colors.LinearSegmentedColormap.from_list("book_div", [YELLOW["accent"], YELLOW["fill"], "#FFFFFF", CORAL["fill"], CORAL["accent"]])

WIDTH = 7.0  # inches; saved at 200 dpi = 1,400 px, shown at the 700 px column


def nz(x, digits=2):
    """Number with no leading zero: .81, -.07."""
    s = f"{x:.{digits}f}"
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def nz_axis(ax, axis="y", digits=2):
    fmt = FuncFormatter(lambda v, _: nz(v, digits))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def apply():
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 26,
        "axes.labelsize": 11,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#BBBBBB",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    })


def subtitle(ax, text):
    """Grey line under the title."""
    ax.text(0, 1.03, text, transform=ax.transAxes, fontsize=10, color=GREY, va="bottom")


def save(fig, path_stem):
    """Write <stem>.png (200 dpi) and <stem>.svg."""
    fig.savefig(f"{path_stem}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(f"{path_stem}.svg", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


apply()
