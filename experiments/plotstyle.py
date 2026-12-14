"""Shared matplotlib style (reference categorical palette, thin marks, recessive axes)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "C": "#257de0",
    "B": "#f47230",
    "D": "#00b894",
    "A": "#6a4ce2",
    "E": "#d6336c",
    "F": "#8d6708",
    "ref": "#9c9c9c",
}
TEXT = "#191919"
TEXT2 = "#666666"


def setup() -> None:
    """Apply the style globally."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 9,
            "axes.edgecolor": TEXT2,
            "axes.labelcolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def save(fig, path_stem) -> None:
    """Save as PDF and PNG."""
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png")
    plt.close(fig)
