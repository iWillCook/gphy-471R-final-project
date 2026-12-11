"""
plot_style.py
Shared figure settings for the 05 scripts: colors, fonts, save helper (helper module, not run directly).
"""

import matplotlib.pyplot as plt
import config as c

# Colors (colorblind-safe; first 3 used together)
blue = "#257de0"     # main series (e.g. rf_full)
orange = "#f47230"   # highlight (e.g. Cottonwood stations)
aqua = "#00b894"     # 3rd series
gray = "#9c9c9c"     # reference lines, flagged px, context
ink = "#191919"      # text
ink2 = "#666666"     # secondary text

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": ink2, "axes.labelcolor": ink,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
    "xtick.color": ink2, "ytick.color": ink2,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    """Save PNG to figures/ + close. in: figure, file name w/o extension"""
    c.figs_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(c.figs_dir / f"{name}.png")
    plt.close(fig)
    print(f"Saved figures/{name}.png")