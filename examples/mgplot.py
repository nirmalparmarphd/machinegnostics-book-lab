# Shared colours for the example plots: colour edition and greyscale edition.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOUR = dict(gn="#009485", std="#6B6B6B", bad="#D84315", true="black", c3="#00B8D4", suffix="")
GREY = dict(gn="#444444", std="#999999", bad="#000000", true="black", c3="#BBBBBB", suffix="_bw")


def tidy(*axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)


def save(fig, name, pal):
    fig.tight_layout()
    fig.savefig(f"{name}{pal['suffix']}.png", dpi=300)
    plt.close(fig)


def interval_rows(ax, rows, pal, xlabel):
    """Interval analysis, one row per sample: the readings (ticks), the
    sample bounds (line), the typical data interval (light band), the
    tolerance interval (dark band) and the centre Z0 (diamond).
    rows: list of (label, readings, IntervalAnalysis results)."""
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    n = len(rows)
    for i, (label, z, r) in enumerate(rows):
        k = n - 1 - i
        ax.plot(z, np.full(len(z), k + 0.32), "|", color=pal["true"], ms=6, alpha=0.6)
        ax.plot([r["LSB"], r["USB"]], [k, k], color=pal["std"], lw=1.2, marker="|", ms=12)
        ax.fill_between([r["ZL"], r["ZU"]], k - 0.12, k + 0.12, color=pal["c3"], alpha=0.55, lw=0)
        ax.plot([r["Z0L"], r["Z0U"]], [k, k], color=pal["gn"], lw=7, solid_capstyle="projecting")
        ax.plot(r["Z0"], k, "D", color=pal["true"], ms=3.5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
    ax.set_ylim(-0.6, n - 0.25)
    ax.set_xlabel(xlabel)
    ax.legend(handles=[Line2D([], [], color=pal["true"], marker="|", ls="", ms=7, label="readings"),
                       Line2D([], [], color=pal["std"], marker="|", lw=1.2, ms=10, label="sample bounds"),
                       Patch(color=pal["c3"], alpha=0.55, label="typical data interval"),
                       Line2D([], [], color=pal["gn"], lw=6, label="tolerance interval"),
                       Line2D([], [], color=pal["true"], marker="D", ls="", ms=4, label="centre $Z_0$")],
              fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
              handlelength=1.6, columnspacing=1.2)
    tidy(ax)
