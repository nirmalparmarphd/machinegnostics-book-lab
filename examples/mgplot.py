# Shared colours for the example plots: colour edition and greyscale edition.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOUR = dict(gn="#009485", std="#6B6B6B", bad="#D84315", true="black", c3="#00B8D4", suffix="")
# Greyscale: no tone lighter than #A0A0A0, so every line survives print.
GREY = dict(gn="#444444", std="#777777", bad="#000000", true="black", c3="#A0A0A0", suffix="_bw")


def tidy(*axes):
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)


def save(fig, name, pal):
    if pal["suffix"] == "_bw":           # thicker lines read better in greyscale print
        for ax in fig.axes:
            for line in ax.get_lines():
                line.set_linewidth(max(1.0, 1.35 * line.get_linewidth()))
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


def gdf_panels(axes, fits, pal, xlabel, z=None, loc="upper left"):
    """One panel per fitted distribution: the distribution function
    (solid, left axis) with its density overlaid (dashed, right axis).
    fits: list of (fitted EGDF/ELDF, name), one per axis in axes;
    z: the readings, drawn as ticks under each panel."""
    import numpy as np
    from matplotlib.lines import Line2D
    for ax, (gdf, name) in zip(axes, fits):
        r = gdf.results()
        x = gdf.di_points_n
        df = r[f"{name.lower()}_points"]
        ax.plot(x, df, color=pal["gn"], lw=1.6)
        ax.set_ylim(-0.08, 1.05)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"{name} (distribution function)")
        tw = ax.twinx()
        pdf = np.asarray(r["pdf_points"])
        tw.plot(x, pdf, color=pal["std"], lw=1.4, ls="--")
        tw.set_ylim(-0.08 * pdf.max(), 1.05 * pdf.max())
        tw.set_ylabel("density")
        tw.spines["top"].set_visible(False)
        if z is not None:
            ax.plot(z, np.full(len(z), -0.04), "|", color=pal["true"], ms=6, alpha=0.7)
        ax.legend(handles=[Line2D([], [], color=pal["gn"], lw=1.6, label=name),
                           Line2D([], [], color=pal["std"], lw=1.4, ls="--", label=f"{name} density")]
                  + ([Line2D([], [], color=pal["true"], marker="|", ls="", ms=7, label="readings")]
                     if z is not None else []),
                  fontsize=8, frameon=False, loc=loc)
        ax.spines["top"].set_visible(False)


def gdf_bounds(ax, gdf, name, pal, title=None, extra=(), legend_loc="center right"):
    """A fitted distribution function in the style of the library's plot(),
    drawn with line styles that also work in greyscale: the function (solid,
    left axis) with the readings (circles), the KS targets (squares), the
    density (dashed, right axis), the data bounds (thin solid), the probable
    bounds (dotted, grey band beyond the data bounds) and Z0 (dash-dot).
    gdf: fitted EGDF/ELDF/QGDF/QLDF with flush=False.
    extra: (x, label, style) vertical lines to add, e.g. sample bounds."""
    import numpy as np
    from matplotlib.patches import Patch
    r, p = gdf.results(), gdf.params
    x, F, d = gdf.di_points_n, r[f"{name.lower()}_points"], r["pdf_points"]
    z = np.sort(np.asarray(p["data"], float))
    N = len(z)
    span = p["DUB"] - p["DLB"]
    lo, hi = p["DLB"] - 0.07 * span, p["DUB"] + 0.07 * span
    ink, mid = pal["true"], pal["std"]
    keep = (x >= lo) & (x <= hi)
    for a, b in ((lo, p["DLB"]), (p["DUB"], hi)):
        ax.axvspan(a, b, color="#E3E3E3", lw=0, zorder=0)
    ax.plot(x[keep], F[keep], color=ink, lw=1.6, label=name)
    ax.plot(z, np.interp(z, x, F), "o", mfc="white", mec=ink, ms=4, label="readings")
    ax.plot(z, (2 * np.arange(1, N + 1) - 1) / (2 * N), "s", mfc="none", mec=mid,
            ms=3.5, label="KS points")
    ax.axvline(p["DLB"], color=ink, lw=0.8, label=f"DLB = {p['DLB']:.2f}")
    ax.axvline(p["DUB"], color=ink, lw=0.8, label=f"DUB = {p['DUB']:.2f}")
    for key in ("LB", "UB"):
        if lo < p[key] < hi:
            ax.axvline(p[key], color=ink, lw=0.8, ls=":", label=f"{key} = {p[key]:.2f}")
    ax.axvline(r["z0"], color=ink, lw=0.9, ls="-.", label=f"$Z_0$ = {r['z0']:.2f}")
    for xv, lab, ls in extra:
        ax.axvline(xv, color=mid, lw=1.0, ls=ls, label=lab)
    ax.set_xlim(lo, hi); ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("readings"); ax.set_ylabel(name)
    ax2 = ax.twinx()
    ax2.plot(x[keep], d[keep], color=mid, lw=1.4, ls="--", label="density")
    ax2.set_ylim(0, 1.08 * d[keep].max()); ax2.set_ylabel("density")
    from matplotlib.lines import Line2D
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h, l = h1 + h2 + [Patch(color="#E3E3E3")], l1 + l2 + ["beyond the data bounds"]
    for key in ("LB", "UB"):
        if not lo < p[key] < hi:
            h.append(Line2D([], [], color=ink, lw=0.8, ls=":"))
            l.append(f"{key} = {p[key]:.2f} (off the plot)")
    ax2.legend(h, l, fontsize=7, loc=legend_loc, framealpha=0.95, edgecolor="none")
    ax.set_title(title or f"{name} and its density, with bounds", fontsize=10)
    ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
    return ax2
