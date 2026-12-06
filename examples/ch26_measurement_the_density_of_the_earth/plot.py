# Draws the figures of Chapter 26: gdf.png, fidelity.png, intervals.png
# and compare.png (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
D, D_588, D_bad = L["D"], L["D_588"], L["D_bad"]
rest = np.delete(D_bad, L["flagged"])
versions = [("as published", D, L["ci"], L["pi"], L["g"]),
            ("reading 3 as 5.88", D_588, L["ci2"], L["statistics"](D_588)[3], L["g2"]),
            ("with the fault", D_bad, L["ci3"], L["pi3"], L["g3"])]
for P in (COLOUR, GREY):
    # Figure 1: EGDF and ELDF, each with its density
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    gdf_panels(axes, [(L["egdf"], "EGDF"), (L["eldf"], "ELDF")], P,
               "density of the Earth (water = 1)", z=D)
    axes[0].set_title("(a) Global: EGDF and its density", fontsize=10)
    axes[1].set_title("(b) Local: ELDF and its density", fontsize=10)
    save(fig, "gdf", P)
    # Figure 2: fidelity and relevance of each reading
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
    for col, f, h, title, k in ((0, L["f_i"], L["h_i"], "(a) As published: reading 3 (4.88)", 2),
                                (1, L["f_bad"], L["h_bad"], "(b) With the fault: reading 11 (55.7)", 10)):
        idx = np.arange(1, len(f) + 1)
        cols = [P["bad"] if i == k else P["gn"] for i in range(len(f))]
        top, bot = (a, c) if col == 0 else (b, d)
        top.bar(idx, f, color=cols)
        top.axhline(0.1, color=P["true"], ls="--", lw=1)
        top.set_title(title, fontsize=10); top.set_ylim(0, 1)
        bot.bar(idx, h, color=cols)
        bot.axhline(0, color=P["true"], lw=0.8)
        bot.set_ylim(-1, 1); bot.set_xlabel("reading")
        bot.set_xticks([1, 5, 10, 15, 20, 25, 29])
    a.set_ylabel("fidelity $f_i$"); c.set_ylabel("relevance $h_i$")
    b.set_yticklabels([]); d.set_yticklabels([])
    tidy(a, b, c, d); save(fig, "fidelity", P)
    # Figure 3: statistical and gnostic intervals, three versions
    fig, ax = plt.subplots(figsize=(9, 3.9))
    lo, hi = 4.7, 6.1
    for i, (name, z, c, p, g) in enumerate(versions):
        for j, (lab, wide, narrow, centre, col) in enumerate((
                ("statistics", p, c, z.mean(), P["std"]),
                ("gnostic", (g["ZL"], g["ZU"]), (g["Z0L"], g["Z0U"]), g["Z0"], P["gn"]))):
            y = 3 * (2 - i) + (1 - j) * 1.0
            wl, wh = max(wide[0], lo), min(wide[1], hi)
            ax.fill_between([wl, wh], y - 0.18, y + 0.18, color=col, alpha=0.3, lw=0)
            ax.plot([max(narrow[0], lo), min(narrow[1], hi)], [y, y], color=col, lw=6,
                    solid_capstyle="butt")
            if lo < centre < hi:
                ax.plot(centre, y, "D", color=P["true"], ms=4)
            if wide[0] < lo or wide[1] > hi:
                ax.text(hi, y, f"  CI {narrow[0]:.1f} to {narrow[1]:.1f}\n  range {wide[0]:.1f} to {wide[1]:.1f}",
                        va="center", fontsize=7)
            if i == 2 and j == 1:
                lab = "gnostic, reading 11 set aside"
            ax.text(lo - 0.02, y, f"{name}, {lab}" if j == 0 else lab, ha="right",
                    va="center", fontsize=8)
    ax.axvline(5.517, color=P["true"], ls=":", lw=1)
    ax.text(5.517, 7.65, "modern value 5.517", ha="center", fontsize=7)
    ax.set_xlim(lo, hi + 0.35); ax.set_ylim(-0.6, 7.9); ax.set_yticks([])
    ax.set_xlabel("density of the Earth (water = 1)")
    ax.spines[["left", "top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], color=P["std"], lw=6, label="95% confidence interval"),
                       Patch(color=P["std"], alpha=0.3, label="95% range for a reading"),
                       Line2D([], [], color=P["gn"], lw=6, label="tolerance interval"),
                       Patch(color=P["gn"], alpha=0.3, label="typical data interval"),
                       Line2D([], [], color=P["true"], marker="D", ls="", ms=4, label="mean / $Z_0$")],
              fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=5)
    save(fig, "compare", P)

# Interval analysis figure: intervals.png
rows = [("as published", D, L["g"]), ("reading 3 as 5.88", D_588, L["g2"]),
        ("fault set aside", rest, L["g3"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "density of the Earth (water = 1)")
    save(fig, "intervals", P)
