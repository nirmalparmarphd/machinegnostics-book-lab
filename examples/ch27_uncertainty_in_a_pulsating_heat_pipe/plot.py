# Draws the figures of Chapter 27: gdf.png and intervals.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
groups, looks, results, states = L["groups"], L["looks"], L["results"], L["states"]
angles = [0, 30, 60, 90]
marks = ["o", "s", "^", "D"]
rng = np.random.default_rng(0)
for P in (COLOUR, GREY):
    # Figure 1: the readings of each angle, and the distribution functions at 90 degrees
    fig = plt.figure(figsize=(10, 6.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.42, height_ratios=[1, 1.15])
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    for i, al in enumerate(angles):
        z = groups[al]
        a.plot(z, i + rng.uniform(-0.18, 0.18, len(z)), marks[i], color=P["gn"], mfc="none",
               ms=4, alpha=0.8)
        m, _, h = L["statistics"](z)
        a.errorbar(m, i - 0.36, xerr=h, fmt="o", color=P["std"], mfc="white", ms=4, capsize=2,
                   lw=1, label="mean ± 95% CI" if i == 0 else None)
    a.set_yticks(range(4)); a.set_yticklabels([f"{al}°" for al in angles]); a.set_ylim(-0.7, 3.5)
    a.set_xlabel("thermal resistance TR (K/W)"); a.set_ylabel("angle")
    a.set_title("(a) The readings at 40 W and 350 K, by angle", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="lower left")
    tidy(a)
    egdf90, eldf90 = looks[90][0], looks[90][1]
    gdf_panels((b, c), [(egdf90, "EGDF"), (eldf90, "ELDF")], P, "TR (K/W), 90°", z=groups[90],
               loc="upper left")
    b.set_title("(b) 90°: EGDF and its density, one peak", fontsize=10)
    c.set_title("(c) 90°: ELDF and its density, two peaks", fontsize=10)
    save(fig, "gdf", P)
    # Figure 2: interval analysis, with the statistical mean and its 95% CI
    rows = [(name, L["rows"][name], r) for name, r in results.items()]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    interval_rows(ax, rows, P, "thermal resistance TR (K/W)")
    n = len(rows)
    ypos = {0: n - 1, 30: n - 2, 60: n - 3, 90: 0.92}      # 90 deg: between its two states
    for al in angles:
        m, _, h = L["statistics"](groups[al])
        ax.errorbar(m, ypos[al] - 0.3, xerr=h, fmt="o", color=P["bad"], mfc="white", ms=4,
                    capsize=2, lw=1, label="mean ± 95% CI" if al == 0 else None)
    ax.text(L["groups"][90].mean() + 0.016, 0.62, "mean of all 40 readings at 90°",
            fontsize=7, va="center")
    h = ax.get_legend().legend_handles + ax.get_legend_handles_labels()[0]
    ax.legend(handles=h, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, handlelength=1.6)
    save(fig, "intervals", P)
