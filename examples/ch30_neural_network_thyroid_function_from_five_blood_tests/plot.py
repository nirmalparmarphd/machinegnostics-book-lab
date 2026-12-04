# Draws the figures of Chapter 30: gdf.png, ranges.png and results.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, y, tsh, tsh_bad, hypo = L["X"], L["y"], L["tsh"], L["tsh_bad"], L["hypo"]
G, E = L["egdf_t"], L["eldf_t"]
s_lo, s_hi = L["statistical_range"](tsh)
g_lo, g_hi = L["ia_tsh"]["LSB"], L["ia_tsh"]["USB"]
sb_lo, sb_hi = L["statistical_range"](tsh_bad)
gb_lo, gb_hi = L["ia_bad"]["LSB"], L["ia_bad"]["USB"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["gn"], P["c3"], P["std"]]
    # Figure 1: the data and the distribution functions of healthy TSH
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    for c, name in enumerate(L["names"]):
        a.plot(X[y == c, 1], X[y == c, 3], marks[c], color=cols[c], ms=4,
               mfc="none" if c == 1 else cols[c], label=name)
    a.set_yscale("log"); a.set_xlabel("T4"); a.set_ylabel("TSH (log scale)")
    a.set_title("(a) Two tests, three diagnoses", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    b.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6, label="EGDF")
    b.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4, ls="--", label="ELDF")
    b.plot(tsh, np.zeros_like(tsh), "|", color=P["true"], ms=10)
    b.set_xlabel("TSH, healthy patients"); b.set_ylabel("distribution function")
    b.set_title("(b) Distribution functions of TSH, healthy group", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper left")
    tidy(a, b); save(fig, "gdf", P)
    # Figure 2: the reference ranges
    fig, ax = plt.subplots(figsize=(9, 3.4))
    rows = [("statistical, as published", s_lo, s_hi, P["std"]),
            ("gnostic, as published", g_lo, g_hi, P["gn"]),
            ("statistical, with fault", sb_lo, sb_hi, P["std"]),
            ("gnostic, with fault", gb_lo, gb_hi, P["gn"])]
    for i, (label, lo, hi, c) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=c, lw=5, solid_capstyle="butt")
        ax.text(hi + 0.15, i, f"[{lo:.2f}, {hi:.2f}]", va="center", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.plot(tsh, np.full_like(tsh, 4.0), "|", color=P["gn"], ms=8)
    ax.plot(hypo[hypo < 8], np.full(np.sum(hypo < 8), 4.6), "|", color=P["bad"], ms=8)
    ax.text(8.1, 4.0, "healthy", va="center", fontsize=8)
    ax.text(8.1, 4.6, f"hypo ({np.sum(hypo >= 8)} more above 8)", va="center", fontsize=8)
    ax.axvline(0, color=P["true"], lw=0.8, ls=":")
    ax.set_xlim(-2.6, 10.5); ax.set_ylim(-0.6, 5.0); ax.set_xlabel("TSH")
    tidy(ax); save(fig, "ranges", P)
    # Figure 3: the networks
    fig, ax = plt.subplots(figsize=(7, 3.3))
    mean = np.mean(L["scores"], axis=0)
    x = np.arange(3); w = 0.38
    for j, (txt, c) in enumerate((("standard network", P["std"]), ("MAGNET network", P["gn"]))):
        bars = ax.bar(x + (j - 0.5) * w, mean[j::2], w, color=c, label=txt)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["data as\npublished", "four TSH\nvalues x10", "x10, screened\nfirst"], fontsize=9)
    ax.set_ylim(0.8, 1.0); ax.set_ylabel("mean test accuracy")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    tidy(ax); save(fig, "results", P)

# Interval analysis figure: intervals.png
rows = [("150 healthy,\nas published", tsh, L["ia_tsh"]),
        ("healthy, fault\nset aside", tsh_bad[~L["flagged"]], L["ia_bad"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "TSH")
    save(fig, "intervals", P)
