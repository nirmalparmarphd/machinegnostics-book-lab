# Draws the figures of Chapter 28: gdf.png, eda.png, intervals.png and
# results.png (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, sp, names = L["X_all"], L["species"], L["names"]
flipper, G, E = L["flipper"], L["egdf_f"], L["eldf_f"]
F, bad = L["F"], L["bad"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["c3"], P["gn"], P["std"]]
    # Figure 1: distribution functions of flipper length
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    a.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6,
           label="EGDF, automatic $S$")
    a.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4,
           ls="--", label="ELDF, $S = 0.5$")
    a.set_xlabel("flipper length (mm)"); a.set_ylabel("distribution function")
    a.set_title("(a) Global and local distribution functions", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    pg = np.asarray(G.results()["pdf_points"]); pe = np.asarray(E.results()["pdf_points"])
    b.plot(G.di_points_n, pg / pg.max(), color=P["gn"], lw=1.6, label="EGDF density")
    b.plot(E.di_points_n, pe / pe.max(), color=P["std"], lw=1.4, ls="--", label="ELDF density")
    for k, n in enumerate(names):
        b.plot(flipper[sp == n], np.full((sp == n).sum(), -0.05 - 0.05 * k), "|",
               color=cols[k], ms=6, label=n)
    b.set_ylim(-0.22, 1.08)
    b.set_xlabel("flipper length (mm)"); b.set_ylabel("density (scaled to peak 1)")
    b.set_title("(b) Densities; the marks are the birds of each species", fontsize=10)
    b.legend(fontsize=7, frameon=False, loc="upper right")
    tidy(a, b); save(fig, "gdf", P)
    # Figure 2: the data as published and the fault
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    for k, n in enumerate(names):
        a.plot(X[sp == n, 0], X[sp == n, 2], marks[k], color=cols[k], ms=4,
               mfc="none" if k == 1 else cols[k], label=n)
    a.set_xlabel("bill length (mm)"); a.set_ylabel("flipper length (mm)")
    a.set_title("(a) The data as published", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    low = F.min(axis=1)
    hit = bad.any(axis=1)
    idx = np.arange(len(low))
    b.plot(idx[~hit], low[~hit], ".", color=P["gn"], ms=3, label="other birds")
    b.plot(idx[hit], low[hit], "v", color=P["bad"], ms=6, label="a value typed $\\times 10$")
    b.axhline(0.1, color=P["true"], ls="--", lw=1)
    b.text(5, 0.13, "threshold 0.1", fontsize=8)
    b.set_ylim(0, 1); b.set_xticks([])
    b.set_xlabel("all 342 birds, in data order")
    b.set_ylabel("lowest fidelity $f_i$ of the bird")
    b.set_title("(b) Ten values typed $\\times 10$: fidelity below 0.006", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper right")
    tidy(a, b); save(fig, "eda", P)
    # Figure 3: the two methods
    fig, ax = plt.subplots(figsize=(6, 3.4))
    labels = ["k-means", "gnostic k-means"]
    x = np.arange(2); w = 0.38
    for j, (row, txt, c) in enumerate(((L["clean"], "data as published", P["std"]),
                                       (L["faulty"].mean(axis=0), "ten values $\\times 10$ (mean of 10)", P["gn"]))):
        bars = ax.bar(x + (j - 0.5) * w, row, w, color=c, label=txt)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.05); ax.set_ylabel("adjusted Rand index")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.14))
    tidy(ax); save(fig, "results", P)

# Interval analysis figure: intervals.png
rows = [(n, flipper[sp == n], L["intervals"](flipper[sp == n])) for n in names]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "flipper length (mm)")
    save(fig, "intervals", P)
