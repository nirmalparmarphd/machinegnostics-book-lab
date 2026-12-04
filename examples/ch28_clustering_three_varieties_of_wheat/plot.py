# Draws the figures of Chapter 28: gdf.png, eda.png and results.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, v, area, group = L["X"], L["variety"], L["area"], L["group"]
G, E = L["egdf_a"], L["eldf_a"]
X_bad, rows = L["X_bad"], L["rows"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["c3"], P["gn"], P["std"]]
    # Figure 1: distribution functions and the groups of kernel area
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    a.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6,
           label="EGDF, automatic $S$")
    a.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4,
           ls="--", label="ELDF, $S = 0.3$")
    a.set_xlabel("kernel area"); a.set_ylabel("distribution function")
    a.set_title("(a) Global and local distribution functions", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    pg = np.asarray(G.results()["pdf_points"]); pe = np.asarray(E.results()["pdf_points"])
    b.plot(G.di_points_n, pg / pg.max(), color=P["gn"], lw=1.6, label="EGDF density")
    b.plot(E.di_points_n, pe / pe.max(), color=P["std"], lw=1.4, ls="--", label="ELDF density")
    for x in L["local"].cluster_boundaries:
        b.axvline(x, color=P["true"], ls=":", lw=1)
    for k, c in enumerate((1, 2, 3)):
        b.plot(area[v == c], np.full((v == c).sum(), -0.05 - 0.05 * k), "|",
               color=cols[k], ms=6, label=f"variety {c}")
    b.set_ylim(-0.22, 1.08)
    b.set_xlabel("kernel area"); b.set_ylabel("density (scaled to peak 1)")
    b.set_title("(b) Densities and group boundaries (dotted)", fontsize=10)
    b.legend(fontsize=7, frameon=False, loc="upper right")
    tidy(a, b); save(fig, "gdf", P)
    # Figure 2: the data as published and the fault
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    for k, c in enumerate((1, 2, 3)):
        a.plot(X[v == c, 0], X[v == c, 6], marks[k], color=cols[k], ms=4,
               mfc="none" if k == 1 else cols[k], label=f"variety {c}")
    a.set_xlabel("kernel area"); a.set_ylabel("groove length")
    a.set_title("(a) The data as published", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    f_i = L["fidelity"](X_bad[:, 0])
    order = np.argsort(X_bad[:, 0])
    b.bar(np.arange(len(order)), f_i[order], width=1.0,
          color=[P["bad"] if f < 0.1 else P["gn"] for f in f_i[order]])
    low = np.where(f_i[order] < 0.1)[0]
    b.plot(low, f_i[order][low] + 0.04, "v", color=P["bad"], ms=6)
    b.annotate("six magnified kernels", xy=(low[0], 0.07), xytext=(120, 0.22),
               fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    b.axhline(0.1, color=P["true"], ls="--", lw=1)
    b.text(3, 0.13, "threshold 0.1", fontsize=8)
    b.set_xticks([]); b.set_ylim(0, 1)
    b.set_xlabel("all 210 kernels, by kernel area")
    b.set_ylabel("estimating fidelity $f_i$")
    b.set_title("(b) Six kernels magnified: fidelity about 0.01", fontsize=10)
    tidy(a, b); save(fig, "eda", P)
    # Figure 3: the three workflows
    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = ["k-means", "screened +\nk-means", "gnostic\nk-means"]
    x = np.arange(3); w = 0.38
    for j, (row, txt, c) in enumerate(((L["clean"], "data as published", P["std"]),
                                       (L["faulty"], "six kernels magnified", P["gn"]))):
        bars = ax.bar(x + (j - 0.5) * w, row, w, color=c, label=txt)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.0); ax.set_ylabel("adjusted Rand index")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, 1.12))
    tidy(ax); save(fig, "results", P)

# Interval analysis figure: intervals.png
rows = [(f"group {g}", area[group == g], L["intervals"](area[group == g])) for g in range(3)]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "area")
    save(fig, "intervals", P)
