# Draws the figures of Chapter 31: gdf.png, eda.png, intervals.png,
# results.png and clusters.png (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, sp, names = L["X_all"], L["species"], L["names"]
flipper, G, E = L["flipper"], L["egdf_f"], L["eldf_f"]
F, bad = L["F"], L["bad"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["c3"], P["gn"], P["std"]]
    # Figure 1: distribution functions of flipper length
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    gdf_panels((a, b), [(G, "EGDF"), (E, "ELDF")], P, "flipper length (mm)")
    for ax in (a, b):
        for k, n in enumerate(names):
            ax.plot(flipper[sp == n], np.full((sp == n).sum(), -0.018 - 0.025 * k), marks[k],
                    color=cols[k], ms=2.5, mfc="none" if k == 1 else cols[k], mew=0.6)
    from matplotlib.lines import Line2D
    b.legend(handles=b.get_legend().legend_handles + [Line2D([], [], color=cols[k], marker=marks[k],
             ls="", ms=4, mfc="none" if k == 1 else cols[k], label=n) for k, n in enumerate(names)], fontsize=7, frameon=False,
             loc="upper left")
    a.set_title("(a) EGDF (automatic $S$) and its density", fontsize=10)
    b.set_title("(b) ELDF ($S = 0.5$) and its density", fontsize=10)
    fig.tight_layout(); save(fig, "gdf", P)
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

# Clusters of both methods: clusters.png
from scipy.optimize import linear_sum_assignment
from matplotlib.lines import Line2D
G, sp_all = L["groups"], L["species"]
nm = list(dict.fromkeys(sp_all))
faulty_birds = np.unique(L["rows0"])


def to_species(g):
    """Name each cluster after the species it shares most birds with
    (one-to-one), so that colours and markers match across panels."""
    m = np.array([[np.sum((g == c) & (sp_all == n)) for n in nm] for c in range(3)])
    r, c = linear_sum_assignment(-m)
    return np.array([dict(zip(r, c))[v] for v in g])


for P in (COLOUR, GREY):
    cols = [P["std"], P["gn"], P["c3"]]; marks = ["o", "s", "^"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True, sharey=True)
    for i, data_ in enumerate(("published", "fault")):
        for j, method in enumerate(("k-means", "gnostic")):
            ax = axes[i, j]; g = to_species(G[data_, method])
            for k in range(3):
                s = g == k
                ax.plot(X[s, 0], X[s, 2], marks[k], color=cols[k], ms=3.6,
                        mfc="none" if k == 1 else cols[k], alpha=0.85,
                        label=f"cluster matched to {nm[k]}")
            if data_ == "fault":
                ax.plot(X[faulty_birds, 0], X[faulty_birds, 2], "o", mfc="none",
                        mec=P["bad"], ms=10, mew=1.4, label="bird with a value typed $\\times 10$")
            sizes = sorted(np.bincount(G[data_, method], minlength=3).tolist(), reverse=True)
            name = "k-means" if method == "k-means" else "gnostic k-means"
            when = "data as published" if data_ == "published" else "ten values typed $\\times 10$"
            ax.set_title(f"({'abcd'[2 * i + j]}) {name}, {when}\nclusters of {sizes[0]}, {sizes[1]} and {sizes[2]} birds",
                         fontsize=9.5)
            tidy(ax)
    for ax in axes[1]: ax.set_xlabel("bill length (mm), as published")
    for ax in axes[:, 0]: ax.set_ylabel("flipper length (mm)")
    h, l = axes[1, 1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "clusters", P)
