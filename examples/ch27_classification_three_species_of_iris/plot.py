# Draws the figures of Chapter 27: eda.png and results.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, y = L["X"], L["y"]
X_tr, _, y_tr, _ = L["train_test_split"](        # the split of step 5
    X, y, test_size=0.5, stratify=y, random_state=0)
X_bad = L["add_fault"](X_tr, y_tr)
names = ["setosa", "versicolor", "virginica"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["c3"], P["gn"], P["std"]]
    # Figure 1: the gnostic look
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    for s in range(3):
        a.plot(X[y == s, 2], X[y == s, 3], marks[s], color=cols[s], ms=4,
               mfc="none" if s == 1 else cols[s], label=names[s])
    a.set_xlabel("petal length (cm)"); a.set_ylabel("petal width (cm)")
    a.set_title("(a) The data as published: setosa forms\nits own group", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    rows = np.where(y_tr == 1)[0]
    z = X_bad[rows, 2]
    f_i = L["fidelity"](L["gnostic_look"](z)[0], z)
    order = np.argsort(z)
    b.bar(np.arange(len(z)), f_i[order],
          color=[P["bad"] if v < 0.1 else P["gn"] for v in f_i[order]])
    b.axhline(0.1, color=P["true"], ls="--", lw=1)
    b.text(0.3, 0.13, "threshold 0.1", fontsize=8)
    b.set_xticks([]); b.set_ylim(0, 1)
    b.set_xlabel("versicolor training flowers, by petal length")
    b.set_ylabel("estimating fidelity $f_i$")
    b.set_title("(b) Two flowers entered in mm: fidelity 0.04", fontsize=10)
    tidy(a, b); save(fig, "eda", P)
    # Figure 2: the four workflows
    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = ["logistic", "screened +\nlogistic", "logistic,\ndegree 2",
              "gnostic,\ndegree 2"]
    x = np.arange(4); w = 0.38
    for j, (case, txt, c) in enumerate((("clean", "data as published", P["std"]),
                                        ("fault", "two flowers in mm", P["gn"]))):
        v = np.mean(L["scores"][case], axis=0)
        bars = ax.bar(x + (j - 0.5) * w, v, w, color=c, label=txt)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.7, 1.04); ax.set_ylabel("mean test accuracy")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    tidy(ax); save(fig, "results", P)

# Figure 3: distribution functions of petal length: gdf.png
G, E = L["egdf_p"], L["eldf_p"]
for P in (COLOUR, GREY):
    cols = [P["c3"], P["gn"], P["std"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    a.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6,
           label="EGDF, automatic $S$")
    a.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4,
           ls="--", label="ELDF, $S = 0.5$")
    a.set_xlabel("petal length (cm)"); a.set_ylabel("distribution function")
    a.set_title("(a) Global and local distribution functions", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    pg, pe = np.asarray(G.results()["pdf_points"]), np.asarray(E.results()["pdf_points"])
    b.plot(G.di_points_n, pg / pg.max(), color=P["gn"], lw=1.6, label="EGDF density")
    b.plot(E.di_points_n, pe / pe.max(), color=P["std"], lw=1.4, ls="--", label="ELDF density")
    for s in range(3):
        r = L["intervals"](X[y == s, 2])
        b.axvspan(r["ZL"], r["ZU"], color=cols[s], alpha=0.25)
        b.plot(X[y == s, 2], np.full((y == s).sum(), -0.04), "|", color=cols[s], ms=10)
        b.text((r["ZL"] + r["ZU"]) / 2, 1.06, names[s], ha="center", fontsize=8)
    b.set_ylim(-0.1, 1.12)
    b.set_xlabel("petal length (cm)"); b.set_ylabel("density (scaled to peak 1)")
    b.set_title("(b) Densities and typical interval of each species", fontsize=10, pad=14)
    b.legend(fontsize=7, frameon=False, loc="center", bbox_to_anchor=(0.28, 0.4))
    tidy(a, b); save(fig, "gdf", P)

# Interval analysis figure: intervals.png
rows = [(name, X[y == s, 2], L["intervals"](X[y == s, 2])) for s, name in enumerate(names)]
zb = X_bad[y_tr == 1, 2]
keep = L["fidelity"](L["gnostic_look"](zb)[0], zb) >= 0.1
rows.append(("versicolor, fault\nset aside", zb[keep], L["intervals"](zb[keep])))
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "petal length (cm)")
    save(fig, "intervals", P)
