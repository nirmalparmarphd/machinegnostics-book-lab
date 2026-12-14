# Draws the figures of Chapter 30: eda.png and results.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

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
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    gdf_panels((a, b), [(G, "EGDF"), (E, "ELDF")], P, "petal length (cm)")
    for s in range(3):
        r = L["intervals"](X[y == s, 2])
        for ax in (a, b):
            ax.axvspan(r["ZL"], r["ZU"], color=cols[s], alpha=0.25)
            ax.plot(X[y == s, 2], np.full((y == s).sum(), -0.04), "|", color=cols[s], ms=8)
        b.text((r["ZL"] + r["ZU"]) / 2, 0.02 + 0.07 * (s % 2), names[s], ha="center", fontsize=7)
    for ax in (a, b):
        ax.get_legend().set_loc("upper left")
    a.set_title("(a) EGDF (automatic $S$) and its density", fontsize=10)
    b.set_title("(b) ELDF ($S = 0.5$) and its density", fontsize=10)
    fig.tight_layout(); save(fig, "gdf", P)

# Interval analysis figure: intervals.png
rows = [(name, X[y == s, 2], L["intervals"](X[y == s, 2])) for s, name in enumerate(names)]
zb = X_bad[y_tr == 1, 2]
keep = L["fidelity"](L["gnostic_look"](zb)[0], zb) >= 0.1
rows.append(("versicolor, fault\nset aside", zb[keep], L["intervals"](zb[keep])))
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "petal length (cm)")
    save(fig, "intervals", P)

# Decision regions on the petal measurements: regions.png
from matplotlib.colors import ListedColormap
X_tr0, y_tr0 = L["X_tr"], L["y_tr"]
bad_rows = np.where(y_tr0 == 1)[0][:2]
titles = {"logistic": "logistic regression", "screened": "screening, then logistic",
          "gnostic2": "gnostic classifier"}
for P in (COLOUR, GREY):
    tones = ["#FFFFFF", "#D9D9D9", "#A6A6A6"] if P is GREY else ["#FFFFFF", "#CDEBE7", "#F6D5C8"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharex=True, sharey=True)
    for i, case in enumerate(("clean", "fault")):
        for j, name in enumerate(("logistic", "screened", "gnostic2")):
            ax = axes[i, j]; R = L["regions"][case, name]
            ax.contourf(L["gl"], L["gw"], R, levels=[-0.5, 0.5, 1.5, 2.5], cmap=ListedColormap(tones))
            ax.contour(L["gl"], L["gw"], R, levels=[0.5, 1.5], colors=P["true"], linewidths=0.8)
            for c, mk in enumerate(("o", "^", "s")):
                s = y_tr0 == c
                ax.plot(X_tr0[s, 2], X_tr0[s, 3], mk, ms=3.2, color=[P["std"], P["gn"], P["bad"]][c],
                        mfc="none" if c == 0 else None, label=L["species"][c])
            if case == "fault":
                ax.plot(X_tr0[bad_rows, 2], X_tr0[bad_rows, 3], "o", mfc="none", mec=P["bad"], ms=10,
                        mew=1.3, label="entered in mm (shown in cm)")
            ax.set_title(f"({'abcdef'[3 * i + j]}) {titles[name]}" + ("" if case == "clean" else ", with fault"),
                         fontsize=9.5)
            if i == 1: ax.set_xlabel("petal length (cm)")
            if j == 0: ax.set_ylabel("petal width (cm)")
            tidy(ax)
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "regions", P)
