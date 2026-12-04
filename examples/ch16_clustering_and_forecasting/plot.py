# Draws the figures of Chapter 16: clusters.png and forecast.png (and _bw versions).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
import lab1, lab2

for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    X = lab1.X
    a.scatter(X[:75, 0], X[:75, 1], s=14, color=P["gn"], alpha=0.5)
    a.scatter(lab1.far[:, 0], lab1.far[:, 1], s=60, facecolor="none", edgecolor=P["bad"], lw=1.8,
              label="far reading")
    a.scatter(*lab1.centres.T, s=90, marker="o", facecolor="none", edgecolor=P["true"], lw=1.5,
              label="true centre")
    a.scatter(*lab1.std.cluster_centers_.T, s=110, marker="x", color=P["std"], lw=2.5,
              label="standard centre")
    a.scatter(*lab1.best[1].T, s=130, marker="+", color=P["gn"], lw=2.5, label="gnostic centre")
    a.set_xlabel("feature 1"); a.set_ylabel("feature 2")
    a.set_title("(a) k-means with five far readings", fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc="upper left")

    z = lab1.z
    b.hist(z, bins=40, color=P["gn"], alpha=0.55, edgecolor="white")
    for k, bd in enumerate(lab1.local.cluster_boundaries):
        b.axvline(bd, color=P["bad"], ls="--", lw=1.6, label="boundary" if k == 0 else None)
    for k, c in enumerate(np.ravel(lab1.local.centroids)):
        b.axvline(c, color=P["true"], lw=1, ls=":", label="centre" if k == 0 else None)
    b.set_xlabel("reading"); b.set_ylabel("count")
    b.set_title("(b) Local clustering at S = 0.6: three groups of 40", fontsize=10)
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    tidy(a, b); save(fig, "clusters", P)

    fig, (ax, zx) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[2, 1]))
    t = lab2.t
    ax.plot(t[:108], lab2.train, "-", color=P["gn"], lw=0.9, alpha=0.7, label="readings")
    bad = [30, 31, 70]
    ax.scatter(t[bad], lab2.y[bad], s=50, facecolor="none", edgecolor=P["bad"], lw=1.8,
               label="faulty reading", zorder=4)
    ax.axvspan(107.5, 119.5, color=P["std"], alpha=0.12, lw=0)
    ax.text(108.5, 23.5, "forecast\nyear", fontsize=8, color=P["std"])
    ax.set_xlabel("month"); ax.set_ylabel("reading"); ax.set_ylim(-3, 26)
    ax.set_title("(a) Training series: ten years with three faulty readings", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    tf = t[108:]
    zx.plot(tf, lab2.truth, ":", color=P["true"], lw=1.6, label="true pattern")
    zx.plot(tf, lab2.f_std, "--", color=P["std"], lw=2, label="standard AR")
    zx.plot(tf, lab2.f_gn, "-", color=P["gn"], lw=2.4, label="gnostic AR")
    zx.plot(tf, lab2.f_sar, "-.", color=P["c3"], lw=2, label="gnostic SARIMA")
    zx.set_xlabel("month"); zx.set_title("(b) The forecast year, close up", fontsize=10)
    zx.legend(fontsize=7.5, frameon=False, loc="lower left")
    tidy(ax, zx); save(fig, "forecast", P)
