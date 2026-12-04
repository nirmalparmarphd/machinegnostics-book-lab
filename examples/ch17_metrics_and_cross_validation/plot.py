# Draws the figure of Chapter 17: metrics.png (and metrics_bw.png). Runs lab.py first.
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
import lab

spiked = {6, 15, 24, 33}
holds = [bool(set(te) & spiked) for _, te in lab.cv.split()]

for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    xs = np.linspace(0, 10, 50)
    a.scatter(lab.x, lab.y, s=18, color=P["gn"], alpha=0.6, label="training readings")
    a.scatter(lab.x[list(spiked)], lab.y[list(spiked)], s=60, facecolor="none", edgecolor=P["bad"],
              lw=1.8, label="spiked reading")
    a.scatter(lab.x_new, lab.y_new, s=18, marker="^", color=P["std"], alpha=0.6, label="new clean readings")
    a.plot(xs, 3 + 2 * xs, ":", color=P["true"], lw=1.2, label="true line")
    a.plot(xs, lab.lines["least squares"](xs), "--", color=P["std"], lw=2, label="least squares")
    a.plot(xs, lab.lines["gnostic"](xs), "-", color=P["gn"], lw=2.2, label="gnostic")
    a.set_xlabel("x"); a.set_ylabel("y"); a.set_title("(a) Training and new readings", fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc="upper left")

    cols = [P["bad"] if h else P["gn"] for h in holds]
    b.bar(range(1, 6), lab.folds, color=cols, alpha=0.8, edgecolor="black", lw=0.5)
    b.axhline(np.mean(lab.folds), color=P["std"], ls="--", lw=1.4)
    b.text(5.45, np.mean(lab.folds) + 0.06, "mean", fontsize=8, color=P["std"], ha="right")
    for k, h in enumerate(holds):
        b.text(k + 1, lab.folds[k] + 0.06, "1 spiked" if h else "none", ha="center", fontsize=8)
    b.set_xticks(range(1, 6)); b.set_xlabel("fold"); b.set_ylabel("mean absolute error")
    b.set_title("(b) Five-fold cross-validation", fontsize=10)
    tidy(a, b); save(fig, "metrics", P)
