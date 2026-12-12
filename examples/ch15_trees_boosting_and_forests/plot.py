# Draws the figure of Chapter 15: trees.png (and trees_bw.png). Runs lab.py first.
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
import lab

for P in (COLOUR, GREY):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, name in zip(axes, ["tree", "forest", "boosting"]):
        xs = lab.x_new.ravel()
        ax.plot(xs, lab.truth, ":", color=P["true"], lw=1.2, label="true curve")
        ax.plot(xs, lab.preds[name][0], "--", color=P["std"], lw=1.6, label="weights off")
        ax.plot(xs, lab.preds[name][1], "-", color=P["gn"], lw=2.2, label="weights on")
        ok = np.setdiff1d(np.arange(80), lab.bad)
        ax.scatter(lab.x[ok], lab.y[ok], s=10, color=P["gn"], alpha=0.5, zorder=3)
        ax.scatter(lab.x[lab.bad], lab.y[lab.bad], s=40, facecolor="none", edgecolor=P["bad"],
                   lw=1.6, zorder=4, label="spiked reading")
        ax.set_title(name.capitalize(), fontsize=10); ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=7.5, frameon=False, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    tidy(*axes); save(fig, "trees", P)
