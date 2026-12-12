# Draws the figure of Chapter 14: boundaries.png (and boundaries_bw.png). Runs lab.py first.
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
import lab

gx, gy = np.meshgrid(np.linspace(-5, 12, 300), np.linspace(-9, 9, 300))
G = np.c_[gx.ravel(), gy.ravel()]

for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, X, y, sp, ms, mg, ttl in (
            (a, lab.X, lab.y, lab.spiked, lab.std, lab.gn, "(a) Two classes, four spiked readings"),
            (b, lab.X3, lab.y3, lab.spiked3, lab.std3, lab.gn3, "(b) Three classes, three spiked readings")):
        for model, style, col, name in ((ms, "--", P["std"], "standard"), (mg, "-", P["gn"], "gnostic")):
            z = np.asarray(model.predict(G)).reshape(gx.shape)
            ax.contour(gx, gy, z, levels=np.arange(z.max()) + 0.5, colors=col, linestyles=style, linewidths=2)
            ax.plot([], [], style, color=col, lw=2, label=f"{name} boundary")
        mk = ["o", "s", "^"]
        for c in np.unique(y):
            k = (y == c)
            ax.scatter(X[k, 0], X[k, 1], marker=mk[c], s=22, color=[P["gn"], P["c3"], P["std"]][c],
                       edgecolor="black", lw=0.4, alpha=0.8, label=f"class {c}")
        ax.scatter(X[sp, 0], X[sp, 1], s=110, facecolor="none", edgecolor=P["bad"], lw=1.8,
                   label="spiked reading (class 0)")
        ax.set_xlim(-5, 12); ax.set_ylim(-9, 9)
        ax.set_xlabel("feature 1"); ax.set_ylabel("feature 2"); ax.set_title(ttl, fontsize=10)
        ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    tidy(a, b); save(fig, "boundaries", P)
