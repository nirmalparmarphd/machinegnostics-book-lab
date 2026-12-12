# Draws the figure of Chapter 12 in colour (weights.png) and greyscale (weights_bw.png).
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from machinegnostics.models import LinearRegressor
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mgplot import print_size

np.random.seed(42)
X = np.linspace(0, 2, 10).reshape(-1, 1)
y = 10 * X.ravel() + 1 + np.random.normal(0, 2, 10)
y[2] += 28.0

model = LinearRegressor(verbose=False, history=True)
model.fit(X, y)
iters = [np.full(10, 0.1)] + [r["weights"] for r in model._history]  # iteration 0: equal weights
b0, b1 = np.polyfit(X.ravel(), y, 1)[::-1]
g0, g1 = np.asarray(model.coefficients)
xs = np.linspace(0, 2, 50)


def draw(path, teal, red, grey):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    w = iters[-1]
    a.plot(xs, 10 * xs + 1, ":", color="black", lw=1.2, label="true line  y = 10x + 1")
    a.plot(xs, b0 + b1 * xs, "--", color=grey, lw=2, label="least squares")
    a.plot(xs, g0 + g1 * xs, "-", color=teal, lw=2.4, label="gnostic")
    a.scatter(X.ravel(), y, s=40 + 2500 * w, color=teal, alpha=0.55, edgecolor="black", zorder=3)
    a.scatter(X[2], y[2], s=60, facecolor="white", edgecolor=red, lw=2, zorder=4)
    a.annotate("reading 3\nweight 0.000", (X[2, 0], y[2]), xytext=(0.75, 29), fontsize=9,
               arrowprops=dict(arrowstyle="->", color=red), color=red)
    a.set_xlabel("x"); a.set_ylabel("y")
    a.set_title("(a) Marker area shows the final weight", fontsize=10)
    a.legend(fontsize=8, loc="lower right", frameon=False)
    for i in range(10):
        hl = i == 2
        b.plot(range(len(iters)), [r[i] for r in iters], marker="o", ms=4,
               color=red if hl else teal, lw=2.2 if hl else 1, alpha=1 if hl else 0.6,
               ls="--" if hl else "-")
    b.set_xticks(range(len(iters)))
    b.set_xticklabels(["start"] + [str(k) for k in range(1, len(iters))])
    b.set_xlabel("iteration")
    b.set_ylabel("weight (the ten weights sum to one)")
    b.text(0.15, 0.012, "reading 3", color=red, fontsize=9)
    b.set_title("(b) Weights iteration by iteration", fontsize=10)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    print_size(fig)
    fig.tight_layout()
    fig.savefig(path, dpi=300)


draw("weights.png", "#009485", "#D84315", "#6B6B6B")
draw("weights_bw.png", "#444444", "#000000", "#777777")
