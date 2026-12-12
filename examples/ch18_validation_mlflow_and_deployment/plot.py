# Draws the figure of Chapter 18: runs.png (and runs_bw.png). Runs lab.py first
# (it writes mlflow.db in the current folder).
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from mgplot import plt, COLOUR, GREY, tidy, save
import lab

gx, gy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.5, 2, 250))
G = np.c_[gx.ravel(), gy.ravel()]
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ds = list(lab.accuracy)
    a.bar([str(d) for d in ds], [lab.accuracy[d] for d in ds], color=P["gn"], alpha=0.8,
          edgecolor="black", lw=0.5)
    for k, d in enumerate(ds):
        a.text(k, lab.accuracy[d] + 0.005, f"{lab.accuracy[d]:.3f}", ha="center", fontsize=9)
    a.set_ylim(0.8, 0.96); a.set_xlabel("degree of the logistic model (one MLflow run each)")
    a.set_ylabel("test accuracy"); a.set_title("(a) The four logged runs", fontsize=10)
    z = np.asarray(lab.m.predict(G)).reshape(gx.shape)
    b.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5], colors=[P["gn"], P["std"]],
               alpha=0.12 if P is COLOUR else 0.3)
    b.contour(gx, gy, z, levels=[0.5], colors=P["gn"], linewidths=2)
    for c, mk in ((0, "o"), (1, "s")):
        k = lab.yte == c
        b.scatter(lab.Xte[k, 0], lab.Xte[k, 1], marker=mk, s=22, color=[P["gn"], P["std"]][c],
                  edgecolor="black", lw=0.4, label=f"class {c} (test)")
    b.set_xlabel("feature 1"); b.set_ylabel("feature 2")
    b.set_title("(b) The saved degree-5 model on the test readings", fontsize=10)
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    tidy(a, b); save(fig, "runs", P)
