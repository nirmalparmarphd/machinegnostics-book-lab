# Draws the figures of Chapter 25 (and their _bw versions) by running
# the three labs and plotting their trained models.
import sys, io, runpy, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from matplotlib.colors import ListedColormap


def run(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(path)


m, w, e = run("lab_moons.py"), run("lab_wave.py"), run("lab_encoder.py")

X, y, Xv, yv = m["X"], m["y"].ravel(), m["X_val"], m["y_val"].ravel()
lo, hi = np.r_[X, Xv].min(0) - 0.2, np.r_[X, Xv].max(0) + 0.2
gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
grid = np.c_[gx.ravel(), gy.ravel()]
xs = np.linspace(0, 4 * np.pi, 400).reshape(-1, 1)

for P in (COLOUR, GREY):
    # Figure 1: moons
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.2))
    for a, key, hk, title in ((ax[0, 0], "model_traditional", "history_traditional", "(a) Traditional: ReLU, sigmoid, MSE"),
                              (ax[0, 1], "model_magnet", "history_magnet", "(b) MAGNET: Fi, infidelity loss")):
        out = np.asarray(m[key].predict(grid)).reshape(gx.shape)
        a.contourf(gx, gy, (out > 0.5).astype(int), levels=[-0.5, 0.5, 1.5],
                   cmap=ListedColormap(["#FFFFFF", P["c3"]]), alpha=0.4)
        a.contour(gx, gy, out, levels=[0.5], colors=P["gn"], linewidths=1.5)
        a.scatter(X[y == 1, 0], X[y == 1, 1], s=8, color=P["gn"], label="class 1")
        a.scatter(X[y == 0, 0], X[y == 0, 1], s=8, facecolor="none", edgecolor=P["std"], label="class 0")
        a.scatter(Xv[:, 0], Xv[:, 1], s=16, marker="x", color=P["true"], lw=0.8, label="validation")
        a.set_title(title, fontsize=10); a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$")
    ax[0, 0].legend(fontsize=7.5, loc="lower left", framealpha=0.9)
    for a, hk, lab in ((ax[1, 0], "history_traditional", "MSE"), (ax[1, 1], "history_magnet", "infidelity loss")):
        a.plot(m[hk]["loss"], color=P["gn"], lw=2, label="training")
        a.plot(m[hk]["val_loss"], "--", color=P["std"], lw=1.6, label="validation")
        a.set_xlabel("epoch"); a.set_ylabel(lab); a.legend(fontsize=8, frameon=False)
    ax[1, 0].set_title("(c) Traditional: loss", fontsize=10); ax[1, 1].set_title("(d) MAGNET: loss", fontsize=10)
    tidy(*ax.ravel()); save(fig, "moons", P)

    # Figure 2: wave
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.8))
    for a, key, title in ((ax[0, 0], "model_reg", "(a) Traditional: ReLU, tanh, MSE"),
                          (ax[0, 1], "model_magnet_reg", "(b) MAGNET: Fi, infidelity loss")):
        a.scatter(w["X_wave"], w["Y_wave"], s=4, color=P["std"], alpha=0.5, label="training")
        a.scatter(w["X_wave_val"], w["Y_wave_val"], s=10, marker="x", color=P["true"], lw=0.7, label="validation")
        a.plot(xs, w["wave"](xs), ":", color=P["true"], lw=1.2, label="true wave")
        a.plot(xs, np.asarray(w[key].predict(xs)), color=P["gn"], lw=2, label="fit")
        a.set_title(title, fontsize=10); a.set_xlabel("$x$"); a.set_ylabel("$y$")
    ax[0, 0].legend(fontsize=7.5, loc="lower left", framealpha=0.9, ncol=2)
    for a, hk, lab in ((ax[1, 0], "history_reg", "MSE"), (ax[1, 1], "history_magnet_reg", "infidelity loss")):
        a.plot(w[hk]["loss"], color=P["gn"], lw=2, label="training")
        a.plot(w[hk]["val_loss"], "--", color=P["std"], lw=1.6, label="validation")
        a.set_xlabel("epoch"); a.set_ylabel(lab); a.legend(fontsize=8, frameon=False)
    ax[1, 0].set_title("(c) Traditional: loss", fontsize=10); ax[1, 1].set_title("(d) MAGNET: loss", fontsize=10)
    tidy(*ax.ravel()); save(fig, "wave", P)

    # Figure 3: encoder
    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    cmap = "Greys" if P is GREY else "BuGn"
    for a, key, title in ((ax[0, 0], "encoder_traditional", "(a) Traditional: outputs"),
                          (ax[0, 1], "encoder_magnet", "(b) MAGNET: outputs")):
        im = a.imshow(np.asarray(e[key].predict(e["X"])), cmap=cmap, vmin=0, vmax=1)
        a.set_title(title, fontsize=10); a.set_xlabel("output unit"); a.set_ylabel("input pattern")
        fig.colorbar(im, ax=a, shrink=0.8)
    for a, hk, lab in ((ax[1, 0], "history_traditional", "MSE"), (ax[1, 1], "history_magnet", "infidelity loss")):
        a.plot(e[hk]["loss"], color=P["gn"], lw=2)
        a.set_xlabel("epoch"); a.set_ylabel(lab)
    ax[1, 1].axhline(1, color=P["true"], ls=":", lw=0.8)
    ax[1, 0].set_title("(c) Traditional: loss", fontsize=10); ax[1, 1].set_title("(d) MAGNET: loss", fontsize=10)
    tidy(*ax[1]); save(fig, "encoder", P)
