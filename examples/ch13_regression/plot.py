# Draws the figures of Chapter 13: lines.png and anscombe.png (and their _bw versions).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.models import LinearRegressor, PolynomialRegressor

rng = np.random.default_rng(1)
x = np.linspace(0, 10, 30)
y = 3 + 2 * x + rng.normal(0, 1, 30)
bad = [5, 12, 20, 26]
y[bad] += [15, 12, 18, 14]
lin = LinearRegressor(); lin.fit(x.reshape(-1, 1), y)
ls = np.polyfit(x, y, 1)

x2 = np.linspace(0, 3, 25)
y2 = 2 + x2 + 1.5 * x2**2 + rng.normal(0, 0.4, 25)
bad2 = [3, 17, 23]
y2[bad2] += [6, -7, 8]
poly = PolynomialRegressor(degree=2); poly.fit(x2.reshape(-1, 1), y2)
ls2 = np.polyfit(x2, y2, 2)

ax_x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], dtype=float)
x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], dtype=float)
ys = {"I": [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
      "II": [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
      "III": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
      "IV": [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]}


def panel(ax, xx, yy, w, bad_idx, xs, f_true, f_ls, f_gn, title):
    ax.plot(xs, f_true(xs), ":", color=P["true"], lw=1.2, label="true")
    ax.plot(xs, f_ls(xs), "--", color=P["std"], lw=2, label="least squares")
    ax.plot(xs, f_gn(xs), "-", color=P["gn"], lw=2.4, label="gnostic")
    ax.scatter(xx, yy, s=15 + 900 * w / w.max(), color=P["gn"], alpha=0.5, edgecolor="black", lw=0.5, zorder=3)
    ax.scatter(xx[bad_idx], yy[bad_idx], s=45, facecolor="none", edgecolor=P["bad"], lw=1.8, zorder=4,
               label="planted bad reading")
    ax.set_title(title, fontsize=10); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(fontsize=8, frameon=False, loc="upper left")


for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    xs = np.linspace(0, 10, 50)
    panel(a, x, y, np.asarray(lin.weights), bad, xs, lambda t: 3 + 2 * t, np.poly1d(ls),
          lambda t: lin.predict(t.reshape(-1, 1)), "(a) Straight line, four upward spikes")
    xs2 = np.linspace(0, 3, 50)
    panel(b, x2, y2, np.asarray(poly.weights), bad2, xs2, lambda t: 2 + t + 1.5 * t**2, np.poly1d(ls2),
          lambda t: poly.predict(t.reshape(-1, 1)), "(b) Curve of degree 2, three bad readings")
    tidy(a, b); save(fig, "lines", P)

    fig, grid = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    axes = grid.ravel()
    for ax, (name, yy) in zip(axes, ys.items()):
        xx = x4 if name == "IV" else ax_x
        yy = np.array(yy)
        gn = LinearRegressor(); gn.fit(xx.reshape(-1, 1), yy)
        xs = np.linspace(3, 20, 20)
        ax.plot(xs, np.poly1d(np.polyfit(xx, yy, 1))(xs), "--", color=P["std"], lw=2, label="least squares")
        ax.plot(xs, gn.coefficients[0] + gn.coefficients[1] * xs, "-", color=P["gn"], lw=2.2, label="gnostic")
        w = np.asarray(gn.weights)
        ax.scatter(xx, yy, s=15 + 250 * w / w.max(), color=P["gn"], alpha=0.55, edgecolor="black", lw=0.5, zorder=3)
        ax.set_title(f"Dataset {name}", fontsize=10)
    for ax in grid[1]:
        ax.set_xlabel("x")
    for ax in grid[:, 0]:
        ax.set_ylabel("y")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    tidy(*axes); save(fig, "anscombe", P)
