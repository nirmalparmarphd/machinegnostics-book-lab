# Draws the figures of Chapter 33: gdf.png, ranges.png, results.png,
# training.png, regions.png and intervals.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
X, y, tsh, tsh_bad, hypo = L["X"], L["y"], L["tsh"], L["tsh_bad"], L["hypo"]
G, E = L["egdf_t"], L["eldf_t"]
s_lo, s_hi = L["statistical_range"](tsh)
g_lo, g_hi = L["ia_tsh"]["LSB"], L["ia_tsh"]["USB"]
sb_lo, sb_hi = L["statistical_range"](tsh_bad)
gb_lo, gb_hi = L["ia_bad"]["LSB"], L["ia_bad"]["USB"]
marks = ["o", "s", "^"]
for P in (COLOUR, GREY):
    cols = [P["gn"], P["c3"], P["std"]]
    # Figure 1: the data and the distribution functions of healthy TSH
    fig = plt.figure(figsize=(10, 7.0))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42)
    a = fig.add_subplot(gs[0, :]); b = fig.add_subplot(gs[1, 0]); c = fig.add_subplot(gs[1, 1])
    for k, name in enumerate(L["names"]):
        a.plot(X[y == k, 1], X[y == k, 3], marks[k], color=cols[k], ms=4,
               mfc="none" if k == 1 else cols[k], label=name)
    a.set_yscale("log"); a.set_xlabel("T4"); a.set_ylabel("TSH (log scale)")
    a.set_title("(a) Two tests, three diagnoses", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    gdf_panels((b, c), [(G, "EGDF"), (E, "ELDF")], P, "TSH, healthy patients", z=tsh,
               loc="center right")
    b.set_title("(b) EGDF and its density, healthy TSH", fontsize=10)
    c.set_title("(c) ELDF and its density, healthy TSH", fontsize=10)
    tidy(a); save(fig, "gdf", P)
    # Figure 2: the reference ranges
    fig, ax = plt.subplots(figsize=(9, 3.4))
    rows = [("statistical, as published", s_lo, s_hi, P["std"]),
            ("gnostic, as published", g_lo, g_hi, P["gn"]),
            ("statistical, with fault", sb_lo, sb_hi, P["std"]),
            ("gnostic, with fault", gb_lo, gb_hi, P["gn"])]
    for i, (label, lo, hi, c) in enumerate(rows[::-1]):
        ax.plot([lo, hi], [i, i], color=c, lw=5, solid_capstyle="butt")
        ax.text(hi + 0.15, i, f"[{lo:.2f}, {hi:.2f}]", va="center", fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=9)
    ax.plot(tsh, np.full_like(tsh, 4.0), "|", color=P["gn"], ms=8)
    ax.plot(hypo[hypo < 8], np.full(np.sum(hypo < 8), 4.6), "|", color=P["bad"], ms=8)
    ax.text(8.1, 4.0, "healthy", va="center", fontsize=8)
    ax.text(8.1, 4.6, f"hypo ({np.sum(hypo >= 8)} more above 8)", va="center", fontsize=8)
    ax.axvline(0, color=P["true"], lw=0.8, ls=":")
    ax.set_xlim(-2.6, 10.5); ax.set_ylim(-0.6, 5.0); ax.set_xlabel("TSH")
    tidy(ax); save(fig, "ranges", P)
    # Figure 3: the networks
    fig, ax = plt.subplots(figsize=(7, 3.3))
    mean = np.mean(L["scores"], axis=0)
    x = np.arange(3); w = 0.38
    for j, (txt, c) in enumerate((("standard network", P["std"]), ("MAGNET network", P["gn"]))):
        bars = ax.bar(x + (j - 0.5) * w, mean[j::2], w, color=c, label=txt)
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(["data as\npublished", "four TSH\nvalues x10", "x10, screened\nfirst"], fontsize=9)
    ax.set_ylim(0.8, 1.0); ax.set_ylabel("mean test accuracy")
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.14))
    tidy(ax); save(fig, "results", P)

# Interval analysis figure: intervals.png
rows = [("150 healthy,\nas published", tsh, L["ia_tsh"]),
        ("healthy, fault\nset aside", tsh_bad[~L["flagged"]], L["ia_bad"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "TSH")
    save(fig, "intervals", P)

# Training curves: training.png
ep = np.arange(1, 1001); ck = np.arange(10, 1001, 10)
own = {"standard": L["loss"]["standard"] / L["loss"]["standard"][0],
       "magnet": (L["loss"]["magnet"] - 1) / (L["loss"]["magnet"][0] - 1)}
for P in (COLOUR, GREY):
    sty = {"standard": dict(color=P["std"], ls="--", lw=1.8, label="standard network (MSE loss)"),
           "magnet": dict(color=P["gn"], ls="-", lw=2.0, label="MAGNET network (infidelity loss)")}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    a, b, c, d = axes.ravel()
    for k in ("standard", "magnet"):
        a.plot(ep, own[k], **sty[k])
        b.plot(ck, L["checks"][k][:, 0], **sty[k])
        c.plot(ck, L["checks"][k][:, 1], **sty[k])
        d.plot(ck, L["checks"][k][:, 2], **sty[k])
    a.set_title("(a) Each network's own loss, as a share of its start", fontsize=10)
    a.set_ylabel("loss left (MSE; infidelity above 1)")
    b.set_title("(b) One yardstick: MSE of the outputs, training half", fontsize=10)
    b.set_ylabel("mean squared error"); b.set_yscale("log")
    c.set_title("(c) Training accuracy", fontsize=10); c.set_ylabel("accuracy")
    d.set_title("(d) Test accuracy", fontsize=10); d.set_ylabel("accuracy")
    for ax in (c, d):
        ax.set_ylim(0.4, 1.0); ax.axhline(0.9, color=P["true"], lw=0.6, ls=":")
    for ax in axes.ravel():
        ax.set_xlabel("epoch"); tidy(ax)
    a.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); save(fig, "training", P)

# Decision regions on T4 and TSH: regions.png
from matplotlib.colors import ListedColormap
for P in (COLOUR, GREY):
    tones = ["#FFFFFF", "#D9D9D9", "#A6A6A6"] if P is GREY else ["#FFFFFF", "#F6D5C8", "#BFE3DE"]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), sharex=True, sharey=True)
    for i, kind in enumerate(("standard", "magnet")):
        for j, done in enumerate((10, 50, 200, 1000)):
            ax = axes[i, j]
            ax.contourf(L["G4"], L["GT"], L["regions"][kind, done], levels=[-0.5, 0.5, 1.5, 2.5],
                        cmap=ListedColormap(tones))
            ax.contour(L["G4"], L["GT"], L["regions"][kind, done], levels=[0.5, 1.5],
                       colors=P["true"], linewidths=0.8)
            for c, (mk, nm) in enumerate(zip(("o", "^", "s"), L["names"])):
                s = L["y"] == c
                ax.plot(X[s, 1], X[s, 3], mk, ms=3, color=[P["std"], P["bad"], P["gn"]][c],
                        mfc="none" if c == 0 else None, label=nm)
            ax.set_yscale("log")
            if i == 0: ax.set_title(f"after {done} epochs", fontsize=9.5)
            if i == 1: ax.set_xlabel("T4")
            if j == 0: ax.set_ylabel(("standard network" if kind == "standard" else "MAGNET network") + "\nTSH (log scale)")
    axes[0, 0].legend(fontsize=7, frameon=True, framealpha=0.9, loc="upper right", handletextpad=0.2)
    fig.tight_layout(); save(fig, "regions", P)
