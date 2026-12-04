# Draws the figures of Chapter 31: gdf.png, intervals.png and
# results.png (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
data, groups, table = L["data"], L["groups"], L["table"]
G, E, zw = L["egdf_w"], L["eldf_w"], groups.get_group((60, 60)).values
angles = [0, 30, 60, 90]
marks = ["o", "s", "^", "D"]
rng = np.random.default_rng(0)
for P in (COLOUR, GREY):
    cols = [P["std"], P["c3"], P["gn"], P["true"]]
    # Figure 1: the readings, and the distribution functions of one group
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, al in enumerate(angles):
        d = data[data["alpha"] == al]
        a.plot(d["Q[W]"] + (i - 1.5) * 3 + rng.uniform(-0.6, 0.6, len(d)), d["TR[K/W]"],
               marks[i], color=cols[i], ms=3, mfc="none", alpha=0.7, label=f"{al}°")
    a.set_xticks([40, 60, 80, 100, 120]); a.set_xlabel("heat input Q (W)")
    a.set_ylabel("thermal resistance TR (K/W)")
    a.set_title("(a) Every reading, by heat input and angle", fontsize=10)
    a.legend(title="angle", fontsize=8, title_fontsize=8, frameon=False)
    b.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6, label="EGDF")
    b.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4, ls="--", label="ELDF")
    b.plot(zw, np.zeros_like(zw), "|", color=P["true"], ms=10)
    b.set_xlabel("TR (K/W), 60°, 60 W"); b.set_ylabel("distribution function")
    b.set_title("(b) Distribution functions of the widest group", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper left")
    tidy(a, b); save(fig, "gdf", P)
    # Figure 2: interval analysis of every group, centred on Z0
    rows = []
    for _, g in table.iterrows():
        z = groups.get_group((g.alpha, g.Q)).values - g.Z0
        r = {k: g[k] - g.Z0 for k in ("Z0", "Z0L", "Z0U", "ZL", "ZU", "LSB", "USB")}
        rows.append((f"{g.alpha:.0f}°, {g.Q:.0f} W", z, r))
    fig, ax = plt.subplots(figsize=(9, 9.5))
    interval_rows(ax, rows, P, "TR − $Z_0$ (K/W)")
    n = len(rows)
    for i, (_, g) in enumerate(table.iterrows()):
        k = n - 1 - i
        ax.errorbar(g["mean"] - g.Z0, k - 0.3, xerr=g.ci, fmt="o", ms=3, color=P["bad"],
                    mfc="white", capsize=2, lw=1, label="mean ± 95% CI" if i == 0 else None)
    for k in range(5, n, 5):
        ax.axhline(n - k - 0.5, color=P["std"], lw=0.4, ls=":")
    ax.set_xlim(-0.17, 0.13)
    h = ax.get_legend().legend_handles + ax.get_legend_handles_labels()[0]
    ax.legend(handles=h, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, handlelength=1.6)
    save(fig, "intervals", P)
    # Figure 3: the decision
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, al in enumerate(angles):
        g = table[table.alpha == al]
        x = g.Q + (i - 1.5) * 2.5
        ax.errorbar(x, g.Z0, yerr=[g.Z0 - g.ZL, g.ZU - g.Z0], fmt=marks[i] + "-", color=cols[i],
                    ms=4, capsize=2, lw=1, label=f"{al}°")
    ax.set_xticks([40, 60, 80, 100, 120]); ax.set_xlabel("heat input Q (W)")
    ax.set_ylabel("$Z_0$ and typical data interval (K/W)")
    ax.legend(title="angle", fontsize=8, title_fontsize=8, frameon=False)
    tidy(ax); save(fig, "results", P)
