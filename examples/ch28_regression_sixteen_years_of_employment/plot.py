# Draws the figure of Chapter 28: longley.png (and longley_bw.png).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
year, y = L["data"]["Year"].values, L["y"]
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    a.plot(year, y, "o-", color=P["true"], ms=4, lw=1, label="published")
    a.plot(year, y + L["e_ls"], "s", mfc="none", color=P["std"], label="least squares")
    a.plot(year, y + L["e_gn"], "^", color=P["gn"], ms=5, label="gnostic")
    a.set_title("(a) Data as published: each year predicted\nfrom the other fifteen", fontsize=10)
    a.set_xlabel("year"); a.set_ylabel("employed (millions)"); a.legend(fontsize=8, frameon=False)
    x = np.arange(len(year)); wdt = 0.4
    b.bar(x - wdt / 2, np.abs(L["e_ls_t"]), wdt, color=P["std"], label="least squares")
    b.bar(x + wdt / 2, np.abs(L["e_gn_t"]), wdt, color=P["gn"], label="gnostic")
    b.set_yscale("log"); b.set_xticks(x[::3]); b.set_xticklabels(year[::3])
    b.set_title("(b) One typo in 1952: size of each prediction error", fontsize=10)
    b.set_xlabel("year predicted"); b.set_ylabel("|error| (millions, log scale)")
    b.legend(fontsize=8, frameon=False)
    tidy(a, b); save(fig, "longley", P)

# Figure 2: the gnostic look at the target with the typo: eda.png
yt, f_i = L["y_typo"], L["f_i"]
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    a.plot(year, yt, "o", color=P["gn"], ms=5)
    a.axhline(yt.mean(), color=P["std"], ls="--", lw=1.2, label=f"mean {yt.mean():.1f}")
    a.axhline(L["z0"], color=P["gn"], lw=1.2, label=f"gnostic centre $Z_0$ {L['z0']:.1f}")
    a.set_yscale("log"); a.set_xlabel("year"); a.set_ylabel("employed (millions, log scale)")
    a.set_title("(a) The target with the typo in 1952", fontsize=10)
    a.legend(fontsize=8, frameon=False)
    b.bar(year, f_i, color=[P["std"] if v == f_i.min() else P["gn"] for v in f_i])
    b.set_ylim(0, 1); b.set_xlabel("year"); b.set_ylabel("estimating fidelity $f_i$")
    b.set_title("(b) Fidelity of each year: 1952 stands apart", fontsize=10)
    tidy(a, b); save(fig, "eda", P)

# Figure 3: distribution functions and intervals of the target: gdf.png
r = L["r"]
G, E = L["egdf_y"].results(), L["eldf_y"].results()
xg, xe = L["egdf_y"].di_points_n, L["eldf_y"].di_points_n   # data units
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    gdf_panels((a, b), [(L["egdf_y"], "EGDF"), (L["eldf_y"], "ELDF")], P,
               "employed (millions)", z=y)
    for ax in (a, b):
        ax.axvspan(r["ZL"], r["ZU"], color=P["gn"], alpha=0.12)
        ax.axvspan(r["Z0L"], r["Z0U"], color=P["gn"], alpha=0.35)
        for v in (r["LSB"], r["USB"]):
            ax.axvline(v, color=P["true"], ls=":", lw=1)
    a.set_title("(a) Global: EGDF and its density", fontsize=10)
    b.set_title("(b) Local: ELDF and its density", fontsize=10)
    fig.tight_layout(); save(fig, "gdf", P)

# Interval analysis figure: intervals.png
rest_y = np.delete(L["y_typo"], np.argmin(L["f_i"]))
rows = [("16 years, as published", y, L["intervals"](y)),
        ("15 years, typo set aside", rest_y, L["rest"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "millions employed")
    save(fig, "intervals", P)
