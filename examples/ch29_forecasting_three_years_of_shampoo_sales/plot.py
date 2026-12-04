# Draws the figures of Chapter 29: gdf.png and forecast.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
sales, R, R_bad, band = L["sales"], L["R"], L["R_bad"], L["band"]
f_i, f_b = L["f_i"], L["f_b"]
G, E = L["egdf_R"], L["eldf_R"]
m = np.arange(1, 37)
for P in (COLOUR, GREY):
    # Figure 1: the gnostic look at R
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7))
    a.plot(G.di_points_n, G.results()["egdf_points"], color=P["gn"], lw=1.6, label="EGDF")
    a.plot(E.di_points_n, E.results()["eldf_points"], color=P["std"], lw=1.4, ls="--", label="ELDF")
    a.axvspan(band["ZL"], band["ZU"], color=P["gn"], alpha=0.12, label="typical interval")
    for v in (band["LSB"], band["USB"]):
        a.axvline(v, color=P["true"], ls=":", lw=1)
    a.plot(R, np.zeros_like(R), "|", color=P["true"], ms=12)
    a.set_xlabel("$R$ = sales / trend"); a.set_ylabel("distribution function")
    a.set_title("(a) Distribution functions of $R$, sample bounds dotted", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="upper left")
    w = 0.4
    b.bar(m[:24] - w / 2, f_i, w, color=P["std"], label="data as published")
    b.bar(m[:24] + w / 2, f_b, w, color=P["gn"], label="month 16 entered three times")
    b.axhline(0.1, color=P["true"], ls="--", lw=1)
    b.set_ylim(0, 1); b.set_xticks([1, 6, 11, 16, 21, 24])
    b.set_xlabel("month"); b.set_ylabel("estimating fidelity $f_i$ of $R$")
    b.set_title("(b) Fidelity of each training month", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    tidy(a, b); save(fig, "gdf", P)
    # Figure 2: forecasts
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    ls, gn = L["forecasts"](sales[:24])
    y = sales[:24].copy(); y[15] *= 3
    ls_b, gn_b = L["forecasts"](y)
    for ax, (train, f_ls, f_gn, title) in zip((a, b), (
            (sales[:24], ls, gn, "(a) Data as published"),
            (y, ls_b, gn_b, "(b) Month 16 entered three times"))):
        ax.plot(m[:24], train, "o-", color=P["true"], ms=3, lw=0.8, label="training months")
        ax.plot(m[24:], sales[24:], "o", color=P["true"], mfc="white", ms=4, label="third year (actual)")
        ax.plot(m[24:], f_ls, "--", color=P["std"], lw=1.5, label="least-squares forecast")
        ax.plot(m[24:], f_gn, "-", color=P["gn"], lw=1.8, label="gnostic forecast")
        ax.set_title(title, fontsize=10); ax.set_xlabel("month")
    a.fill_between(m[24:], gn * band["ZL"], gn * band["ZU"], color=P["gn"], alpha=0.15,
                   label="gnostic typical band")
    a.set_ylabel("sales"); a.legend(fontsize=7, frameon=False, loc="upper left")
    b.set_ylim(0, 950)
    tidy(a, b); save(fig, "forecast", P)

# Interval analysis figure: intervals.png
rows = [("24 months,\nas published", R, band),
        ("23 months,\nfault set aside", np.delete(R_bad, L["k"]), L["rest"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "ratio to the trend, $R = Z/Z_0$")
    save(fig, "intervals", P)
