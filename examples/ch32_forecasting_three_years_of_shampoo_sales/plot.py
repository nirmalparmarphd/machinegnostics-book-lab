# Draws the figures of Chapter 32: gdf.png and forecast.png
# (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
sales, R, R_bad, band = L["sales"], L["R"], L["R_bad"], L["band"]
f_i, f_b = L["f_i"], L["f_b"]
G, E = L["egdf_R"], L["eldf_R"]
m = np.arange(1, 37)
for P in (COLOUR, GREY):
    # Figure 1: the gnostic look at R
    fig = plt.figure(figsize=(10, 7.0))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42)
    a = fig.add_subplot(gs[0, 0]); a2 = fig.add_subplot(gs[0, 1]); b = fig.add_subplot(gs[1, :])
    gdf_panels((a, a2), [(G, "EGDF"), (E, "ELDF")], P, "$R$ = sales / trend", z=R,
               loc="center right")
    for ax in (a, a2):
        ax.axvspan(band["ZL"], band["ZU"], color=P["gn"], alpha=0.12)
        for v in (band["LSB"], band["USB"]):
            ax.axvline(v, color=P["true"], ls=":", lw=1)
    a.set_title("(a) EGDF of $R$ and its density", fontsize=10)
    a2.set_title("(b) ELDF of $R$ and its density", fontsize=10)
    w = 0.4
    b.bar(m[:24] - w / 2, f_i, w, color=P["std"], label="data as published")
    b.bar(m[:24] + w / 2, f_b, w, color=P["gn"], label="month 16 entered three times")
    b.axhline(0.1, color=P["true"], ls="--", lw=1)
    b.set_ylim(0, 1); b.set_xticks([1, 6, 11, 16, 21, 24])
    b.set_xlabel("month"); b.set_ylabel("estimating fidelity $f_i$ of $R$")
    b.set_title("(c) Fidelity of each training month", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    tidy(b); save(fig, "gdf", P)
    # Figure 2: forecasts; top row the trends, bottom row one month ahead
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))
    (a, b), (c, d) = axes
    b.sharey(a); d.sharey(c); b.tick_params(labelleft=False); d.tick_params(labelleft=False)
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
    for ax, (train, f, title) in zip((c, d), (
            (sales, L["ahead"], "(c) One month ahead, data as published"),
            (L["y16"], L["ahead16"], "(d) One month ahead, month 16 entered three times"))):
        ax.plot(m[:24], train[:24], "o-", color=P["true"], ms=3, lw=0.8)
        ax.plot(m[24:], sales[24:], "o", color=P["true"], mfc="white", ms=4)
        ax.plot(m[24:], f[:, 0], "--", color=P["std"], lw=1.5, marker="s", ms=3,
                label="ARIMA(2,1,0), statsmodels")
        ax.plot(m[24:], f[:, 1], "-", color=P["gn"], lw=1.8, marker="^", ms=3.5,
                label="gnostic ARIMA(2,1,0)")
        ax.plot(m[24:], f[:, 2], ":", color=P["c3"], lw=1.6,
                label="gnostic trend, refitted monthly")
        ax.set_title(title, fontsize=10); ax.set_xlabel("month")
        ax.set_xlim(18.5, 36.5); ax.set_ylim(150, 720)
    d.text(19, 690, "month 16 (entered three times)\nlies to the left of this view",
           fontsize=7.5, va="top")
    c.set_ylabel("sales"); c.legend(fontsize=7.5, frameon=False, loc="upper left")
    tidy(a, b, c, d); fig.tight_layout(); save(fig, "forecast", P)

# Interval analysis figure: intervals.png
rows = [("24 months,\nas published", R, band),
        ("23 months,\nfault set aside", np.delete(R_bad, L["k"]), L["rest"])]
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(rows)))
    interval_rows(ax, rows, P, "ratio to the trend, $R = Z/Z_0$")
    save(fig, "intervals", P)
