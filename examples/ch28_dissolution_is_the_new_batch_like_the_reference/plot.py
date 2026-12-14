# Draws the figures of Chapter 28: profiles.png, slip.png, gdf.png,
# intervals.png, agreement.png and tablets.png (and their _bw versions).
import sys, runpy, io, contextlib, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save, interval_rows, gdf_panels
from machinegnostics.magcal import EGDF, ELDF

with contextlib.redirect_stdout(io.StringIO()):
    L = runpy.run_path("lab.py")
B, means, cen, f2 = L["batches"], L["means"], L["centres"], L["f2"]
tests, cases, iv, F, H = L["tests"], L["cases"], L["iv"], L["F"], L["H"]
slipped, ref_mean, ref_z0 = L["slipped"], L["ref_mean"], L["ref_z0"]
ci, tol, slip_iv = L["ci"], L["tol"], L["r"]
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
t = np.array([0, 30, 60, 90, 180])
marks = ["o", "s", "^", "D", "v"]
styles = ["-", "--", "-.", ":", (0, (5, 1.5, 1, 1.5, 1, 1.5))]
rng = np.random.default_rng(0)
egdf = EGDF(verbose=False, flush=False); egdf.fit(slipped[:, 1])
eldf = ELDF(verbose=False, flush=False); eldf.fit(slipped[:, 1])

for P in (COLOUR, GREY):
    # Figure 1: what the test measures
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for x in B["reference"]:
        a.plot(t, np.r_[0, x], color=P["std"], lw=0.7, alpha=0.7)
    a.plot(t, np.r_[0, means["reference"]], color=P["true"], lw=2, marker="o", ms=4,
           label="mean of the 12 tablets")
    a.plot([], [], color=P["std"], lw=0.7, label="one tablet")
    a.set_title("(a) Reference batch: 12 tablets, one curve each", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="lower right")
    b.plot(t, np.r_[0, means["reference"]], color=P["true"], lw=2.2, label="reference")
    for i, name in enumerate(tests):
        f = f2(means["reference"], means[name])
        b.plot(t, np.r_[0, means[name]], color=P["gn"] if f >= 50 else P["bad"], lw=1.2,
               ls=styles[i], marker=marks[i], ms=4, mfc="white",
               label=f"{name}: f2 = {f:.1f}, {'similar' if f >= 50 else 'not similar'}")
    b.set_title("(b) Mean curve of each batch, and its f2", fontsize=10)
    b.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    for ax in (a, b):
        ax.set_xlabel("time (minutes)"); ax.set_ylabel("drug released (% of dose)")
        ax.set_xticks(t); ax.set_ylim(0, 108); tidy(ax)
    save(fig, "profiles", P)

    # Figure 2: the slip
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a.axhspan(40, 50, color="#E6E6E6", lw=0)
    a.axhline(50, color=P["true"], lw=0.9)
    a.text(-0.45, 50.4, "similar", fontsize=8, va="bottom")
    a.text(-0.45, 49.6, "not similar", fontsize=8, va="top")
    for i, name in enumerate(tests):
        for dx, (r0, r1, tt), col, mk, lab in (
                (-0.17, (means["reference"], ref_mean, means[name]), P["std"], "o", "f2 from means"),
                (0.17, (cen["reference"], ref_z0, cen[name]), P["gn"], "D", "f2 from $Z_0$")):
            v0, v1 = f2(r0, tt), f2(r1, tt)
            a.plot([i + dx] * 2, [v0, v1], color=col, lw=1.3)
            a.plot(i + dx, v0, mk, color=col, mfc="white", ms=5.5,
                   label=f"{lab}, clean" if i == 0 else None)
            a.plot(i + dx, v1, mk, color=col, ms=5.5, label=f"{lab}, with slip" if i == 0 else None)
            if (v0 >= 50) != (v1 >= 50):
                a.plot(i + dx, v1, "o", mfc="none", mec=P["bad"], ms=13, mew=1.6,
                       label="the verdict changes" if i == 1 else None)
    a.set_xticks(range(5)); a.set_xticklabels(tests)
    a.set_xlim(-0.5, 4.5); a.set_ylim(43.5, 68); a.set_ylabel("f2")
    a.set_title("(a) One slip in the reference: 53.6 typed as 5.36", fontsize=10)
    a.legend(fontsize=7.5, frameon=False, loc="upper right")
    for row, (k, col, mk, lab) in enumerate(((0, P["std"], "o", "f2 from means"),
                                            (1, P["gn"], "D", "f2 from $Z_0$"))):
        y = 1 - row + rng.uniform(-0.25, 0.25, len(cases))
        flip = cases[:, 2 + k].astype(bool)
        b.plot(cases[~flip, k], y[~flip], mk, color=col, mfc="none", ms=3, alpha=0.5)
        b.plot(cases[flip, k], y[flip], mk, color=P["bad"], ms=3, alpha=0.8)
        b.text(7.4, 1 - row + 0.36, f"verdict changes: {int(flip.sum())} of {len(cases)}",
               fontsize=8, ha="right")
    b.plot([], [], "o", color=P["bad"], ms=4, label="the verdict changes")
    b.plot([], [], "o", color=P["std"], mfc="none", ms=4, label="the verdict holds")
    b.set_yticks([1, 0]); b.set_yticklabels(["f2 from\nmeans", "f2 from\n$Z_0$"])
    b.set_xlim(-7.4, 7.4); b.set_ylim(-0.55, 1.75); b.axvline(0, color=P["true"], lw=0.6)
    b.set_xlabel("change of f2 caused by the slip")
    b.set_title("(b) Every possible slip: 480 cases", fontsize=10)
    b.legend(fontsize=8, frameon=False, loc="lower left")
    tidy(a, b)
    save(fig, "slip", P)

    # Figure 3: the distribution functions of the reference at 60 minutes, with the slip
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    gdf_panels(axes, [(egdf, "EGDF"), (eldf, "ELDF")], P, "% released at 60 min (reference, with slip)",
               z=slipped[:, 1], loc="center left")
    for ax in axes:
        ax.axvline(slipped[:, 1].mean(), color=P["bad"], lw=1, ls=":")
        ax.axvline(egdf.results()["z0"], color=P["true"], lw=1, ls="-.")
    axes[0].text(slipped[:, 1].mean() - 1, 0.55, f"mean\n{slipped[:, 1].mean():.1f}", fontsize=7.5, ha="right")
    axes[0].text(egdf.results()["z0"] - 1, 0.9, f"$Z_0$\n{egdf.results()['z0']:.1f}", fontsize=7.5, ha="right")
    axes[0].set_title("(a) EGDF and its density", fontsize=10)
    axes[1].set_title("(b) ELDF and its density", fontsize=10)
    save(fig, "gdf", P)

    # Figure 4: interval analysis at each time
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.6), gridspec_kw=dict(height_ratios=[0.06, 1, 1]))
    top = fig.add_subplot(axes[0, 0].get_gridspec()[0, :]); top.axis("off")
    axes[0, 0].remove(); axes[0, 1].remove(); axes = axes[1:]
    names = ["reference"] + tests
    for k, ax in enumerate(axes.flat):
        interval_rows(ax, [(n, B[n][:, k], iv[n, k]) for n in names], P,
                      f"% released at {L['TIMES'][k][2:]} min")
        r = iv["reference", k]
        ax.axvspan(r["ZL"], r["ZU"], color=P["c3"], alpha=0.18, lw=0)
        ax.set_title(f"({'abcd'[k]}) {L['TIMES'][k][2:]} minutes", fontsize=10)
        handles = ax.get_legend().legend_handles
        ax.get_legend().remove()
    top.legend(handles=handles, labels=[h.get_label() for h in handles], fontsize=8.5,
               frameon=False, loc="center", ncol=3, handlelength=1.6)
    save(fig, "intervals", P)

    # Figure: agreement, 95% CI of the mean beside the tolerance interval of Z0
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.8), gridspec_kw=dict(height_ratios=[0.035, 1, 1]))
    top = fig.add_subplot(axes[0, 0].get_gridspec()[0, :]); top.axis("off")
    axes[0, 0].remove(); axes[0, 1].remove(); axes = axes[1:]
    names = ["reference"] + tests
    for k, ax in enumerate(axes.flat):
        rows = [(n, ci(B[n][:, k]), B[n][:, k].mean(), tol[n, k], iv[n, k]["Z0"]) for n in names]
        if k == 1:
            rows.append(("reference,\nsimulated slip", ci(slipped[:, 1]), slipped[:, 1].mean(),
                         (slip_iv["Z0L"], slip_iv["Z0U"]), slip_iv["Z0"]))
        c0, g0 = rows[0][1], rows[0][3]
        ax.axvspan(*c0, facecolor="none", edgecolor=P["std"], hatch="////", lw=0, alpha=0.5)
        ax.axvspan(*g0, color=P["gn"], alpha=0.22, lw=0)
        for i, (n, c, m, g, z0) in enumerate(rows):
            y = 7 - i
            ax.plot(c, [y + 0.17] * 2, color=P["std"], lw=1.4, marker="|", ms=8)
            ax.plot(m, y + 0.17, "o", color=P["std"], ms=4, mfc="white")
            ax.plot(g, [y - 0.17] * 2, color=P["gn"], lw=6, solid_capstyle="butt")
            ax.plot(z0, y - 0.17, "D", color=P["true"], ms=3.5)
        ax.set_yticks([7 - i for i in range(len(rows))])
        ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
        ax.set_ylim(7.5 - len(rows), 7.5)
        ax.set_xlabel(f"% released at {L['TIMES'][k][2:]} min")
        ax.set_title(f"({'abcd'[k]}) {L['TIMES'][k][2:]} minutes", fontsize=10)
        tidy(ax)
    handles = [Line2D([], [], color=P["std"], lw=1.4, marker="o", mfc="white", ms=4,
                      label="mean and its 95% confidence interval"),
               Line2D([], [], color=P["gn"], lw=6, label="tolerance interval of $Z_0$"),
               Line2D([], [], color=P["true"], marker="D", ls="", ms=4, label="centre $Z_0$"),
               Patch(facecolor="none", edgecolor=P["std"], hatch="////", label="reference CI"),
               Patch(color=P["gn"], alpha=0.22, label="reference tolerance")]
    top.legend(handles=handles, fontsize=8, frameon=False, loc="center", ncol=3, handlelength=1.8,
               columnspacing=1.1)
    save(fig, "agreement", P)

    # Figure 5: which tablets
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    x = B["test 1"]
    for i in range(12):
        if i in (4, 5):
            a.plot(t, np.r_[0, x[i]], color=P["bad"], lw=1.6, marker="o" if i == 4 else "s", ms=4,
                   label=f"tablet {i + 1}")
        else:
            a.plot(t, np.r_[0, x[i]], color=P["std"], lw=0.7, alpha=0.7,
                   label="the other 10 tablets" if i == 0 else None)
    a.plot(t, np.r_[0, means["reference"]], color=P["true"], lw=1.6, ls="--", label="reference mean")
    a.set_xticks(t); a.set_ylim(0, 108); a.set_xlabel("time (minutes)")
    a.set_ylabel("drug released (% of dose)")
    a.set_title("(a) Test 1: the 12 tablets", fontsize=10)
    a.legend(fontsize=8, frameon=False, loc="lower right")
    b.axvspan(4.5, 6.5, color="#E6E6E6", lw=0)
    b.axhline(0, color=P["true"], lw=0.6)
    for k in range(4):
        b.plot(np.arange(1, 13) + (k - 1.5) * 0.12, H[:, k], marks[k], color=P["gn"] if k < 3 else P["std"],
               mfc="white" if k == 3 else P["gn"], ms=4.5, label=f"{L['TIMES'][k][2:]} min")
    b.set_xticks(range(1, 13)); b.set_xlabel("tablet of test 1")
    b.set_ylabel("relevance $h_i$"); b.set_ylim(-1, 1)
    b.text(0.6, 0.93, "faster than the batch", fontsize=7.5); b.text(0.6, -0.97, "slower than the batch", fontsize=7.5)
    b.set_title("(b) Relevance of each tablet at each time", fontsize=10)
    b.legend(fontsize=7.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    tidy(a, b)
    save(fig, "tablets", P)
