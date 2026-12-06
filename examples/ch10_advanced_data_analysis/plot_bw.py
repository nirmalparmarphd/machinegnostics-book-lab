# Greyscale versions of the seven library plots of Chapter 10, redrawn from the
# same fits with line styles in place of colours: membership_1, cluster_1,
# clusteranalysis_1, clusteranalysis_2, interval_1, interval_2, interval_3
# (each saved as <name>_bw.png). The colour edition uses the library's plot().
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "..")
from mgplot import plt, GREY as P, save, gdf_bounds
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from machinegnostics.magcal import (EGDF, ELDF, DataMembership, DataCluster,
                                    ClusterAnalysis, IntervalAnalysis)

data = np.array([-13.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
ink, mid, band, band2 = P["true"], P["std"], "#E3E3E3", "#B5B5B5"

# Sample bounds: DataMembership on an EGDF
egdf = EGDF(verbose=False, flush=False)
egdf.fit(data)
member = DataMembership(gdf=egdf, verbose=False)
lsb, usb = member.fit()
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.axvspan(lsb, usb, color="#F0F0F0", lw=0, zorder=0)
gdf_bounds(ax, egdf, "EGDF", P, title=f"Sample bounds: LSB = {lsb:.2f}, USB = {usb:.2f}",
           extra=[(lsb, f"LSB = {lsb:.2f}", "--"), (usb, f"USB = {usb:.2f}", "--")],
           legend_loc="upper left")
save(fig, "membership_1", P)


def cluster_figure(dc, name):
    """The two panels of DataCluster.plot(): the density with the cluster
    bounds, and the first derivative used to find them."""
    x = dc.gdf.di_points_n
    pdf = dc.pdf_original
    d1 = np.gradient(dc.pdf_normalized)
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                               gridspec_kw=dict(height_ratios=[3, 2]))
    for ax in (a, b):
        ax.axvspan(dc.LCB, dc.UCB, color=band, lw=0, zorder=0)
        for v in (dc.LCB, dc.UCB):
            ax.axvline(v, color=ink, lw=0.9, ls=":")
        ax.axvline(dc.z0, color=ink, lw=0.9, ls="-.")
    a.plot(x, pdf, color=ink, lw=1.6)
    a.set_ylabel("density")
    a.legend([Line2D([], [], color=ink, lw=1.6), Patch(color=band),
              Line2D([], [], color=ink, lw=0.9, ls=":"), Line2D([], [], color=ink, lw=0.9, ls="-.")],
             ["density", "main cluster", f"LCB = {dc.LCB:.2f}, UCB = {dc.UCB:.2f}",
              f"$Z_0$ = {dc.z0:.2f}"], fontsize=7, loc="upper left", framealpha=0.95, edgecolor="none")
    a.set_title(f"Cluster bounds from the {name}", fontsize=10)
    b.plot(x, d1, color=mid, lw=1.2, ls="--", label="first derivative")
    b.plot(x, dc.pdf_normalized + d1, color=ink, lw=1.6, label="density + first derivative")
    b.axhline(dc.derivative_threshold, color=mid, lw=0.9, ls=":",
              label=f"threshold = {dc.derivative_threshold}")
    b.set_ylabel("normalised"); b.set_xlabel("readings")
    b.legend(fontsize=7, loc="upper left", framealpha=0.95, edgecolor="none")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    return fig


# Cluster bounds: DataCluster on an ELDF
eldf = ELDF(verbose=False, flush=False)
eldf.fit(data)
dc = DataCluster(gdf=eldf, verbose=False)
dc.fit()
save(cluster_figure(dc, "ELDF (DataCluster)"), "cluster_1", P)

# Cluster bounds from the raw data: ClusterAnalysis
ca = ClusterAnalysis(verbose=False, flush=False)
ca.fit(data)
fig, ax = plt.subplots(figsize=(9, 4.2))
gdf_bounds(ax, ca._eldf, "ELDF", P, title="ClusterAnalysis: the ELDF and its density",
           legend_loc="upper left")
save(fig, "clusteranalysis_1", P)
save(cluster_figure(ca._data_cluster, "ELDF (ClusterAnalysis)"), "clusteranalysis_2", P)

# Interval analysis
ia = IntervalAnalysis(verbose=False, n_points=20, flush=False)
ia.fit(data)
r, g = ia.results(), ia._eldf
fig, ax = plt.subplots(figsize=(9, 4.2))
gdf_bounds(ax, g, "ELDF", P, title="IntervalAnalysis: the ELDF and its density",
           legend_loc="upper left")
save(fig, "interval_1", P)

# The centre Z0 as one extra reading moves across the range
sr = ia._intv_engine.search_results
dat, z0s = np.array(sr["datum"]), np.array(sr["z0"])
o = np.argsort(dat)
fig, ax = plt.subplots(figsize=(9, 4.4))
for v in (r["Z0L"], r["Z0U"]):
    ax.axhline(v, color=mid, lw=0.9, ls=":")
ax.plot(dat[o], z0s[o], color=mid, lw=1.0, marker="o", ms=3.5, mfc="white", mec=ink,
        label="$Z_0$ with one extra reading")
ax.plot(r["ZL"], r["Z0L"], "v", ms=9, color=ink, label=f"(ZL, Z0L) = ({r['ZL']:.2f}, {r['Z0L']:.2f})")
ax.plot(r["Z0"], r["Z0"], "s", ms=8, mfc="white", mec=ink, mew=1.5, label=f"$Z_0$ = {r['Z0']:.2f}")
ax.plot(r["ZU"], r["Z0U"], "^", ms=9, color=ink, label=f"(ZU, Z0U) = ({r['ZU']:.2f}, {r['Z0U']:.2f})")
for v, ls in ((r["ZL"], "--"), (r["ZU"], "--"), (r["Z0"], "-.")):
    ax.axvline(v, color=ink, lw=0.9, ls=ls)
ax.plot([], [], " ", label=f"tolerance interval [{r['Z0L']:.2f}, {r['Z0U']:.2f}] (dotted lines)")
ax.plot([], [], " ", label=f"typical data interval [{r['ZL']:.2f}, {r['ZU']:.2f}]")
ax.set_xlabel("value of the extra reading"); ax.set_ylabel("$Z_0$ of the extended sample")
ax.set_title("How the centre moves with one extra reading", fontsize=10)
ax.legend(fontsize=7, loc="upper left", framealpha=0.95, edgecolor="none")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "interval_2", P)

# The intervals on the ELDF
x, F, d = g.di_points_n, g.results()["eldf_points"], g.results()["pdf_points"]
lo, hi = r["DLB"] - 0.07 * (r["DUB"] - r["DLB"]), r["DUB"] + 0.07 * (r["DUB"] - r["DLB"])
k = (x >= lo) & (x <= hi)
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.axvspan(r["ZL"], r["ZU"], color=band, lw=0, zorder=0)
ax.axvspan(r["Z0L"], r["Z0U"], color=band2, lw=0, zorder=0)
ax.plot(x[k], F[k], color=ink, lw=1.6, label="ELDF")
ax.plot(data, np.full(len(data), 0.02), "|", color=ink, ms=10, label="readings")
ax.axvline(r["Z0"], color=ink, lw=0.9, ls="-.", label=f"$Z_0$ = {r['Z0']:.2f}")
for key in ("DLB", "DUB"):
    ax.axvline(r[key], color=ink, lw=0.8)
for key in ("LSB", "USB"):
    ax.axvline(r[key], color=mid, lw=1.0, ls="--")
ax2 = ax.twinx()
ax2.plot(x[k], d[k], color=mid, lw=1.4, ls="--")
ax2.set_ylim(0, 1.08 * d[k].max()); ax2.set_ylabel("density")
ax.set_xlim(lo, hi); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("readings"); ax.set_ylabel("ELDF")
h, l = ax.get_legend_handles_labels()
h += [Line2D([], [], color=mid, lw=1.4, ls="--"), Patch(color=band), Patch(color=band2),
      Line2D([], [], color=ink, lw=0.8), Line2D([], [], color=mid, lw=1.0, ls="--")]
l += ["density", f"typical data interval [{r['ZL']:.2f}, {r['ZU']:.2f}]",
      f"tolerance interval [{r['Z0L']:.2f}, {r['Z0U']:.2f}]",
      f"data bounds {r['DLB']:.2f}, {r['DUB']:.2f}", f"sample bounds {r['LSB']:.2f}, {r['USB']:.2f}"]
ax2.legend(h, l, fontsize=7, loc="upper left", framealpha=0.95, edgecolor="none")
ax.set_title(f"Interval analysis on the ELDF ($Z_0$ = {r['Z0']:.2f})", fontsize=10)
ax.spines[["top"]].set_visible(False); ax2.spines[["top"]].set_visible(False)
save(fig, "interval_3", P)
