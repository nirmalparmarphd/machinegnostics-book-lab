# %% [markdown]
# # Chapter 28. Uncertainty in a pulsating heat pipe
# Which mounting angle gives a pulsating heat pipe the lowest thermal
# resistance? One heat input (40 W), the evaporator at 350 K, and four
# angles, seen through the statistical and the gnostic lens.

# %%
import numpy as np
import pandas as pd
from scipy import stats
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. From a big log to small data
# The experiment logged about one row per second. One operating
# condition, 40 W with the evaporator at 350 K, leaves a few readings
# per angle.

# %%
URL = ("https://raw.githubusercontent.com/nirmalparmarphd/"
       "machinegnostics-clphp/main/src/database.csv")
log = pd.read_csv(URL)
print(f"{len(log):,} rows logged")
columns = ["Q[W]", "alpha", "Te_mean[K]", "TR[K/W]"]
readings = log[columns].drop_duplicates()      # one row per reading
print(f"{len(readings):,} distinct readings")
data = readings[(readings["Q[W]"] == 40)
                & (readings["Te_mean[K]"].round() == 350)]
groups = {a: g["TR[K/W]"].values for a, g in data.groupby("alpha")}
print(len(data), "readings at 40 W and 350 K")
print("readings per angle:", {a: len(z) for a, z in groups.items()})

# %% [markdown]
# ## 2. The statistical lens: mean and 95% confidence interval

# %%
def statistics(z):
    """Mean, standard deviation and the half-width of the 95%
    confidence interval of the mean."""
    n, m, s = len(z), z.mean(), z.std(ddof=1)
    return m, s, stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)


print("angle   n   mean     s     95% CI of the mean")
for a, z in groups.items():
    m, s, h = statistics(z)
    print(f"{a:4d} {len(z):4d}  {m:.3f}  {s:.3f}  "
          f"[{m - h:.3f}, {m + h:.3f}]")

# %% [markdown]
# ## 3. The gnostic lens: centre, homogeneity, fidelity, peaks
# EGDF centre Z0 and scale S (Chapter 9), homogeneity (Chapter 10),
# the fidelity f_i and relevance h_i of each reading (Chapter 7),
# and the peaks of the ELDF density.

# %%
def gnostic_look(z):
    """EGDF and ELDF of one group: Z0, S, homogeneity, fidelity and
    relevance of each reading (in reading order), ELDF peaks."""
    egdf = EGDF(verbose=False, flush=False)     # flush=False keeps fi
    egdf.fit(z)
    homog = DataHomogeneity(gdf=egdf, verbose=False).fit(plot=False)
    f_i = np.empty(len(z))
    h_i = np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)
    h_i[np.argsort(z)] = egdf.hi.mean(axis=1)
    eldf = ELDF(verbose=False, flush=False)
    eldf.fit(z)
    x, d = eldf.di_points_n, eldf.results()["pdf_points"]
    peaks = [x[k] for k in range(1, len(d) - 1)
             if d[k] > d[k - 1] and d[k] >= d[k + 1]]
    return egdf, eldf, homog, f_i, h_i, peaks


looks = {a: gnostic_look(z) for a, z in groups.items()}
print("angle   Z0     S   homogeneous  lowest f_i (z, h_i)  ELDF peaks")
for a, (egdf, eldf, homog, f_i, h_i, peaks) in looks.items():
    z0, S = egdf.results()["z0"], egdf.params["S_global"]
    k = f_i.argmin()
    low = f"{f_i[k]:.2f} ({groups[a][k]:.2f}, {h_i[k]:+.2f})"
    print(f"{a:4d}  {z0:.3f} {S:.2f}  {str(homog):11s}  {low:20s}"
          f" {', '.join(f'{p:.3f}' for p in peaks)}")

# %% [markdown]
# ## 4. Two states at 90 degrees
# The ELDF of the vertical heat pipe has two peaks. Split its
# readings at the valley of the density between them.

# %%
egdf90, eldf90, _, _, _, peaks90 = looks[90]
x, d = eldf90.di_points_n, eldf90.results()["pdf_points"]
between = (x > peaks90[0]) & (x < peaks90[1])
valley = x[between][np.argmin(d[between])]
z90 = groups[90]
states = {"lower": z90[z90 < valley], "upper": z90[z90 >= valley]}
print(f"valley at {valley:.3f} K/W")
for name, z in states.items():
    print(f"  {name} state: {len(z):2d} readings, {z.min():.2f} to "
          f"{z.max():.2f}, mean {z.mean():.3f}")

# %% [markdown]
# ## 5. Interval analysis (Chapter 11)
# Tolerance interval of the centre and typical data interval of the
# readings, for each angle and for each state at 90 degrees.

# %%
def intervals(z):
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


rows = {f"{a} deg": z for a, z in groups.items() if a != 90}
rows.update({f"90 deg, {k} state": z for k, z in states.items()})
results = {name: intervals(z) for name, z in rows.items()}
print(f"{'group':19s}  Z0     tolerance        typical")
for name, r in results.items():
    print(f"{name:19s} {r['Z0']:.3f} [{r['Z0L']:.3f}, {r['Z0U']:.3f}]"
          f" [{r['ZL']:.3f}, {r['ZU']:.3f}]")

# %% [markdown]
# ## 6. The decision: which angle, and how firmly?
# Compare 30 and 60 degrees by the overlap of their intervals, and
# the worse state at 90 degrees with the other angles.

# %%
def overlap(a, b, lo, hi):
    return max(a[lo], b[lo]) <= min(a[hi], b[hi])


r30, r60 = results["30 deg"], results["60 deg"]
print("30 and 60 deg: tolerance intervals overlap:",
      overlap(r30, r60, "Z0L", "Z0U"))
print("30 and 60 deg: typical data intervals overlap:",
      overlap(r30, r60, "ZL", "ZU"))
top90 = results["90 deg, upper state"]["ZU"]
others = min(results[k]["ZL"] for k in ("0 deg", "30 deg", "60 deg"))
print(f"90 deg, upper state, typical readings up to {top90:.3f} K/W")
print(f"other angles, typical readings from {others:.3f} K/W")
for name in ("90 deg, upper state", "90 deg, lower state"):
    gain = 1 - results[name]["Z0"] / r30["Z0"]
    print(f"{name}: Z0 {gain:.0%} below 30 deg")
