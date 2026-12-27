# %% [markdown]
# # Chapter 27. Measurement: the density of the Earth
# Cavendish's 29 determinations of the mean density of the Earth (1798),
# described with 95% statistical intervals and with gnostic intervals.

# %%
import numpy as np
import pandas as pd
from scipy import stats
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://vincentarelbundock.github.io/Rdatasets/"
       "csv/HistData/Cavendish.csv")
data = pd.read_csv(URL)
D = data["density"].values            # density relative to water
print(len(D), "determinations, from", D.min(), "to", D.max())

# %% [markdown]
# ## 2. The statistical view: the mean and two 95% intervals
# The confidence interval for the mean, and the range expected to hold
# 95% of single readings, both from the t distribution.

# %%
def statistics(z):
    """Mean, standard deviation, 95% confidence interval for the
    mean, and 95% range for a single new reading."""
    n, m, s = len(z), z.mean(), z.std(ddof=1)
    t = stats.t.ppf(0.975, n - 1)
    ci = (m - t * s / np.sqrt(n), m + t * s / np.sqrt(n))
    pi = (m - t * s * np.sqrt(1 + 1 / n), m + t * s * np.sqrt(1 + 1 / n))
    return m, s, ci, pi


def show(lo, hi):
    return f"[{lo:.3f}, {hi:.3f}]"


m, s, ci, pi = statistics(D)
print(f"mean {m:.3f}   standard deviation {s:.3f}")
print(f"95% confidence interval for the mean  {show(*ci)}  "
      f"width {ci[1] - ci[0]:.3f}")
print(f"95% range for a single reading        {show(*pi)}  "
      f"width {pi[1] - pi[0]:.3f}")

# %% [markdown]
# ## 3. The gnostic view: centre, scale, homogeneity and fidelity
# The global EGDF and the local ELDF (Chapter 9), the homogeneity test
# (Chapter 10), and the estimating fidelity f_i and relevance h_i of
# each reading (Chapter 7): how well it agrees, and on which side.

# %%
def gnostic_look(z):
    """Fit an EGDF; return it, its homogeneity, and the fidelity f_i
    and relevance h_i of each reading, in reading order."""
    egdf = EGDF(verbose=False, flush=False)       # flush=False keeps fi
    egdf.fit(z)
    test = DataHomogeneity(gdf=egdf, verbose=False)
    test.fit(plot=False)
    f_i = np.empty(len(z))
    h_i = np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)   # mean over the sample
    h_i[np.argsort(z)] = egdf.hi.mean(axis=1)   # sign: side of reading
    return egdf, test.results()["is_homogeneous"], f_i, h_i


egdf, homog, f_i, h_i = gnostic_look(D)
eldf = ELDF(verbose=False, flush=False)
eldf.fit(D)
print(f"EGDF: Z0 {egdf.results()['z0']:.3f}  "
      f"S {egdf.params['S_global']:.3f}  homogeneous {homog}")
print(f"ELDF: Z0 {eldf.results()['z0']:.3f}")
k = np.argmin(f_i)
print(f"lowest fidelity {f_i[k]:.3f}: reading {k + 1} ({D[k]}), "
      f"relevance {h_i[k]:+.3f}")
print(f"median of the others: fidelity "
      f"{np.median(np.delete(f_i, k)):.3f}, |relevance| "
      f"{np.median(np.abs(np.delete(h_i, k))):.3f}")

# %% [markdown]
# ## 4. The gnostic intervals (Chapter 11)

# %%
def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


g = intervals(D)
print(f"centre Z0              {g['Z0']:.3f}")
print(f"tolerance interval     {show(g['Z0L'], g['Z0U'])}  "
      f"width {g['Z0U'] - g['Z0L']:.3f}")
print(f"typical data interval  {show(g['ZL'], g['ZU'])}  "
      f"width {g['ZU'] - g['ZL']:.3f}")
print(f"sample bounds          {show(g['LSB'], g['USB'])}")

# %% [markdown]
# ## 5. Reading 3 as 5.88, the value used in Cavendish's own analysis
# The data collection keeps this version in a second column.

# %%
D_588 = data["density2"].values
m2, _, ci2, _ = statistics(D_588)
g2 = intervals(D_588)
print(f"mean {m:.3f} -> {m2:.3f}   confidence interval "
      f"{show(*ci)} -> {show(*ci2)}")
print(f"Z0   {g['Z0']:.3f} -> {g2['Z0']:.3f}   tolerance interval  "
      f"{show(g['Z0L'], g['Z0U'])} -> {show(g2['Z0L'], g2['Z0U'])}")

# %% [markdown]
# ## 6. A simulated fault: one reading typed with a slipped decimal point

# %%
D_bad = D.copy()
D_bad[10] = D[10] * 10                 # reading 11: 5.57 typed as 55.7
m3, _, ci3, pi3 = statistics(D_bad)
print(f"statistics: mean {m3:.3f}  confidence interval {show(*ci3)}  "
      f"range for a reading {show(*pi3)}")
egdf_bad, homog_bad, f_bad, h_bad = gnostic_look(D_bad)
flagged = np.where(f_bad < 0.1)[0]
print(f"gnostic: homogeneous {homog_bad}; fidelity below 0.1 for "
      f"reading(s) {flagged + 1}: {D_bad[flagged]}")
print(f"relevance of the flagged reading(s): {h_bad[flagged].round(3)}")
g3 = intervals(np.delete(D_bad, flagged))
print(f"intervals of the other {len(D) - len(flagged)} readings: Z0 "
      f"{g3['Z0']:.3f}  tolerance {show(g3['Z0L'], g3['Z0U'])}  "
      f"typical {show(g3['ZL'], g3['ZU'])}")

# %% [markdown]
# ## 7. The three versions side by side

# %%
print(f"{'data':22s} {'mean':>6s}  {'95% CI':16s} {'Z0':>6s}  "
      f"{'tolerance':16s} typical")
for name, mm, c, gg in (("as published", m, ci, g),
                        ("reading 3 as 5.88", m2, ci2, g2),
                        ("with the fault", m3, ci3, g3)):
    print(f"{name:22s} {mm:6.3f}  {show(*c):16s} {gg['Z0']:6.3f}  "
          f"{show(gg['Z0L'], gg['Z0U']):16s} {show(gg['ZL'], gg['ZU'])}")
print("modern value of the density, for context: 5.517")
