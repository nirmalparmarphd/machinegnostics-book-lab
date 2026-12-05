# %% [markdown]
# # Chapter 27. Uncertainty in a pulsating heat pipe
# Thermal resistance of a closed-loop pulsating heat pipe at five heat
# inputs and four inclination angles: a gnostic analysis of each group
# of readings, set beside the classical analysis.

# %%
import numpy as np
import pandas as pd
from scipy import stats
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source
# Water as the working fluid, the heat pipe tilted only in one plane
# (beta = 0), and readings with the evaporator at 350-352 K, so that
# every group is compared at the same temperature.

# %%
URL = ("https://raw.githubusercontent.com/nirmalparmarphd/"
       "machinegnostics-clphp/main/src/database.csv")
columns = ["Q[W]", "alpha", "beta", "Te_mean[K]", "T_pulse[K]",
           "TR[K/W]"]
data = pd.read_csv(URL)
print(len(data), "rows logged")
data = data[(data["WF"] == "DI water") & (data["beta"] == 0)]
data = data[columns].drop_duplicates()         # one row per reading
data = data[data["Te_mean[K]"].between(350, 352)]
groups = data.groupby(["alpha", "Q[W]"])["TR[K/W]"]
print(len(data), "readings in the window; readings per group:")
print(groups.size().unstack())

# %% [markdown]
# ## 2. Look at each group through the gnostic lens

# %%
def gnostic_look(z):
    """Fit an EGDF; return it, z0, S, homogeneity and fidelity f_i."""
    egdf = EGDF(verbose=False, flush=False)   # flush=False keeps fi
    egdf.fit(z)
    homog = DataHomogeneity(gdf=egdf, verbose=False).fit(plot=False)
    f_i = np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)
    z0, S = egdf.results()["z0"], egdf.params["S_global"]
    return egdf, z0, S, homog, f_i


print("alpha   Q    n   mean     z0      S  homogeneous  lowest f_i")
for (alpha, q), z in groups:
    _, z0, S, homog, f_i = gnostic_look(z.values)
    print(f"{alpha:5d} {q:4d} {len(z):4d}  {z.mean():.3f}  {z0:.3f}  "
          f"{S:5.2f}  {str(homog):11s}  {f_i.min():.3f}")

# %% [markdown]
# ## 3. The distribution functions of the widest group

# %%
z = groups.get_group((60, 60)).values           # 60 degrees, 60 W
egdf_w, z0, S, _, _ = gnostic_look(z)
eldf_w = ELDF(verbose=False, flush=False)
eldf_w.fit(z)
print(f"60 deg, 60 W: mean {z.mean():.3f}  median {np.median(z):.3f}")
print(f"  EGDF Z0 {z0:.3f} S {S:.2f};  ELDF Z0 "
      f"{eldf_w.results()['z0']:.3f} S {eldf_w.params['S_local']:.2f}")

# %% [markdown]
# ## 4. Interval analysis of every group, beside the classical analysis
# Classical: the 95% confidence interval of the mean, t s / sqrt(n),
# and the spread of the readings, t s. Gnostic: the tolerance interval
# of the centre and the typical data interval of the readings.

# %%
rows = []
for (alpha, q), z in groups:
    z = z.values
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    r = ia.results()
    t = stats.t.ppf(0.975, len(z) - 1)
    s = z.std(ddof=1)
    rows.append(dict(alpha=alpha, Q=q, n=len(z), mean=z.mean(),
                     ci=t * s / np.sqrt(len(z)), spread=t * s,
                     **{k: r[k] for k in ("Z0", "Z0L", "Z0U", "ZL",
                                          "ZU", "LSB", "USB")}))
table = pd.DataFrame(rows)
print("alpha   Q   mean  +/-CI     Z0   tolerance      typical")
for _, g in table.iterrows():
    print(f"{g.alpha:5.0f} {g.Q:4.0f}  {g['mean']:.3f} {g.ci:.3f}  "
          f"{g.Z0:.3f}  [{g.Z0L:.3f}, {g.Z0U:.3f}]  "
          f"[{g.ZL:.3f}, {g.ZU:.3f}]")

# %% [markdown]
# ## 5. Like with like: widths and the shape of the spread

# %%
tol_w = table.Z0U - table.Z0L
typ_w = table.ZU - table.ZL
lower_arm = table.Z0 - table.ZL
upper_arm = table.ZU - table.Z0
print(f"centre: 95% CI width {2 * table.ci.min():.3f}-"
      f"{2 * table.ci.max():.3f}, tolerance width "
      f"{tol_w.min():.4f}-{tol_w.max():.4f} K/W")
print(f"spread: typical width / (2 t s) from "
      f"{(typ_w / (2 * table.spread)).min():.2f} to "
      f"{(typ_w / (2 * table.spread)).max():.2f}, median "
      f"{(typ_w / (2 * table.spread)).median():.2f}")
print(f"lower arm longer in {(lower_arm > upper_arm).sum()} of "
      f"{len(table)} groups")
gap = (table["mean"] - table.Z0).abs()
k = gap.idxmax()
print(f"largest gap between mean and Z0: {gap[k]:.3f} K/W at "
      f"{table.alpha[k]:.0f} deg, {table.Q[k]:.0f} W")

# %% [markdown]
# ## 6. The decision: which angle gives the lowest resistance?

# %%
print("   Q   lowest by mean   lowest by Z0")
for q, g in table.groupby("Q"):
    by_mean = g.alpha[g["mean"].idxmin()]
    by_z0 = g.alpha[g.Z0.idxmin()]
    print(f"{q:4.0f}   {by_mean:5.0f} deg        {by_z0:5.0f} deg")
