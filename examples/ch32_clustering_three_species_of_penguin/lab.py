# %% [markdown]
# # Chapter 32. Clustering: three species of penguin
# Size measurements of 342 adult penguins near Palmer Station,
# Antarctica, grouped with k-means and with the gnostic k-means.

# %%
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from machinegnostics.models import KMeansClustering
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://vincentarelbundock.github.io/Rdatasets/"
       "csv/palmerpenguins/penguins.csv")
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm",
            "body_mass_g"]
data = pd.read_csv(URL).dropna(subset=features)   # two birds unmeasured
X_all = data[features].values.astype(float)
species = data["species"].values      # used only to score the groups
sex = data["sex"].values
names = ["Adelie", "Chinstrap", "Gentoo"]
print(len(X_all), "penguins,", X_all.shape[1], "measurements,",
      {n: int(np.sum(species == n)) for n in names})

# %% [markdown]
# ## 2. Look at each measurement through the gnostic lens
# The gnostic centre z0 beside the mean, the scale S and the
# homogeneity test at the automatic scale (Chapter 10), then the peaks
# of the local ELDF at the fixed scale S = 0.5, which shows groups.

# %%
def gnostic_look(z):
    """Fit an EGDF to one column; return it, z0, S, homogeneity
    and the number of peaks of the density."""
    egdf = EGDF(verbose=False, flush=False)       # flush=False keeps fi
    egdf.fit(z)
    test = DataHomogeneity(gdf=egdf, verbose=False)
    test.fit(plot=False)
    r = test.results()
    return (egdf, egdf.results()["z0"], egdf.params["S_global"],
            r["is_homogeneous"], r["num_maxima"])


def peaks(gdf):
    """Positions of the maxima of a fitted density."""
    x, p = gdf.di_points_n, np.asarray(gdf.results()["pdf_points"])
    top = (p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])
    return np.round(x[1:-1][top], 1)


def local_peaks(z, S=0.5):
    eldf = ELDF(S=S, verbose=False, flush=False)
    eldf.fit(z)
    return peaks(eldf)


print(f"{'measurement':18s} {'mean':>7s} {'z0':>7s} {'S':>6s}  "
      f"homogeneous  ELDF peaks at S=0.5")
for k, name in enumerate(features):
    _, z0, S, homog, _ = gnostic_look(X_all[:, k])
    print(f"{name:18s} {X_all[:, k].mean():7.1f} {z0:7.1f} {S:6.3f}  "
          f"{str(homog):12s} {local_peaks(X_all[:, k])}")

# %% [markdown]
# ## 3. The distribution functions of flipper length
# The global EGDF describes the whole sample with one scale; the local
# ELDF at S = 0.5 follows its detail (Chapter 9).

# %%
flipper = X_all[:, 2]
egdf_f = EGDF(verbose=False, flush=False)
egdf_f.fit(flipper)
eldf_f = ELDF(S=0.5, verbose=False, flush=False)
eldf_f.fit(flipper)
print("flipper length, EGDF density peaks:", peaks(egdf_f))
print("flipper length, ELDF density peaks:", peaks(eldf_f))

# %% [markdown]
# ## 4. Within each species: interval analysis, and body mass by sex
# Interval analysis (Chapter 11) describes each species; the gnostic
# centre of body mass is compared for females and males.

# %%
def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


def span(r, lo, hi):
    return f"[{r[lo]:.1f}, {r[hi]:.1f}]"


print("flipper length  centre  tolerance       typical         "
      "sample bounds")
for name in names:
    r = intervals(flipper[species == name])
    print(f"{name:13s} {r['Z0']:7.1f}  {span(r, 'Z0L', 'Z0U')}  "
          f"{span(r, 'ZL', 'ZU')}  {span(r, 'LSB', 'USB')}")

print("body mass, gnostic centre z0 (g)   female    male   gap")
for name in names:
    z0 = [gnostic_look(X_all[(species == name) & (sex == s), 3])[1]
          for s in ("female", "male")]
    print(f"{name:33s} {z0[0]:7.0f} {z0[1]:7.0f} {z0[1] - z0[0]:5.0f}")

# %% [markdown]
# ## 5. The three measurements used for clustering, and a simulated
# fault: ten values typed with a slipped decimal point

# %%
X = X_all[:, :3]          # bill length, bill depth, flipper length


def add_fault(X, seed):
    """Copy of X with ten values multiplied by ten; and their cells."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), 10, replace=False)
    cols = rng.integers(X.shape[1], size=10)
    X_bad = X.copy()
    X_bad[rows, cols] *= 10
    return X_bad, rows, cols


def fidelity(z):
    """Estimating fidelity f_i and relevance h_i of each reading,
    in reading order: how well it agrees, and on which side."""
    egdf = gnostic_look(z)[0]
    f_i, h_i = np.empty(len(z)), np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)
    h_i[np.argsort(z)] = egdf.hi.mean(axis=1)
    return f_i, h_i


X_bad, rows, cols = add_fault(X, seed=0)
FH = [fidelity(X_bad[:, k]) for k in range(3)]
F = np.column_stack([f for f, h in FH])
H = np.column_stack([h for f, h in FH])
bad = np.zeros_like(F, dtype=bool)
bad[rows, cols] = True
for k in range(3):
    _, z0, _, homog, _ = gnostic_look(X_bad[:, k])
    print(f"{features[k]:18s} with fault: mean {X_bad[:, k].mean():6.1f}"
          f"  z0 {z0:6.1f}  homogeneous {homog}")
print(f"fidelity of the ten faulty values: max {F[bad].max():.3f}; "
      f"median of the other values {np.median(F[~bad]):.3f}")
print(f"relevance of the ten faulty values: min {H[bad].min():+.3f}")
print(f"values with fidelity below 0.1: {np.sum(F < 0.1)}, "
      f"all of them faulty: {np.all(bad[F < 0.1])}")

# %% [markdown]
# ## 6. Group the penguins into three clusters
# Both methods work on the standardised measurements and keep the best
# of ten random starts. The groups are scored against the species with
# the adjusted Rand index (ARI): 1 is a perfect match, 0 is chance.

# %%
def kmeans(Z):
    return KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(Z)


def gnostic_kmeans(Z):
    """Gnostic k-means, ten random starts; keep the start whose
    penguins lie closest to their centres (median distance)."""
    best = None
    for start in range(10):
        np.random.seed(start)
        model = KMeansClustering(n_clusters=3, tolerance=1e-4,
                                 max_iter=500)
        model.fit(Z)
        d = np.linalg.norm(Z[:, None] - np.asarray(model.centroids)[None],
                           axis=2)
        spread = np.median(np.min(d, axis=1))
        if best is None or spread < best[0]:
            best = (spread, np.argmin(d, axis=1))
    return best[1]


def score(X):
    Z = StandardScaler().fit_transform(X)
    return [adjusted_rand_score(species, kmeans(Z)),
            adjusted_rand_score(species, gnostic_kmeans(Z))]


clean = score(X)
faulty = np.array([score(add_fault(X, seed)[0]) for seed in range(10)])
print(f"{'ARI':34s}{'k-means':>9s}{'gnostic':>9s}")
print(f"{'Part A, data as published':34s}"
      + "".join(f"{v:9.3f}" for v in clean))
print(f"{'Part B, ten values x10 (mean of 10)':34s}"
      + "".join(f"{v:9.3f}" for v in faulty.mean(axis=0)))
print(f"{'       lowest of the 10 runs':34s}"
      + "".join(f"{v:9.3f}" for v in faulty.min(axis=0)))

# %% [markdown]
# ## 7. The groups in a picture: as published, and one run of the fault
# The cluster of each bird from both methods, on the data as published
# and on the first faulty copy (seed 0), with the size of each cluster.

# %%
Z_clean = StandardScaler().fit_transform(X)
X_bad0, rows0, cols0 = add_fault(X, 0)
Z_bad = StandardScaler().fit_transform(X_bad0)
groups = {("published", "k-means"): kmeans(Z_clean),
          ("published", "gnostic"): gnostic_kmeans(Z_clean),
          ("fault", "k-means"): kmeans(Z_bad),
          ("fault", "gnostic"): gnostic_kmeans(Z_bad)}
for (data_, method), g in groups.items():
    sizes = sorted(np.bincount(g, minlength=3).tolist(), reverse=True)
    print(f"{data_:9s} {method:8s} cluster sizes {sizes}  "
          f"ARI {adjusted_rand_score(species, g):.3f}")
