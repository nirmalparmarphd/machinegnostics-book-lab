# %% [markdown]
# # Chapter 28. Clustering: three varieties of wheat
# Seven measurements of 210 wheat kernels from X-ray images, grouped
# with k-means and with the gnostic tools, without using the labels.

# %%
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from machinegnostics.models import (KMeansClustering,
                                   GnosticLocalClustering)
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://archive.ics.uci.edu/ml/"
       "machine-learning-databases/00236/seeds_dataset.txt")
features = ["area", "perimeter", "compactness", "length", "width",
            "asymmetry", "groove"]
data = pd.read_csv(URL, sep=r"\s+", header=None,
                   names=features + ["variety"])
X = data[features].values
variety = data["variety"].values      # used only to score the groups
print(len(X), "kernels,", X.shape[1], "measurements,",
      len(np.unique(variety)), "varieties")

# %% [markdown]
# ## 2. Look at each measurement through the gnostic lens

# %%
def gnostic_look(z):
    """Fit an EGDF to one column; return it, z0, S and homogeneity."""
    egdf = EGDF(verbose=False, flush=False)   # flush=False keeps fi
    egdf.fit(z)
    homog = DataHomogeneity(gdf=egdf, verbose=False).fit(plot=False)
    return egdf, egdf.results()["z0"], egdf.params["S_global"], homog


print(f"{'measurement':12s} {'mean':>7s} {'z0':>7s} {'S':>6s}  homog.")
for k, name in enumerate(features):
    _, z0, S, homog = gnostic_look(X[:, k])
    print(f"{name:12s} {X[:, k].mean():7.3f} {z0:7.3f} {S:6.3f}  "
          f"{homog}")

# %% [markdown]
# ## 3. How many groups? Kernel area at several scales
# The local ELDF and the gnostic local clustering of Chapter 16 look
# for groups at a chosen scale S.

# %%
area = X[:, 0]


def peaks(gdf):
    """Positions of the maxima of a fitted density."""
    x, p = gdf.di_points_n, np.asarray(gdf.results()["pdf_points"])
    top = (p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])
    return np.round(x[1:-1][top], 2)


egdf_a = EGDF(verbose=False, flush=False)
egdf_a.fit(area)
eldf_a = ELDF(S=0.3, verbose=False, flush=False)
eldf_a.fit(area)
print("area, EGDF density peaks:", peaks(egdf_a))
print("area, ELDF density peaks at S = 0.3:", peaks(eldf_a))

scan = GnosticLocalClustering(auto_S=False)   # S from 0.1 to 2.0
scan.fit(area)
pairs = [f"{s:.1f}:{int(n)}" for s, n in
         zip(scan.results["S"], scan.results["n_clusters"])]
print("scale S : number of groups  ", "  ".join(pairs[:7]))

# %% [markdown]
# ## 4. The groups of kernel area, and an interval analysis of each
# Gnostic local clustering at S = 0.3 splits the areas into groups;
# interval analysis (Chapter 10) then describes each group.

# %%
local = GnosticLocalClustering(start_S=0.3, end_S=0.3, auto_S=False)
local.fit(area)
group = np.asarray(local.predict(area)).ravel().astype(int)
print("boundaries", np.round(local.cluster_boundaries, 2),
      " group sizes", np.bincount(group),
      f" ARI of area alone {adjusted_rand_score(variety, group):.3f}")


def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


def span(r, lo, hi):
    return f"[{r[lo]:.2f}, {r[hi]:.2f}]"


print("group  centre  tolerance       typical         sample bounds")
for g in np.unique(group):
    r = intervals(area[group == g])
    print(f"{g:5d} {r['Z0']:7.2f}  {span(r, 'Z0L', 'Z0U')}  "
          f"{span(r, 'ZL', 'ZU')}  {span(r, 'LSB', 'USB')}")
largest = r["USB"]                    # upper bound of the last group

# %% [markdown]
# ## 5. A simulated fault: six kernels scanned at double magnification
# Lengths double and areas quadruple; the shape ratios (compactness,
# asymmetry) do not change.

# %%
MAGNIFY = np.array([4, 2, 1, 2, 2, 1, 2])


def add_fault(X, seed):
    """Copy of X with six random kernels magnified; and their rows."""
    rows = np.random.default_rng(seed).choice(len(X), 6, replace=False)
    X_bad = X.copy()
    X_bad[rows] *= MAGNIFY
    return X_bad, rows


def fidelity(z):
    """Estimating fidelity f_i of each reading, in reading order."""
    egdf = gnostic_look(z)[0]
    f_i = np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)
    return f_i


X_bad, rows = add_fault(X, seed=0)
z = X_bad[:, 0]
_, z0, _, homog = gnostic_look(z)
f_i = fidelity(z)
print(f"area with fault: mean {z.mean():.2f}  z0 {z0:.2f}  "
      f"homogeneous {homog}")
print(f"fidelity of the six faulty kernels: {np.round(f_i[rows], 3)}; "
      f"median of the others {np.median(np.delete(f_i, rows)):.3f}")
low = f_i < 0.1
print(f"flagged areas {np.round(z[low], 1)}; above the largest "
      f"sample bound {largest:.2f}: {np.all(z[low] > largest)}")

# %% [markdown]
# ## 6. Gnostic screening: set aside kernels with low fidelity

# %%
def screen(X, threshold=0.1):
    """True for each kernel whose fidelity is at least the threshold
    in every measurement."""
    keep = np.ones(len(X), dtype=bool)
    for k in range(X.shape[1]):
        keep &= fidelity(X[:, k]) >= threshold
    return keep


keep = screen(X_bad)
print(f"set aside {np.sum(~keep)} of {len(X)} kernels; "
      f"all six faulty among them: {not keep[rows].any()}")

# %% [markdown]
# ## 7. Group the kernels into three clusters
# Each method is fitted on the kept kernels (standardised); every
# kernel is then assigned to its nearest centre. The groups are
# scored against the varieties with the adjusted Rand index (ARI).

# %%
def kmeans(X, keep):
    scale = StandardScaler().fit(X[keep])
    model = KMeans(n_clusters=3, n_init=10, random_state=0)
    model.fit(scale.transform(X[keep]))
    return model.predict(scale.transform(X))


def gnostic_kmeans(X, keep):
    """Gnostic k-means, ten random starts, keep the tightest."""
    Z = StandardScaler().fit(X[keep]).transform(X)
    best = None
    for start in range(10):
        np.random.seed(start)
        model = KMeansClustering(n_clusters=3)
        model.fit(Z[keep])
        centres = np.asarray(model.centroids)
        d = np.linalg.norm(Z[:, None] - centres[None], axis=2)
        spread = np.sum(np.min(d[keep], axis=1) ** 2)
        if best is None or spread < best[0]:
            best = (spread, np.argmin(d, axis=1))
    return best[1]


def score(X):
    every, kept = np.ones(len(X), dtype=bool), screen(X)
    return [adjusted_rand_score(variety, kmeans(X, every)),
            adjusted_rand_score(variety, kmeans(X, kept)),
            adjusted_rand_score(variety, gnostic_kmeans(X, every))]


clean = score(X)
faulty = np.mean([score(add_fault(X, seed)[0]) for seed in range(10)],
                 axis=0)
print(f"{'ARI':28s}{'k-means':>9s}{'screened':>9s}{'gnostic':>9s}")
for label, row in (("Part A, data as published", clean),
                   ("Part B, six kernels magnified", faulty)):
    print(f"{label:28s}" + "".join(f"{v:9.3f}" for v in row))
