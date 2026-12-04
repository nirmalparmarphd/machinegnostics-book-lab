import numpy as np
from sklearn.cluster import KMeans
from machinegnostics.models import (KMeansClustering,
                                   GnosticLocalClustering)

# Part A: three groups of 25 readings, plus five scattered far readings
rng = np.random.default_rng(0)
centres = np.array([[0, 0], [5, 0], [2.5, 4]])
X = np.vstack([rng.normal(c, 0.6, (25, 2)) for c in centres])
far = np.array([[-5, -3], [10, -3], [2.5, 10], [-4, 4], [9, 4]])
X = np.vstack([X, far])


def centre_error(found):
    """Mean distance from each true centre to the nearest found one."""
    return np.mean([np.min(np.linalg.norm(found - c, axis=1))
                    for c in centres])


std = KMeans(n_clusters=3, n_init=10, random_state=0)
std.fit(X)

best = None                       # ten random starts, keep the tightest
for start in range(10):
    np.random.seed(start)
    km = KMeansClustering(n_clusters=3)
    km.fit(X)
    found = np.asarray(km.centroids)
    d = np.linalg.norm(X[:, None] - found[None], axis=2)
    inertia = np.sum(np.min(d, axis=1) ** 2)
    if best is None or inertia < best[0]:
        best = (inertia, found)

print("k-means centre error  standard:",
      round(centre_error(std.cluster_centers_), 3),
      " gnostic:", round(centre_error(best[1]), 3))

# Part B: one variable, three groups near 4, 8 and 13; number not given
z = np.concatenate([rng.normal(4, 0.4, 40), rng.normal(8, 0.5, 40),
                    rng.normal(13, 0.5, 40)])
scan = GnosticLocalClustering(auto_S=False)   # S from 0.1 to 2.0
scan.fit(z)
pairs = [f"{s:.1f}:{int(n)}" for s, n in
         zip(scan.results["S"], scan.results["n_clusters"])]
print("scale S : number of groups")
print("  ".join(pairs[:10]))
print("  ".join(pairs[10:]))

local = GnosticLocalClustering(start_S=0.6, end_S=0.6, auto_S=False)
local.fit(z)
labels = np.asarray(local.predict(z)).ravel().astype(int)
print("at S = 0.6:  boundaries", np.round(local.cluster_boundaries, 2))
print("             sizes", np.bincount(labels),
      " centres", np.round(np.ravel(local.centroids), 2))
