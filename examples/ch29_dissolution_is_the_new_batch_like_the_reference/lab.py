# %% [markdown]
# # Chapter 29. Dissolution: is the new batch like the reference?
# Six batches of tablets, twelve tablets each, tested for how much drug
# they release over three hours. Is each new batch like the reference?
# The similarity factor f2 from means and from the gnostic centre Z0,
# on the data as published and with one simulated typing slip.

# %%
import os
import tempfile
import urllib.request
import numpy as np
from scipy import stats
import pyreadr                     # reads R data files (see step 1)
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source
# The data of Shah et al. (1998) are kept in the open-source R package
# disprofas, in R's own file format (.RData). The small Python package
# pyreadr reads that format without R. Install it once with
#     pip install pyreadr
# The file is downloaded from the package's public source.

# %%
URL = ("https://raw.githubusercontent.com/cran/disprofas/"
       "master/data/dip2.RData")
path = os.path.join(tempfile.gettempdir(), "dip2.RData")
urllib.request.urlretrieve(URL, path)
data = pyreadr.read_r(path)["dip2"]
TIMES = ["t.30", "t.60", "t.90", "t.180"]          # minutes
NAMES = {"b0": "reference", "b1": "test 1", "b2": "test 2",
         "b3": "test 3", "b4": "test 4", "b5": "test 5"}
batches = {NAMES[b]: g[TIMES].values.astype(float)
           for b, g in data.groupby("batch")}
tests = [b for b in batches if b != "reference"]
print(len(data), "tablets in", len(batches), "batches,",
      "% released at 30, 60, 90 and 180 minutes")

# %% [markdown]
# ## 2. The statistical lens: f2 from the mean profiles
# f2 = 50 log10(100 / sqrt(1 + mean squared gap between profiles));
# 100 for identical profiles, and 50 or more is read as similar.

# %%
def f2(ref, test):
    """Similarity factor of two profiles (one value per time)."""
    gap = np.mean((np.asarray(ref) - np.asarray(test)) ** 2)
    return 50 * np.log10(100 / np.sqrt(1 + gap))


def verdict(f):
    return "similar" if f >= 50 else "not similar"


means = {b: x.mean(axis=0) for b, x in batches.items()}
print("batch     mean % released (30, 60, 90, 180 min)   f2")
for b in tests:
    f = f2(means["reference"], means[b])
    print(f"{b:9s} {np.round(means[b], 1)!s:30s} {f:5.1f} {verdict(f)}")

# %% [markdown]
# ## 3. The gnostic lens: centre, homogeneity, f2 from Z0
# The EGDF centre Z0 of each batch at each time (Chapter 9) and the
# homogeneity test (Chapter 10); then the same f2 formula with the
# profile of Z0 in place of the profile of means.

# %%
def z0(z):
    egdf = EGDF(verbose=False)
    egdf.fit(z)
    return egdf.results()["z0"]


def homogeneous(z):
    egdf = EGDF(verbose=False, flush=False)
    egdf.fit(z)
    test = DataHomogeneity(gdf=egdf, verbose=False)
    test.fit(plot=False)
    return test.results()["is_homogeneous"]


centres = {b: np.array([z0(x[:, k]) for k in range(4)])
           for b, x in batches.items()}
print("batch     Z0 profile                     f2   homogeneous")
for b in tests:
    f = f2(centres["reference"], centres[b])
    hom = sum(homogeneous(batches[b][:, k]) for k in range(4))
    print(f"{b:9s} {np.round(centres[b], 1)!s:30s} {f:5.1f} "
          f"{hom} of 4 times")

# %% [markdown]
# ## 4. One typing slip (simulated)
# One reading of the reference, tablet 5 at 60 minutes, 53.6, typed
# with a slipped decimal point as 5.36. Does the verdict change?

# %%
slipped = batches["reference"].copy()
slipped[4, 1] = 5.36                    # simulated fault
ref_mean, ref_z0 = slipped.mean(axis=0), centres["reference"].copy()
ref_z0[1] = z0(slipped[:, 1])
def mark(before, after):
    return "*" if (before >= 50) != (after >= 50) else " "


print("batch     f2 from means         f2 from Z0")
print("          clean   with slip     clean   with slip")
for b in tests:
    a = f2(means["reference"], means[b])
    a2 = f2(ref_mean, means[b])
    g = f2(centres["reference"], centres[b])
    g2 = f2(ref_z0, centres[b])
    print(f"{b:9s} {a:5.1f}   {a2:5.1f} {mark(a, a2)}     "
          f"{g:5.1f}   {g2:5.1f} {mark(g, g2)}")
print("* the verdict changes")

egdf = EGDF(verbose=False, flush=False)
egdf.fit(slipped[:, 1])
order = np.argsort(slipped[:, 1])
f_i, h_i = np.empty(12), np.empty(12)
f_i[order], h_i[order] = egdf.fi.mean(axis=0), egdf.hi.mean(axis=1)
k = f_i.argmin()
print(f"lowest fidelity at 60 min: tablet {k + 1} ({slipped[k, 1]}), "
      f"f_i {f_i[k]:.3f}, h_i {h_i[k]:+.3f}")

# %% [markdown]
# ## 5. Every possible slip
# Each of the 288 readings in turn is typed with a slipped decimal
# point (divided by 10). A slip in the reference affects all five
# comparisons, a slip in a test batch only its own: 480 cases.

# %%
cases = []                              # (f2 shift: means, Z0; flips)
for src, x in batches.items():
    for i in range(12):
        for k in range(4):
            bad = x.copy()
            bad[i, k] /= 10
            m_bad, z_bad = bad.mean(axis=0), centres[src].copy()
            z_bad[k] = z0(bad[:, k])
            for b in (tests if src == "reference" else [src]):
                r = src == "reference"
                fm = f2(m_bad if r else means["reference"],
                        means[b] if r else m_bad)
                fz = f2(z_bad if r else centres["reference"],
                        centres[b] if r else z_bad)
                f0m = f2(means["reference"], means[b])
                f0z = f2(centres["reference"], centres[b])
                cases.append((fm - f0m, fz - f0z,
                               (fm >= 50) != (f0m >= 50),
                               (fz >= 50) != (f0z >= 50)))
cases = np.array(cases)
n = len(cases)
print(f"{n} slip cases")
print(f"verdict changes: f2 from means {int(cases[:, 2].sum())} "
      f"({cases[:, 2].mean():.0%}), f2 from Z0 "
      f"{int(cases[:, 3].sum())} ({cases[:, 3].mean():.0%})")
print(f"median shift of f2: means {np.median(abs(cases[:, 0])):.1f}, "
      f"Z0 {np.median(abs(cases[:, 1])):.1f}")
print(f"largest shift of f2: means {abs(cases[:, 0]).max():.1f}, "
      f"Z0 {abs(cases[:, 1]).max():.1f}")

# %% [markdown]
# ## 6. Do the batches agree at each time? (Chapter 11)
# Like with like: the 95% confidence interval of each mean beside
# the tolerance interval of each gnostic centre Z0. Two batches agree
# at a time when their intervals overlap.

# %%
def ci(z):
    """95% confidence interval of the mean."""
    h = stats.t.ppf(0.975, len(z) - 1) * z.std(ddof=1) / np.sqrt(len(z))
    return z.mean() - h, z.mean() + h


def apart(a, b):
    return max(a[0], b[0]) > min(a[1], b[1])


def intervals(z):
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


iv = {(b, k): intervals(x[:, k]) for b, x in batches.items()
      for k in range(4)}
tol = {key: (r["Z0L"], r["Z0U"]) for key, r in iv.items()}
print("gap of Z0 to the reference at 30, 60, 90 and 180 min")
print("C: 95% CIs of the means apart, T: tolerance intervals apart")
for b in tests:
    row = ""
    for k in range(4):
        c = apart(ci(batches[b][:, k]), ci(batches["reference"][:, k]))
        g = apart(tol[b, k], tol["reference", k])
        gap = iv[b, k]["Z0"] - iv["reference", k]["Z0"]
        row += f"{gap:+7.1f} {'C' if c else '-'}{'T' if g else '-'}"
    print(f"{b:9s}{row}")

# %% [markdown]
# ## 7. The slip at 60 minutes, through both intervals

# %%
r = intervals(slipped[:, 1])
c0, c1 = ci(batches["reference"][:, 1]), ci(slipped[:, 1])
print("reference at 60 min      as published     with the slip")
print(f"95% CI of the mean       [{c0[0]:.1f}, {c0[1]:.1f}]     "
      f"[{c1[0]:.1f}, {c1[1]:.1f}]")
t0 = tol["reference", 1]
print(f"tolerance interval of Z0 [{t0[0]:.1f}, {t0[1]:.1f}]     "
      f"[{r['Z0L']:.1f}, {r['Z0U']:.1f}]")
h0 = homogeneous(batches["reference"][:, 1])
print(f"homogeneous              {h0}             "
      f"{homogeneous(slipped[:, 1])}")

# %% [markdown]
# ## 8. Which tablets? Fidelity and relevance (Chapter 7)
# f_i and h_i of each tablet of test 1 at each time: a tablet with a
# low fidelity and the same sign of relevance at several times behaves
# differently from the rest of its batch.

# %%
x = batches["test 1"]
F, H = np.empty((12, 4)), np.empty((12, 4))
for k in range(4):
    egdf = EGDF(verbose=False, flush=False)
    egdf.fit(x[:, k])
    order = np.argsort(x[:, k])
    F[order, k] = egdf.fi.mean(axis=0)
    H[order, k] = egdf.hi.mean(axis=1)
print("tablet   f_i at 30, 60, 90, 180 min   h_i at the same times")
for i in range(12):
    print(f"{i + 1:4d}    " + " ".join(f"{v:.2f}" for v in F[i])
          + "       " + " ".join(f"{v:+.2f}" for v in H[i]))
fast = [i + 1 for i in range(12) if (H[i, :3] > 0.5).all()]
print("tablets with h_i above +0.5 at 30, 60 and 90 min:", fast)
