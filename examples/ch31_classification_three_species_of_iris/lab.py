# %% [markdown]
# # Chapter 31. Classification: three species of iris
# Fisher's iris flowers (150 flowers, 4 measurements, 3 species),
# classified with logistic regression and with the gnostic
# multiclass classifier.

# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from machinegnostics.models import MulticlassClassifier
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://archive.ics.uci.edu/ml/"
       "machine-learning-databases/iris/iris.data")
columns = ["sepal length", "sepal width", "petal length",
           "petal width", "species"]
data = pd.read_csv(URL, header=None, names=columns).dropna()
features = columns[:4]
X = data[features].values                     # centimetres
species, y = np.unique(data["species"], return_inverse=True)
print(len(y), "flowers,", X.shape[1], "measurements,",
      len(species), "species")

# %% [markdown]
# ## 2. Look at each measurement through the gnostic lens
# The gnostic centre z0 beside the mean, the scale S, and the
# homogeneity test, first at the automatic scale and then at a
# fixed scale S = 0.5, which shows groups (Chapter 10).

# %%
def gnostic_look(z, S="auto"):
    """Fit an EGDF to one column; return it, z0, S, homogeneity
    and the number of peaks of the density."""
    egdf = EGDF(S=S, verbose=False, flush=False)   # keeps fi
    egdf.fit(z)
    test = DataHomogeneity(gdf=egdf, verbose=False)
    test.fit(plot=False)
    r = test.results()
    return (egdf, egdf.results()["z0"], egdf.params["S_global"],
            r["is_homogeneous"], r["num_maxima"])


print(f"{'measurement':13s} {'mean':>6s} {'z0':>6s} {'S':>6s} "
      f"homogeneous  peaks at S=0.5")
for k, name in enumerate(features):
    _, z0, S, homog, _ = gnostic_look(X[:, k])
    peaks = gnostic_look(X[:, k], S=0.5)[4]
    print(f"{name:13s} {X[:, k].mean():6.2f} {z0:6.2f} {S:6.3f} "
          f"{str(homog):12s} {peaks}")

# %% [markdown]
# ## 3. The distribution functions of petal length
# The global EGDF at its automatic scale, and the local ELDF at the
# fixed scale S = 0.5, which follows the groups (Chapter 9).

# %%
def peaks(gdf):
    """Positions of the maxima of a fitted density, in cm."""
    x, p = gdf.di_points_n, np.asarray(gdf.results()["pdf_points"])
    top = (p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])
    return np.round(x[1:-1][top], 2)


petal = X[:, 2]
egdf_p = EGDF(verbose=False, flush=False)
egdf_p.fit(petal)
eldf_p = ELDF(S=0.5, verbose=False, flush=False)
eldf_p.fit(petal)
print("petal length, EGDF density peaks:", peaks(egdf_p))
print("petal length, ELDF density peaks:", peaks(eldf_p))

# %% [markdown]
# ## 4. Within each species: homogeneity and interval analysis

# %%
def fidelity(egdf, z):
    """Estimating fidelity f_i of each reading, in reading order."""
    f_i = np.empty(len(z))
    f_i[np.argsort(z)] = egdf.fi.mean(axis=0)
    return f_i


def relevance(egdf, z):
    """Estimating relevance h_i of each reading: its side and pull."""
    h_i = np.empty(len(z))
    h_i[np.argsort(z)] = egdf.hi.mean(axis=1)
    return h_i


for s, name in enumerate(species):
    tests = [gnostic_look(X[y == s, k])[3] for k in range(4)]
    print(f"{name:16s} homogeneous: {tests}")

def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


def span(r, lo, hi):
    return f"[{r[lo]:.2f}, {r[hi]:.2f}]"


print("petal length  centre  tolerance     typical       sample bounds")
for s, name in enumerate(species):
    r = intervals(X[y == s, 2])
    print(f"{name[5:]:12s} {r['Z0']:6.2f}  {span(r, 'Z0L', 'Z0U')}  "
          f"{span(r, 'ZL', 'ZU')}  {span(r, 'LSB', 'USB')}")

z = X[y == 2, 0]                              # virginica sepal length
egdf = gnostic_look(z)[0]
f_i, h_i = fidelity(egdf, z), relevance(egdf, z)
k = np.argmin(f_i)
print(f"virginica sepal length: lowest fidelity {f_i[k]:.3f} for "
      f"flower {np.where(y == 2)[0][k] + 1} ({z[k]} cm)")
print(f"its relevance {h_i[k]:+.3f}")

# %% [markdown]
# ## 5. A simulated fault: two flowers measured in millimetres
# In each training set, the petal length and width of the first two
# versicolor flowers are entered in mm instead of cm.

# %%
def add_fault(X_train, y_train):
    X_bad = X_train.copy()
    rows = np.where(y_train == 1)[0][:2]      # two versicolor flowers
    X_bad[rows, 2:4] *= 10                    # cm entered as mm
    return X_bad


X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.5, stratify=y, random_state=0)
z = add_fault(X_tr, y_tr)[y_tr == 1, 2]       # versicolor petal length
egdf, z0, S, homog, _ = gnostic_look(z)
f_i = fidelity(egdf, z)
print(f"versicolor petal length with fault: mean {z.mean():.2f}  "
      f"z0 {z0:.2f}  homogeneous {homog}")
print(f"two lowest fidelities {np.sort(f_i)[:2].round(3)}, "
      f"median {np.median(f_i):.3f}")
low = f_i < 0.1                               # the flagged flowers
print(f"relevance of the flagged flowers "
      f"{relevance(egdf, z)[low].round(3)}")
r = intervals(z[~low])                        # the other flowers
member = (z[low] >= r["LSB"]) & (z[low] <= r["USB"])
print(f"other versicolor {r['Z0']:6.2f}  {span(r, 'Z0L', 'Z0U')}  "
      f"{span(r, 'ZL', 'ZU')}  {span(r, 'LSB', 'USB')}")
print(f"flagged {z[low]} members of the other versicolor: {member}")

# %% [markdown]
# ## 6. Gnostic screening: set aside readings with low fidelity
# Within each species, every measurement of every training flower
# gets its fidelity f_i. A flower with f_i below 0.1 in any
# measurement is set aside before training.

# %%
def screen(X_train, y_train, threshold=0.1):
    """Return True for each training flower to keep."""
    keep = np.ones(len(y_train), dtype=bool)
    for s in range(len(species)):
        rows = np.where(y_train == s)[0]
        for k in range(X_train.shape[1]):
            z = X_train[rows, k]
            f_i = fidelity(gnostic_look(z)[0], z)
            keep[rows[f_i < threshold]] = False
    return keep


X_bad = add_fault(X_tr, y_tr)                 # the split of step 5
keep = screen(X_bad, y_tr)
faulty = np.where(y_tr == 1)[0][:2]
print(f"set aside {np.sum(~keep)} of {len(y_tr)} training flowers; "
      f"both faulty flowers among them: {not keep[faulty].any()}")

# %% [markdown]
# ## 7. Classify: ten random splits into training and test halves
# Four workflows: logistic regression as it is; gnostic screening
# followed by the same logistic regression; and, with the same
# degree-2 score, logistic regression and the gnostic classifier.

# %%
def accuracy(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    return np.mean(np.ravel(model.predict(X_test)) == y_test)


def logistic():
    return LogisticRegression(max_iter=5000)


def square(X):                                # degree-2 features
    return PolynomialFeatures(2).fit_transform(X)


scores = {"clean": [], "fault": []}
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=seed)
    for case, X_train in (("clean", X_tr),
                          ("fault", add_fault(X_tr, y_tr))):
        keep = screen(X_train, y_tr)
        scores[case].append([
            accuracy(logistic(), X_train, y_tr, X_te, y_te),
            accuracy(logistic(), X_train[keep], y_tr[keep], X_te, y_te),
            accuracy(logistic(), square(X_train), y_tr,
                     square(X_te), y_te),
            accuracy(MulticlassClassifier(degree=2),
                     X_train, y_tr, X_te, y_te)])

print("mean test accuracy over 10 splits")
print(f"{'':27s}{'logistic':>9s}{'screened':>9s}"
      f"{'logist.2':>9s}{'gnostic2':>9s}")
for case, label in (("clean", "Part A, data as published"),
                    ("fault", "Part B, two flowers in mm")):
    row = np.mean(scores[case], axis=0)
    print(f"{label:27s}" + "".join(f"{v:9.3f}" for v in row))

# %% [markdown]
# ## 8. Decision regions on the two petal measurements
# For a picture, the three workflows are trained on petal length and
# petal width only, on the split of step 5, as published and with the
# fault. Every point of a grid is classified; the regions show where
# each model draws the borders between the species.

# %%
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.5, stratify=y, random_state=0)
P_tr, P_te = X_tr[:, 2:4], X_te[:, 2:4]
gl, gw = np.meshgrid(np.linspace(0.5, 7.5, 200),
                     np.linspace(-0.2, 2.9, 200))
grid = np.c_[gl.ravel(), gw.ravel()]
regions = {}
print("petal length and width only: test accuracy, split 0")
print(f"{'':16s}{'logistic':>9s}{'screened':>9s}{'gnostic2':>9s}")
for case, P_train in (("clean", P_tr),
                      ("fault", add_fault(X_tr, y_tr)[:, 2:4])):
    keep = screen(add_fault(X_tr, y_tr) if case == "fault" else X_tr,
                  y_tr)
    models = {"logistic": (logistic(), P_train, y_tr),
              "screened": (logistic(), P_train[keep], y_tr[keep]),
              "gnostic2": (MulticlassClassifier(degree=2), P_train,
                           y_tr)}
    row = []
    for name, (model, A, b) in models.items():
        row.append(accuracy(model, A, b, P_te, y_te))
        regions[case, name] = np.ravel(model.predict(grid)).reshape(
            gl.shape)
    print(f"{case:16s}" + "".join(f"{v:9.3f}" for v in row))
