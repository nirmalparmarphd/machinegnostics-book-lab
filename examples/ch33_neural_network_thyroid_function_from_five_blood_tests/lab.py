# %% [markdown]
# # Chapter 33. Neural network: thyroid function from five blood tests
# 215 patients, five laboratory tests, three diagnoses. A gnostic
# analysis of the tests, a reference range for TSH, and a standard
# network beside a MAGNET network.

# %%
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)
from machinegnostics.magnet import (Sequential, Dense, ReLU, Sigmoid,
                                    Fi, MSE, InfidelityLoss, SGD,
                                    configure)

configure(device="cpu", seed=42, omp_threads=1, mkl_threads=1)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "thyroid-disease/new-thyroid.data")
tests = ["T3 resin", "T4", "T3", "TSH", "TSH change"]
data = pd.read_csv(URL, header=None, names=["diagnosis"] + tests)
X = data[tests].values
y = data["diagnosis"].values - 1        # 0 normal, 1 hyper, 2 hypo
names = ["normal", "hyper", "hypo"]
print(len(X), "patients;", dict(zip(names, np.bincount(y))))

# %% [markdown]
# ## 2. Look at each test through the gnostic lens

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


def relevance(egdf, z):
    """Estimating relevance h_i of each reading: its side and pull."""
    h_i = np.empty(len(z))
    h_i[np.argsort(z)] = egdf.hi.mean(axis=1)
    return h_i


print(f"{'test':11s} {'mean':>7s} {'z0':>7s} {'S':>6s}  homogeneous")
for k, name in enumerate(tests):
    _, z0, S, homog, _ = gnostic_look(X[:, k])
    print(f"{name:11s} {X[:, k].mean():7.2f} {z0:7.2f} {S:6.3f}  "
          f"{homog}")

# %% [markdown]
# ## 3. Within each diagnosis

# %%
for c, name in enumerate(names):
    homog = [gnostic_look(X[y == c, k])[3] for k in range(5)]
    print(f"{name:7s} homogeneous: {homog}")

# %% [markdown]
# ## 4. The distribution functions of TSH in the healthy group

# %%
tsh = X[y == 0, 3]                           # 150 healthy patients
egdf_t, z0, S, _, _ = gnostic_look(tsh)
eldf_t = ELDF(verbose=False, flush=False)
eldf_t.fit(tsh)
print(f"TSH, healthy: mean {tsh.mean():.2f}  EGDF Z0 {z0:.2f} "
      f"S {S:.3f};  ELDF Z0 {eldf_t.results()['z0']:.2f} "
      f"S {eldf_t.params['S_local']:.3f}")

# %% [markdown]
# ## 5. A reference range for TSH from the healthy group
# Statistics: mean +/- 2 standard deviations. Gnostics: the sample
# bounds of interval analysis (Chapter 10).

# %%
def statistical_range(z):
    return z.mean() - 2 * z.std(), z.mean() + 2 * z.std()


def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


def span(r, lo, hi):
    return f"[{r[lo]:.2f}, {r[hi]:.2f}]"


hypo = X[y == 2, 3]


def report(label, low, high):
    inside = np.sum((tsh >= low) & (tsh <= high))
    print(f"  {label:12s} [{low:5.2f}, {high:5.2f}]  healthy inside "
          f"{inside}/150, hypo above {np.sum(hypo > high)}/30")


ia_tsh = intervals(tsh)
print(f"TSH, healthy  centre {ia_tsh['Z0']:.2f}  tolerance "
      f"{span(ia_tsh, 'Z0L', 'Z0U')}  typical "
      f"{span(ia_tsh, 'ZL', 'ZU')}")
print("TSH reference range, data as published")
report("statistical", *statistical_range(tsh))
report("gnostic", ia_tsh["LSB"], ia_tsh["USB"])

# %% [markdown]
# ## 6. A simulated fault: four TSH results with a slipped decimal point

# %%
rows = np.random.default_rng(0).choice(150, 4, replace=False)
tsh_bad = tsh.copy()
tsh_bad[rows] *= 10
egdf_bad, _, _, homog, f_i = gnostic_look(tsh_bad)
flagged = f_i < 0.1
print(f"TSH with fault: homogeneous {homog}; flagged {flagged.sum()} "
      f"results, the four faulty among them: {flagged[rows].all()}")
print(f"relevance of the flagged results: "
      f"{relevance(egdf_bad, tsh_bad)[flagged].round(3)}")
print("TSH reference range, with the fault")
report("statistical", *statistical_range(tsh_bad))
ia_bad = intervals(tsh_bad[~flagged])
report("gnostic", ia_bad["LSB"], ia_bad["USB"])
print(f"  other results  centre {ia_bad['Z0']:.2f}  tolerance "
      f"{span(ia_bad, 'Z0L', 'Z0U')}  typical "
      f"{span(ia_bad, 'ZL', 'ZU')}")

# %% [markdown]
# ## 7. Diagnose with a standard network and a MAGNET network
# Ten random splits in halves. In each training half the TSH of four
# healthy patients is multiplied by ten. Each network is trained on
# the training half as it is, and after gnostic screening.

# %%
def screen(X_train, y_train, threshold=0.1):
    """True for each patient whose fidelity within the diagnosis is
    at least the threshold in every test."""
    keep = np.ones(len(y_train), dtype=bool)
    for c in range(3):
        rows = np.where(y_train == c)[0]
        for k in range(X_train.shape[1]):
            f_i = gnostic_look(X_train[rows, k])[4]
            keep[rows[f_i < threshold]] = False
    return keep


def network(kind, inputs=5):
    """The standard network of Chapter 25, or its MAGNET twin."""
    if kind == "standard":
        layers = [Dense(inputs, 8), ReLU(), Dense(8, 8), ReLU(),
                  Dense(8, 3), Sigmoid()]
        loss = MSE()
    else:
        layers = [Dense(inputs, 8), ReLU(), Dense(8, 8), Fi(),
                  Dense(8, 3), Fi()]
        loss = InfidelityLoss()
    model = Sequential(layers)
    model.compile(loss=loss, optimizer=SGD(lr=0.01))
    return model


def accuracy(kind, X_train, y_train, X_test, y_test):
    scale = StandardScaler().fit(X_train)
    model = network(kind)
    model.fit(scale.transform(X_train), np.eye(3)[y_train], epochs=1000)
    output = np.asarray(model.predict(scale.transform(X_test)))
    guess = np.argmax(output, axis=1)
    return np.mean(guess == y_test)


scores = []
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=seed)
    bad = X_tr.copy()
    bad[np.where(y_tr == 0)[0][:4], 3] *= 10   # four healthy patients
    keep = screen(bad, y_tr)
    scores.append([accuracy(kind, A, b, X_te, y_te)
                   for A, b in ((X_tr, y_tr), (bad, y_tr),
                                (bad[keep], y_tr[keep]))
                   for kind in ("standard", "magnet")])

mean = np.mean(scores, axis=0)
print("mean test accuracy over 10 splits   standard   MAGNET")
for i, label in enumerate(("Part A, data as published",
                           "Part B, four TSH x10",
                           "Part B, screened first")):
    print(f"  {label:32s} {mean[2 * i]:.3f}      {mean[2 * i + 1]:.3f}")

# %% [markdown]
# ## 8. How fast does each network learn?
# The two losses are on different scales (MSE from 0, infidelity from
# 1), so both networks are also measured with one yardstick: the mean
# squared error of their outputs on the training half. Data as
# published, the same ten splits, a check every 10 epochs.

# %%
def curves(kind, X_train, y_train, X_test, y_test, every=10):
    """Own loss per epoch; training MSE, training and test accuracy
    every `every` epochs."""
    scale = StandardScaler().fit(X_train)
    A, B = scale.transform(X_train), scale.transform(X_test)
    target = np.eye(3)[y_train]
    model, loss, checks = network(kind), [], []
    for _ in range(1000 // every):
        loss += list(model.fit(A, target, epochs=every)["loss"])
        p = np.asarray(model.predict(A))
        q = np.asarray(model.predict(B))
        checks.append([np.mean((p - target) ** 2),
                       np.mean(p.argmax(axis=1) == y_train),
                       np.mean(q.argmax(axis=1) == y_test)])
    return np.array(loss), np.array(checks)


runs = {"standard": [], "magnet": []}
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.5, stratify=y, random_state=seed)
    for kind in runs:
        runs[kind].append(curves(kind, X_tr, y_tr, X_te, y_te))
loss = {k: np.mean([r[0] for r in v], axis=0)
        for k, v in runs.items()}
checks = {k: np.mean([r[1] for r in v], axis=0)
          for k, v in runs.items()}

print("mean over 10 splits: own loss, then training MSE, training")
print("accuracy and test accuracy at the same epochs")
print("epoch   standard (MSE loss)          MAGNET (infidelity loss)")
for e in (10, 50, 100, 200, 500, 1000):
    row = ""
    for k in runs:
        mse, acc, test = checks[k][e // 10 - 1]
        row += f"   {loss[k][e - 1]:.3f} {mse:.3f} {acc:.3f} {test:.3f}"
    print(f"{e:5d}{row}")
for k in runs:
    first = 10 * (np.argmax(checks[k][:, 1] >= 0.9) + 1)
    print(f"{k}: training accuracy first reaches 0.9 at epoch {first}")

# %% [markdown]
# ## 9. Watch a network learn: decision regions on two tests
# For a picture, both networks are trained on two tests only, T4 and
# TSH, for all 215 patients. Every point of a grid of (T4, TSH) values
# is diagnosed after 10, 50, 200 and 1000 epochs: the regions show
# how the boundary between the diagnoses forms.

# %%
two = [tests.index("T4"), tests.index("TSH")]
scale2 = StandardScaler().fit(X[:, two])
A2, target = scale2.transform(X[:, two]), np.eye(3)[y]
g4 = np.linspace(X[:, two[0]].min() - 1, X[:, two[0]].max() + 1, 150)
gt = np.geomspace(X[:, two[1]].min() * 0.8, X[:, two[1]].max() * 1.2,
                  150)
G4, GT = np.meshgrid(g4, gt)
grid = scale2.transform(np.c_[G4.ravel(), GT.ravel()])
models = {kind: network(kind, inputs=2)
          for kind in ("standard", "magnet")}
regions = {}
print("training accuracy on two tests   standard   MAGNET")
for done, more in ((10, 10), (50, 40), (200, 150), (1000, 800)):
    row = []
    for kind, model in models.items():
        model.fit(A2, target, epochs=more)      # continue training
        out = np.asarray(model.predict(grid)).argmax(axis=1)
        regions[kind, done] = out.reshape(G4.shape)
        guess = np.asarray(model.predict(A2)).argmax(axis=1)
        row.append(np.mean(guess == y))
    print(f"  after {done:4d} epochs               "
          f"{row[0]:.3f}      {row[1]:.3f}")
