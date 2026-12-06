# %% [markdown]
# # Chapter 29. Regression: sixteen years of employment
# Longley's economic data (16 years, 1947-1962), fitted with least
# squares and with the gnostic linear regressor.

# %%
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from machinegnostics.models import LinearRegressor
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source

# %%
URL = ("https://vincentarelbundock.github.io/Rdatasets/"
       "csv/datasets/longley.csv")
data = pd.read_csv(URL)
features = ["GNP.deflator", "GNP", "Unemployed", "Armed.Forces",
            "Population", "Year"]
X = data[features].values
X = (X - X.mean(axis=0)) / X.std(axis=0)    # put features on one scale
y = data["Employed"].values                 # millions employed
print(len(y), "years,", X.shape[1], "features")

# %% [markdown]
# ## 2. Look at the data through the gnostic lens
# For each column: the gnostic centre z0 beside the mean, the scale S,
# and the homogeneity test (one process, no stray readings?).

# %%
def gnostic_look(z):
    """Fit an EGDF to one column; return z0, S and homogeneity."""
    egdf = EGDF(verbose=False, flush=False)   # flush=False keeps fi
    egdf.fit(z)
    homog = DataHomogeneity(gdf=egdf, verbose=False).fit(plot=False)
    return egdf, egdf.results()["z0"], egdf.params["S_global"], homog


print(f"{'column':13s} {'mean':>8s} {'z0':>8s} {'S':>6s}  homogeneous")
for name in features + ["Employed"]:
    z = data[name].values.astype(float)
    _, z0, S, homog = gnostic_look(z)
    print(f"{name:13s} {z.mean():8.2f} {z0:8.2f} {S:6.3f}  {homog}")

# %% [markdown]
# ## 3. The distribution functions of the target
# The global EGDF describes the whole sample with one scale; the local
# ELDF follows its detail (Chapter 8).

# %%
egdf_y = EGDF(verbose=False, flush=False)
egdf_y.fit(y)
eldf_y = ELDF(verbose=False, flush=False)
eldf_y.fit(y)
print(f"EGDF: Z0 {egdf_y.results()['z0']:.2f}  "
      f"S {egdf_y.params['S_global']:.3f}")
print(f"ELDF: Z0 {eldf_y.results()['z0']:.2f}  "
      f"S {eldf_y.params['S_local']:.3f}")

# %% [markdown]
# ## 4. Interval analysis of the target (Chapter 10)

# %%
def intervals(z):
    """Centre, tolerance interval, typical interval, sample bounds."""
    ia = IntervalAnalysis(verbose=False)
    ia.fit(z)
    return ia.results()


r = intervals(y)
print(f"centre Z0 {r['Z0']:.2f}   tolerance interval "
      f"[{r['Z0L']:.2f}, {r['Z0U']:.2f}]")
print(f"typical data interval [{r['ZL']:.2f}, {r['ZU']:.2f}]   "
      f"sample bounds [{r['LSB']:.2f}, {r['USB']:.2f}]")

# %% [markdown]
# ## 5. The same analysis of a target with one typo (Part B, below)

# %%
y_typo = y.copy()
y_typo[5] = y[5] * 10          # 1952: 63.639 entered as 636.39
egdf, z0, S, homog = gnostic_look(y_typo)
f_i = np.empty(len(y_typo))
h_i = np.empty(len(y_typo))
f_i[np.argsort(y_typo)] = egdf.fi.mean(axis=0)   # fidelity per year
h_i[np.argsort(y_typo)] = egdf.hi.mean(axis=1)   # relevance: side
print(f"Employed with typo: mean {y_typo.mean():.2f}  z0 {z0:.2f}  "
      f"homogeneous {homog}")
print(f"lowest fidelity: {data['Year'][np.argmin(f_i)]} "
      f"(f_i {f_i.min():.3f}; median of the others "
      f"{np.median(np.delete(f_i, np.argmin(f_i))):.3f})")
print(f"its relevance h_i {h_i[np.argmin(f_i)]:+.3f}")
rest = intervals(np.delete(y_typo, np.argmin(f_i)))   # the other 15
flagged = y_typo[np.argmin(f_i)]
member = rest["LSB"] <= flagged <= rest["USB"]
print(f"other 15 years: centre Z0 {rest['Z0']:.2f}   tolerance "
      f"interval [{rest['Z0L']:.2f}, {rest['Z0U']:.2f}]")
print(f"typical data interval [{rest['ZL']:.2f}, {rest['ZU']:.2f}]   "
      f"sample bounds [{rest['LSB']:.2f}, {rest['USB']:.2f}]")
print(f"{flagged:.2f} a member: {member}")

# %% [markdown]
# ## 6. Predict each year from the other fifteen

# %%
def leave_one_out(make_model, X, y_train, y_true):
    """Fit on 15 years, predict the 16th, repeat for every year.
    Return the error of each prediction against the true value."""
    errors = []
    for k in range(len(y_true)):
        keep = np.arange(len(y_true)) != k
        model = make_model()
        model.fit(X[keep], y_train[keep])
        guess = np.ravel(model.predict(X[k:k + 1]))[0]
        errors.append(guess - y_true[k])
    return np.array(errors)


def rmse(errors):
    return np.sqrt(np.mean(errors ** 2))

# %% [markdown]
# ## 7. Part A: the data as published

# %%
e_ls = leave_one_out(LinearRegression, X, y, y)
e_gn = leave_one_out(LinearRegressor, X, y, y)
print("Part A, data as published, prediction error (RMSE, millions)")
print(f"  least squares: {rmse(e_ls):.3f}   gnostic: {rmse(e_gn):.3f}")

# %% [markdown]
# ## 8. Part B: one value typed with a slipped decimal point

# %%
e_ls_t = leave_one_out(LinearRegression, X, y_typo, y)
e_gn_t = leave_one_out(LinearRegressor, X, y_typo, y)
print("Part B, one typo in the training data, error against the "
      "published values")
print(f"  least squares: {rmse(e_ls_t):.3f}   "
      f"gnostic: {rmse(e_gn_t):.3f}")

# %% [markdown]
# ## 9. What the gnostic model did with the typo

# %%
gn = LinearRegressor()
gn.fit(X, y_typo)
w = np.ravel(gn.weights)
others = np.median(np.delete(w, 5))
print(f"weight of 1952: {w[5]:.4f}   "
      f"median weight of the other years: {others:.4f}")

# %% [markdown]
# ## 10. The fitted trend: both models trained on all sixteen years
# Each model turns the six inputs of a year into one number, the
# employment it expects. Plotted year by year, that is the trend the
# model has learned; it is compared with the published values.

# %%
fitted = {}
for label, target in (("published", y), ("typo in 1952", y_typo)):
    ls = LinearRegression().fit(X, target)
    gn = LinearRegressor()
    gn.fit(X, target)
    fitted[label] = (ls.predict(X), np.ravel(gn.predict(X)))
    gap_ls = np.abs(fitted[label][0] - y).max()
    gap_gn = np.abs(fitted[label][1] - y).max()
    print(f"{label:13s} largest gap to the published values: "
          f"least squares {gap_ls:7.3f}   gnostic {gap_gn:.3f}")
