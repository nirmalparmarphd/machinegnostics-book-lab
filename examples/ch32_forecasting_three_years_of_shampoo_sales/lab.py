# %% [markdown]
# # Chapter 32. Forecasting: three years of shampoo sales
# Monthly sales of a shampoo over three years. The first two years are
# used to fit a trend; the third year is forecast and compared.

# %%
import re
import urllib.request
import warnings
import numpy as np
from statsmodels.tsa.arima.model import ARIMA as StatsARIMA
from machinegnostics.models import PolynomialRegressor, ARIMA

warnings.filterwarnings("ignore")      # statsmodels start-value notes
from machinegnostics.magcal import (EGDF, ELDF, DataHomogeneity,
                                   IntervalAnalysis)

# %% [markdown]
# ## 1. The data, read from its public source
# The 36 monthly values are listed in the source file of the R
# package fma, which accompanies the book they come from.

# %%
URL = ("https://raw.githubusercontent.com/robjhyndman/fma/"
       "master/data-raw/shampoo.R")
text = urllib.request.urlopen(URL).read().decode()
values = text[text.index("c(") + 2:text.index(")")]
sales = np.array([float(v) for v in re.findall(r"[\d.]+", values)])
month = np.arange(1, 37).reshape(-1, 1)        # months 1 to 36
train, test = slice(0, 24), slice(24, 36)      # two years, one year
print(len(sales), "months; first year mean", sales[:12].mean().round(1),
      " third year mean", sales[24:].mean().round(1))

# %% [markdown]
# ## 2. A gnostic trend, and the ratio of each month to it
# Sales grow, so the gnostic look is taken at R = Z / Z0: each month's
# sales divided by the trend, the multiplicative error of Part II.

# %%
def gnostic_trend(y):
    """Fit a degree-2 gnostic trend to the training months."""
    model = PolynomialRegressor(degree=2)
    model.fit(month[train], y)
    return model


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


trend = gnostic_trend(sales[train])
R = sales[train] / np.ravel(trend.predict(month[train]))
egdf_R, z0, S, homog, f_i = gnostic_look(R)
print(f"R: mean {R.mean():.3f}  z0 {z0:.3f}  S {S:.3f}  "
      f"homogeneous {homog}")
k = np.argmin(f_i)
print(f"lowest fidelity: month {k + 1} (R {R[k]:.2f}, "
      f"f_i {f_i[k]:.3f}); median of the others "
      f"{np.median(np.delete(f_i, k)):.3f}")
print(f"its relevance h_i {relevance(egdf_R, R)[k]:+.3f}")

# %% [markdown]
# ## 3. The distribution functions of R (Chapter 8)

# %%
eldf_R = ELDF(verbose=False, flush=False)
eldf_R.fit(R)
print(f"EGDF: Z0 {z0:.3f}  S {S:.3f}")
print(f"ELDF: Z0 {eldf_R.results()['z0']:.3f}  "
      f"S {eldf_R.params['S_local']:.3f}")

# %% [markdown]
# ## 4. Interval analysis of R: a band around the trend (Chapter 10)

# %%
ia = IntervalAnalysis(verbose=False)
ia.fit(R)
band = ia.results()
print(f"R centre {band['Z0']:.3f}  tolerance [{band['Z0L']:.3f}, "
      f"{band['Z0U']:.3f}]")
print(f"typical [{band['ZL']:.3f}, {band['ZU']:.3f}]  "
      f"sample bounds [{band['LSB']:.3f}, {band['USB']:.3f}]")

# %% [markdown]
# ## 5. A simulated fault: one month's sales entered three times
# Month 16 is multiplied by three, as if a delivery had been counted
# three times.

# %%
faulty = sales[train].copy()
faulty[15] *= 3
R_bad = faulty / np.ravel(gnostic_trend(faulty).predict(month[train]))
egdf_b, z0_b, _, homog_b, f_b = gnostic_look(R_bad)
k = np.argmin(f_b)
print(f"R with fault: mean {R_bad.mean():.3f}  z0 {z0_b:.3f}  "
      f"homogeneous {homog_b}")
print(f"lowest fidelity: month {k + 1} (R {R_bad[k]:.2f}, "
      f"f_i {f_b[k]:.3f}); median of the others "
      f"{np.median(np.delete(f_b, k)):.3f}")
print(f"its relevance h_i {relevance(egdf_b, R_bad)[k]:+.3f}")
rest = IntervalAnalysis(verbose=False)
rest.fit(np.delete(R_bad, k))                 # the other 23 months
rest = rest.results()
print(f"other 23 months: centre {rest['Z0']:.3f}  tolerance "
      f"[{rest['Z0L']:.3f}, {rest['Z0U']:.3f}]")
print(f"typical [{rest['ZL']:.3f}, {rest['ZU']:.3f}]  "
      f"sample bounds [{rest['LSB']:.3f}, {rest['USB']:.3f}]")

# %% [markdown]
# ## 6. Forecast the third year: least squares and gnostic trend
# Both models are the same degree-2 trend in the month number.

# %%
def forecasts(y):
    """Forecasts of months 25-36 from a least-squares and a gnostic
    degree-2 trend fitted to the training months y."""
    coef = np.polyfit(month[train, 0], y, 2)
    least_squares = np.polyval(coef, month[test, 0])
    gnostic = np.ravel(gnostic_trend(y).predict(month[test]))
    return least_squares, gnostic


def rmse(forecast):
    return np.sqrt(np.mean((forecast - sales[test]) ** 2))


ls, gn = forecasts(sales[train])
inside = np.sum((sales[test] >= gn * band["ZL"]) &
                (sales[test] <= gn * band["ZU"]))
print("Part A, data as published, forecast error (RMSE)")
print(f"  least squares {rmse(ls):.1f}   gnostic {rmse(gn):.1f}")
print(f"  {inside} of 12 months inside the gnostic typical band")

errors = []
for m in range(24):                          # the fault in each month
    y = sales[train].copy()
    y[m] *= 3
    errors.append([rmse(f) for f in forecasts(y)])
errors = np.array(errors)
print("Part B, one month entered three times (each of the 24 in turn)")
print(f"  mean RMSE  least squares {errors[:, 0].mean():.1f}   "
      f"gnostic {errors[:, 1].mean():.1f};  gnostic closer in "
      f"{np.sum(errors[:, 1] < errors[:, 0])} of 24")

# %% [markdown]
# ## 7. Forecast one month ahead: ARIMA and the trend
# Each month of the third year is forecast from all the months before
# it, as a planner would do at the end of each month. ARIMA(2, 1, 0)
# models the change from one month to the next from the last two
# changes, with a constant drift: once fitted by maximum likelihood
# (statsmodels) and once as a gnostic model.

# %%
def next_month(y):
    """One-month-ahead forecasts from the history y."""
    n = len(y)
    standard = StatsARIMA(y, order=(2, 1, 0), trend="t").fit()
    gnostic = ARIMA(order=(2, 1, 0))
    gnostic.fit(y)
    trend = PolynomialRegressor(degree=2)
    trend.fit(np.arange(1, n + 1).reshape(-1, 1), y)
    return [standard.forecast(1)[0], np.ravel(gnostic.predict(1))[0],
            np.ravel(trend.predict(np.array([[n + 1]])))[0]]


def rolling(y):
    """One-month-ahead forecasts of months 25-36 (one column per
    model) and their RMSE against the actual sales."""
    f = np.array([next_month(y[:t]) for t in range(24, 36)])
    return f, np.sqrt(np.mean((f - sales[test, None]) ** 2, axis=0))


def rolling_rmse(y):
    return rolling(y)[1]


print("One month ahead, RMSE        ARIMA      ARIMA      trend")
print("                         statsmodels    gnostic    gnostic")
ahead, a = rolling(sales)
print(f"  data as published     {a[0]:9.1f}  {a[1]:9.1f}  {a[2]:9.1f}")
y16 = sales.copy()
y16[15] *= 3                       # month 16 entered three times
ahead16, a16 = rolling(y16)
print(f"  month 16 x3           {a16[0]:9.1f}  {a16[1]:9.1f}  "
      f"{a16[2]:9.1f}")
b = []
for m in range(24):                          # the fault in each month
    y = sales.copy()
    y[m] *= 3
    b.append(rolling_rmse(y))
b = np.mean(b, axis=0)
print(f"  one month x3 (mean)   {b[0]:9.1f}  {b[1]:9.1f}  {b[2]:9.1f}")
