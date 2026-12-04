import numpy as np
from machinegnostics.models import LinearRegressor

# 12 readings, evenly spaced from x = 1 to x = 10
x = np.linspace(1, 10, 12)

# A straight line plus noise. The seed fixes the numbers.
rng = np.random.default_rng(7)
y = 2.0 * x + 1.0 + rng.normal(0, 0.6, 12)

# Make one reading wrong: the last one is 14 too low
y_bad = y.copy()
y_bad[-1] = y_bad[-1] - 14.0

# Ordinary least squares (the usual method)
slope, intercept = np.polyfit(x, y_bad, 1)
ls_slope, ls_int = round(slope, 2), round(intercept, 2)
print("least squares: slope", ls_slope, "intercept", ls_int)

# The gnostic model from the library
model = LinearRegressor(max_iter=100, verbose=False)
model.fit(x.reshape(-1, 1), y_bad)
g_intercept, g_slope = model.coefficients
gs, gi = round(g_slope, 2), round(g_intercept, 2)
print("gnostic:       slope", gs, "intercept", gi)

# model.params holds the values. The last entry is the fit.
w = model.params[-1]["weights"]
print("bad reading weight:", round(w[-1], 3))
print("largest clean weight:", round(w[:-1].max(), 3))
