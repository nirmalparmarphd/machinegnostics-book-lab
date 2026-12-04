import numpy as np
from machinegnostics.models import LinearRegressor

x = np.linspace(1, 10, 12)
rng = np.random.default_rng(7)
y = 2.0 * x + 1.0 + rng.normal(0, 0.6, 12)
y_bad = y.copy()
y_bad[-1] = y_bad[-1] - 14.0

def gnostic_fit(values):
    model = LinearRegressor(max_iter=100, verbose=False)
    model.fit(x.reshape(-1, 1), values)
    intercept, slope = model.coefficients
    return round(slope, 2), model.params[-1]["weights"]

# Clean readings
slope, _ = np.polyfit(x, y, 1)
print("clean, least squares: slope", round(slope, 2))
g_slope, w = gnostic_fit(y)
print("clean, gnostic:       slope", g_slope)
print("clean, lowest weight: reading", np.argmin(w) + 1)

# Contaminated readings
slope, _ = np.polyfit(x, y_bad, 1)
print("bad, least squares:   slope", round(slope, 2))
g_slope, w = gnostic_fit(y_bad)
print("bad, gnostic:         slope", g_slope)
print("bad, lowest weight:   reading", np.argmin(w) + 1)
