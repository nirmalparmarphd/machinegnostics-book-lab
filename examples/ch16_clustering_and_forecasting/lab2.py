import numpy as np
from machinegnostics.models import AutoRegressor, SARIMA

# Ten years of monthly readings: level 10, a yearly cycle, noise
rng = np.random.default_rng(0)
t = np.arange(120)
season = 10 + 3 * np.sin(2 * np.pi * t / 12)   # pattern, no noise
y = season + rng.normal(0, 0.3, 120)
y[[30, 31, 70]] += [12, -10, 14]              # three faulty readings
train, truth = y[:108], season[108:]          # forecast the last year


def ls_autoregression(series, lags, steps):
    """Standard autoregression, fitted by least squares."""
    rows = [series[i:i + lags] for i in range(len(series) - lags)]
    A = np.column_stack([np.ones(len(rows)), rows])
    b = np.linalg.lstsq(A, series[lags:], rcond=None)[0]
    hist = list(series)
    for _ in range(steps):                     # one month at a time
        hist.append(b[0] + b[1:] @ hist[-lags:])
    return np.array(hist[-steps:])


def rmse(forecast):
    return round(float(np.sqrt(np.mean((forecast - truth) ** 2))), 3)


f_std = ls_autoregression(train, lags=12, steps=12)
ar = AutoRegressor(lags=12)
ar.fit(train)
f_gn = np.asarray(ar.predict(steps=12)).ravel()
sar = SARIMA(order=(1, 0, 0), seasonal_order=(1, 0, 0, 12))
sar.fit(train)
f_sar = np.asarray(sar.predict(steps=12)).ravel()

print("12-month forecast, gap from the true pattern (RMSE)")
print("  standard autoregression (least squares):", rmse(f_std))
print("  gnostic AutoRegressor, 12 lags:         ", rmse(f_gn))
print("  gnostic SARIMA, yearly season:          ", rmse(f_sar))
