import numpy as np
from machinegnostics.models import LinearRegressor, PolynomialRegressor

# Part A: a straight line y = 3 + 2x, with four bad readings
rng = np.random.default_rng(1)
x = np.linspace(0, 10, 30)
y = 3 + 2 * x + rng.normal(0, 1, 30)
y[[5, 12, 20, 26]] += [15, 12, 18, 14]   # a sensor that spikes
X = x.reshape(-1, 1)

ls = np.polyfit(x, y, 1)[::-1]    # least squares: intercept, slope
lin = LinearRegressor()
lin.fit(X, y)
g = lin.coefficients
print("true line       intercept, slope: 3.00 2.00")
print(f"least squares   intercept, slope: {ls[0]:.2f} {ls[1]:.2f}")
print(f"gnostic         intercept, slope: {g[0]:.2f} {g[1]:.2f}")

# Part B: a curve y = 2 + x + 1.5x^2, with three bad readings
x2 = np.linspace(0, 3, 25)
y2 = 2 + x2 + 1.5 * x2**2 + rng.normal(0, 0.4, 25)
y2[[3, 17, 23]] += [6, -7, 8]
X2 = x2.reshape(-1, 1)

ls2 = np.polyfit(x2, y2, 2)[::-1]   # least squares: c0, c1, c2
poly = PolynomialRegressor(degree=2)
poly.fit(X2, y2)
true = 2 + x2 + 1.5 * x2**2          # the curve without noise
gap_ls = np.max(np.abs(np.polyval(ls2[::-1], x2) - true))
gap_gn = np.max(np.abs(poly.predict(X2) - true))
print(f"largest gap from the true curve: least squares {gap_ls:.2f},"
      f" gnostic {gap_gn:.2f}")
