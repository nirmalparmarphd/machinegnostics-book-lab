import numpy as np
from machinegnostics.models import LinearRegressor

# Ten readings on the line y = 10x + 1, with noise
np.random.seed(42)
X = np.linspace(0, 2, 10).reshape(-1, 1)
y = 10 * X.ravel() + 1 + np.random.normal(0, 2, 10)
y[2] += 28.0                      # reading 3 lies far from the line

# Standard fit: least squares, every reading has the same weight
b0, b1 = np.polyfit(X.ravel(), y, 1)[::-1]
print("least squares  intercept, slope:", round(b0, 2), round(b1, 2))

# Gnostic fit: the same line, with a weight for each reading
model = LinearRegressor(verbose=False)
model.fit(X, y)
c = np.round(model.coefficients, 2)
print("gnostic        intercept, slope:", c[0], c[1])

w = np.asarray(model.weights)
print("sum of the weights:", round(w.sum(), 6))
for i in range(len(y)):
    print(f"reading {i + 1:2d}   y = {y[i]:6.2f}   weight = {w[i]:.3f}")
