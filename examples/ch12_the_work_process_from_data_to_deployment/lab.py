import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from machinegnostics.models import LinearRegressor, train_test_split
from machinegnostics.metrics import r2_score as gn_r2

# 120 readings on the line y = 2x + 1, with noise
rng = np.random.default_rng(0)
X = rng.uniform(0, 10, (120, 1))
y = 2.0 * X[:, 0] + 1.0 + rng.normal(0, 0.5, 120)
y[:3] += 25                       # three bad readings

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_seed=0)

std = LinearRegression()          # standard model
gn = LinearRegressor()            # gnostic model
std.fit(X_train, y_train)         # same call
gn.fit(X_train, y_train)          # same call

r2_std = r2_score(y_test, std.predict(X_test))
r2_gn = float(gn_r2(y_test, gn.predict(X_test)))
print("standard test R2:", round(r2_std, 3))
print("gnostic  test R2:", round(r2_gn, 3))
print("standard intercept, slope:", round(float(std.intercept_), 2),
      round(float(std.coef_[0]), 2))
c = np.round(gn.coefficients, 2)
print("gnostic  intercept, slope:", c[0], c[1])
bad = y_test > 2.0 * X_test[:, 0] + 10      # far above the true line
print("bad readings in the test set:", int(np.sum(bad)))
