# Chapter 4. Your workbench: the first run
# Checks that the library is installed, fits a straight line to ten
# readings, and then shows what one mistyped reading does to the
# ordinary line and to the gnostic line.
import numpy as np
import machinegnostics
from machinegnostics.models import LinearRegressor

# 1. Which version of the library is installed
print("machinegnostics", machinegnostics.__version__)

# 2. Ten readings: x is the input, y is the output
x = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([5.1, 7.9, 11.2, 13.8, 17.1, 19.9, 23.2, 25.8, 29.1, 32.0])

# 3. Build the gnostic model and fit it to the readings
model = LinearRegressor(max_iter=100, verbose=False)
model.fit(x, y)
print("intercept and slope:", np.round(model.coefficients, 2))

# 4. The seventh reading mistyped: 2.32 instead of 23.2
y_slip = y.copy()
y_slip[6] = 2.32

# 5. The ordinary least-squares line (numpy) and the gnostic line
slope_ls, intercept_ls = np.polyfit(x.ravel(), y_slip, 1)
print("ordinary line, intercept and slope:", np.round([intercept_ls, slope_ls], 2))
model_slip = LinearRegressor(max_iter=100, verbose=False)
model_slip.fit(x, y_slip)
print("gnostic line, intercept and slope: ", np.round(model_slip.coefficients, 2))

# 6. The weight the gnostic line gave each reading
print("weights:", np.round(model_slip.params[-1]["weights"], 2))
