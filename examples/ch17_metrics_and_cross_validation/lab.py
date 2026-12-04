import numpy as np
from machinegnostics.models import LinearRegressor, CrossValidator
from machinegnostics.magcal import EGDF
from machinegnostics.metrics import (r2_score, robr2, gmmfe, divI,
                                     evalMet)

# 40 training readings on the line y = 3 + 2x; four readings spike
rng = np.random.default_rng(3)
x = np.linspace(0, 10, 40)
y = 3 + 2 * x + rng.normal(0, 1, 40)
y[[6, 15, 24, 33]] += [14, 16, 12, 15]
X = x.reshape(-1, 1)

# 40 new, clean readings for testing
x_new = rng.uniform(0, 10, 40)
y_new = 3 + 2 * x_new + rng.normal(0, 1, 40)

b1, b0 = np.polyfit(x, y, 1)                  # least-squares line
gn = LinearRegressor()                        # gnostic line
gn.fit(X, y)
lines = {"least squares": lambda t: b0 + b1 * t,
         "gnostic": lambda t: np.asarray(
             gn.predict(t.reshape(-1, 1))).ravel()}

def egdf_weights(r):
    """Gnostic weights of readings with residuals r, from an EGDF:
    the mean fidelity f_i of each reading, squared and normalised."""
    egdf = EGDF(verbose=False, flush=False)   # flush=False keeps fi
    egdf.fit(r)
    order = np.argsort(r)                     # EGDF sorts the readings
    f_i = np.empty(len(r))
    f_i[order] = egdf.fi.mean(axis=0)   # column mean, in reading order
    return f_i**2 / np.sum(f_i**2)


# A. Each model assessed in its own terms
r2_ls = r2_score(y, lines["least squares"](x))
print("A. Each model in its own terms")
print(f"least squares, training readings:  R2 {float(r2_ls):.3f}")
w_new = egdf_weights(y_new - lines["gnostic"](x_new))   # new readings
for label, xx, yy, w in (("training", x, y, gn.weights),
                         ("new", x_new, y_new, w_new)):
    g = lines["gnostic"](xx)
    rr, dv, em = robr2(yy, g, w), divI(yy, g), evalMet(yy, g, w)
    print(f"gnostic, {label} readings: robust R2 {float(rr):.3f}"
          f"  DivI {float(dv):.3f}  EvalMet {float(em):.3f}")


# B. Both models compared with the same measures on new, clean readings
def mae(a, b):
    return float(np.mean(np.abs(np.ravel(a) - np.ravel(b))))


print()
print("B. Compared on new, clean readings   least sq.  gnostic")
for name, score in (("R2", r2_score), ("MAE", mae), ("GMMFE", gmmfe)):
    ls, g = [float(score(y_new, lines[m](x_new))) for m in lines]
    print(f"{name:34s} {ls:9.3f} {g:8.3f}")
print()

cv = CrossValidator(LinearRegressor(), X, y, k=5, random_seed=42)
folds = cv.evaluate(mae)
print("5-fold MAE of the gnostic model:", np.round(folds, 2),
      " mean", round(float(np.mean(folds)), 2))
