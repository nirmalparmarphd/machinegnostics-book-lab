import numpy as np
from sklearn.linear_model import LogisticRegression
from machinegnostics.models import (LogisticRegressor,
                                   MulticlassClassifier)

rng = np.random.default_rng(7)


def two_classes(n):
    """n readings of class 0 near (-1.5, -1),
    n of class 1 near (1.5, 1)."""
    X0 = rng.normal([-1.5, -1.0], 0.8, (n, 2))
    X1 = rng.normal([1.5, 1.0], 0.8, (n, 2))
    labels = np.r_[np.zeros(n), np.ones(n)].astype(int)
    return np.vstack([X0, X1]), labels


# Part A: two classes; four class-0 training readings are spiked
X, y = two_classes(40)                 # 80 training readings
X_test, y_test = two_classes(200)      # 400 clean test readings
spiked = rng.choice(np.where(y == 0)[0], 4, replace=False)
X[spiked] += [9, 7]                    # labels stay correct

std = LogisticRegression()
std.fit(X, y)
gn = LogisticRegressor()
gn.fit(X, y)
print("two classes   test accuracy  standard:",
      round(np.mean(std.predict(X_test) == y_test), 3),
      " gnostic:", round(np.mean(gn.predict(X_test) == y_test), 3))

# Part B: three classes; three class-0 training readings are spiked
centres = np.array([[-2, -1], [2, -1], [0, 2]])


def three_classes(n):
    X = np.vstack([rng.normal(c, 0.7, (n, 2)) for c in centres])
    return X, np.repeat([0, 1, 2], n)


X3, y3 = three_classes(30)
X3_test, y3_test = three_classes(150)
spiked3 = rng.choice(np.where(y3 == 0)[0], 3, replace=False)
X3[spiked3] += [8, -6]

std3 = LogisticRegression()
std3.fit(X3, y3)
gn3 = MulticlassClassifier()
gn3.fit(X3, y3)
print("three classes test accuracy  standard:",
      round(np.mean(std3.predict(X3_test) == y3_test), 3),
      " gnostic:", round(np.mean(gn3.predict(X3_test) == y3_test), 3))
