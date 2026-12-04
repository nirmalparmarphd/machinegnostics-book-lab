import numpy as np
from machinegnostics.models import (GnosticDecisionTreeRegressor,
                                   GnosticRandomForestRegressor,
                                   GnosticBoostingRegressor)

# 80 readings of y = sin(x), with noise; eight readings spike
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 6, 80))
y = np.sin(x) + rng.normal(0, 0.1, 80)
bad = rng.choice(80, 8, replace=False)
y[bad] += rng.choice([-1, 1], 8) * rng.uniform(1.5, 3, 8)
X = x.reshape(-1, 1)

x_new = np.linspace(0, 6, 300).reshape(-1, 1)
truth = np.sin(x_new.ravel())                 # the curve without noise

models = {
    "tree":     (GnosticDecisionTreeRegressor,
                 dict(max_depth=5, min_samples_split=10)),
    "forest":   (GnosticRandomForestRegressor,
                 dict(n_estimators=50, max_depth=4)),
    "boosting": (GnosticBoostingRegressor,
                 dict(n_estimators=50, max_depth=3)),
}
preds = {}
print("gap from the true curve (RMSE)   weights off   weights on")
for name, (Model, settings) in models.items():
    preds[name] = []
    for on in (False, True):                  # the same model, switched
        m = Model(gnostic_weights=on, random_state=0, **settings)
        m.fit(X, y)
        preds[name].append(np.asarray(m.predict(x_new)).ravel())
    off, on = [np.sqrt(np.mean((p - truth)**2)) for p in preds[name]]
    print(f"{name:10s} {off:31.3f} {on:12.3f}")
