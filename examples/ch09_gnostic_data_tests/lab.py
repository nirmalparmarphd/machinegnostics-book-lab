import numpy as np, warnings
warnings.filterwarnings("ignore")
from machinegnostics.magcal import (EGDF, DataHomogeneity, ELDF,
                                   DataScedasticity)

# Part A: two processes, centred at 10 and 200, with 60 readings each
rng = np.random.default_rng(5)
far = np.concatenate([10 * np.exp(rng.normal(0, 0.02, 60)),
                      200 * np.exp(rng.normal(0, 0.02, 60))])

# Automatic scale
g = EGDF(S="auto")
g.fit(far)
h = DataHomogeneity(g)
h.fit()
r = h.results()
print("automatic scale: homogeneous?", bool(r["is_homogeneous"]),
      "peaks", int(r["num_maxima"]))

# Fixed scale of 0.05
g2 = EGDF(S=0.05)
g2.fit(far)
h2 = DataHomogeneity(g2)
h2.fit()
r2 = h2.results()
print("fixed scale 0.05: homogeneous?", bool(r2["is_homogeneous"]),
      "peaks", int(r2["num_maxima"]))

# Part B: noise that grows with the level, and constant noise
lvl = np.concatenate([10 * np.exp(rng.normal(0, 0.01, 60)),
                      200 * np.exp(rng.normal(0, 0.25, 60))])
const = 10 * np.exp(rng.normal(0, 0.02, 120))
print("spread, low level: ", round(np.log(lvl[:60] / 10).std(), 3))
print("spread, high level:", round(np.log(lvl[60:] / 200).std(), 3))

e1 = ELDF(varS=True)
e1.fit(lvl)
s1 = DataScedasticity(e1)
s1.fit()
print("level-dependent noise:", s1.results()["scedasticity"])

e2 = ELDF(varS=True)
e2.fit(const)
s2 = DataScedasticity(e2)
s2.fit()
print("constant noise:       ", s2.results()["scedasticity"])
