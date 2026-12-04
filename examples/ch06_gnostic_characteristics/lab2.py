import numpy as np
from machinegnostics.models import LinearRegressor
from machinegnostics.magcal import EGDF

# Ten readings: x and y
x = np.arange(1.0, 11.0).reshape(-1, 1)
y = np.array([5.1, 7.9, 11.2, 13.8, 17.1, 19.9, 23.2, 25.8, 29.1, 32.0])

# A linear model that keeps the characteristics of every reading
model = LinearRegressor(max_iter=100, verbose=False,
                        gnostic_characteristics=True)
model.fit(x, y)

# The first five readings
print("weight f_i:          ", np.round(model.fi[:5], 4))
print("relevance h_i:       ", np.round(model.hi[:5], 4))
print("probability p_i:     ", np.round(model.pi[:5], 4))
print("library pj (real):    ", np.round(model.pj[:5], 4))

# The library stores the binary entropy H(p_i), which is the
# information I_j.
# Its pj is the real number |(1 - h_j)/2|; it is not the complex
# probability p_j of this book.
print("information I_j:      ", np.round(model.infoi[:5], 4))
print("library infoj:        ", np.round(model.infoj[:5], 4))

# Ten readings of a quantity, one of them an outlier (80.0)
readings = np.array([49.2, 50.8, 50.1, 49.6, 51.0,
                     50.4, 48.9, 50.6, 80.0, 49.9])

# A distribution function that returns its results in params
g = EGDF(flush=False)
g.fit(readings)
print("relative residual entropy RRE:", round(g.params["RRE"], 4))
