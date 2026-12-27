import numpy as np

# Four readings of a quantity whose true value is 50
Z0 = 50.0
S = 1.0
Z = np.array([50.0, 55.0, 65.0, 80.0])

# The quantity q and the characteristics of the cycle
q = (Z / Z0) ** (2 / S)
f_j = (q + 1 / q) / 2        # quantifying infidelity (open curve)
h_j = (q - 1 / q) / 2        # quantifying irrelevance
f_i = 2 / (q + 1 / q)        # estimating fidelity (circle)
E_j = f_j - 1                # quantifying entropy
E_i = 1 - f_i                # estimating entropy
RE = f_j - f_i               # residual entropy

print("reading Z:  ", Z)
print("f_j:        ", np.round(f_j, 4))
print("f_i:        ", np.round(f_i, 4))
print("RE:         ", np.round(RE, 4))
print("RE never negative?      ", bool(np.all(RE >= 0)))
print("RE equals E_j + E_i?    ", bool(np.allclose(RE, E_j + E_i)))
print("RE equals h_j^2 / f_j?  ", bool(np.allclose(RE, h_j**2 / f_j)))
