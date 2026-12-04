import numpy as np

# The true value and the scale parameter
Z0 = 50.0
S = 1.0

# 20 readings from the multiplicative model: Z = Z0 * exp(S * Phi)
rng = np.random.default_rng(3)
Phi = rng.normal(0, 0.05, 20)
Z = Z0 * np.exp(S * Phi)

# Multiplicative error R, additive error S*Phi = ln R,
# uncertainty Phi = ln R / S
R = Z / Z0
Phi_data = np.log(R) / S

print("first five readings:", np.round(Z[:5], 2))
print("first five uncertainties:", np.round(Phi_data[:5], 3))
print("Phi from data equals Phi?", np.allclose(Phi_data, Phi))

# Units do not matter: convert metres to millimetres
Phi_mm = np.log((Z * 1000) / (Z0 * 1000)) / S
print("same uncertainties in millimetres?",
      np.allclose(Phi_data, Phi_mm))

# Additive model: A = A0 + S*Phi, with a fixed spread of 2.5
rng2 = np.random.default_rng(5)
A_small = 5.0 + rng2.normal(0, 2.5, 2000)
A_big = 500.0 + rng2.normal(0, 2.5, 2000)
print("true value 5:   negative readings",
      round(np.mean(A_small <= 0) * 100, 1), "%")
print("true value 500: negative readings",
      round(np.mean(A_big <= 0) * 100, 1), "%")
