import numpy as np

# Part 1: Clausius entropy of heating 1 kg of water from 20 C to 80 C
m = 1.0           # kg
c = 4186.0        # J/(kg K), specific heat capacity of water
T1 = 293.15       # 20 C in kelvin
T2 = 353.15       # 80 C in kelvin

dS = m * c * np.log(T2 / T1)
print(f"entropy change, one step   : {dS:.1f} J/K")

Tm = 323.15       # split at 50 C
dS_two = m * c * np.log(Tm / T1) + m * c * np.log(T2 / Tm)
print(f"entropy change, two steps  : {dS_two:.1f} J/K")
print("additive across steps?      :", np.isclose(dS, dS_two))

# Part 2: residual entropy of the readings from Chapter 4
Z0 = 50.0
S = 1.0
rng = np.random.default_rng(3)
# the same readings as Chapter 4
Z = Z0 * np.exp(S * rng.normal(0, 0.05, 20))

R = Z / Z0                   # multiplicative error
q = R ** (2 / S)
f_j = (q + 1 / q) / 2        # quantifying infidelity
f_i = 2 / (q + 1 / q)        # estimating fidelity
E_j = f_j - 1.0              # quantifying entropy
E_i = 1.0 - f_i              # estimating entropy
residual = E_j + E_i         # residual entropy, equals f_j - f_i

print("first five uncertainties    :", np.round(np.log(R[:5]) / S, 3))
print("first five residual entropy :", np.round(residual[:5], 4))
print("residual never negative?    :", bool(np.all(residual >= -1e-12)))
q1 = 1.0                     # a reading equal to its true value
print("residual at R = 1           :",
      (q1 + 1 / q1) / 2 - 2 / (q1 + 1 / q1))
print("largest residual            :", round(float(residual.max()), 4))
