import numpy as np
from machinegnostics.magnet import fi, fj, hi, hj

# Pre-activations of a neuron around its concept centre z0
z0, S = 0.0, 1.0
z = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])

# The book's route: uncertainty Phi, then q, then the characteristics
Phi = (z - z0) / S
q = np.exp(2 * Phi)
book = {"f_i": 2 / (q + 1 / q), "h_i": (q - 1 / q) / (q + 1 / q),
        "f_j": (q + 1 / q) / 2, "h_j": (q - 1 / q) / 2}
library = {"f_i": fi(z, S=S, z0=z0), "h_i": hi(z, S=S, z0=z0),
           "f_j": fj(z, S=S, z0=z0), "h_j": hj(z, S=S, z0=z0)}

print("Phi:", Phi)
for name in book:
    same = np.allclose(book[name], library[name])
    print(f"{name}:", np.round(library[name], 4), " same as q:", same)

# Identities and the residual entropy RE = f_j - f_i
f_i, h_i, f_j, h_j = (library[k] for k in ("f_i", "h_i", "f_j", "h_j"))
print("f_i^2 + h_i^2:", np.round(f_i**2 + h_i**2, 6))
print("f_j^2 - h_j^2:", np.round(f_j**2 - h_j**2, 6))
print("RE:", np.round(f_j - f_i, 4))
