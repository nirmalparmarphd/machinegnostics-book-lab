import numpy as np
from machinegnostics.magnet import fi

# Inputs on both sides of a concept centre z0 = 0
z = np.linspace(-3, 3, 7)

# Standard neurons: monotonic responses
sigmoid = 1 / (1 + np.exp(-z))
relu = np.maximum(z, 0)

# Gnostic neuron: the estimating fidelity, peaked at the concept
print("z:        ", z)
print("sigmoid:  ", np.round(sigmoid, 3))
print("ReLU:     ", relu)
for S in (0.5, 1.0, 2.0):
    print(f"f_i, S={S}:", np.round(fi(z, S=S, z0=0.0), 3))
