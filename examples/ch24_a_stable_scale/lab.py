import numpy as np
from machinegnostics.magnet import configure, Tensor, Fi

configure(device="cpu", dtype="float64", seed=42)

# 1. The gate: any raw value gives a scale between 0 and 2
s_raw = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
print("gated scales:", np.round(2.0 / (1.0 + np.exp(-s_raw)), 4))

# 2. Fi stores the raw value and uses the gated scale
fi = Fi(initial_S=0.5, initial_z0=0.0)
S_raw = np.ravel(fi.S.data)[0]
S = np.ravel(fi.effective_S.data)[0]
print(f"stored S_raw = {S_raw:.4f}, scale used S = {S:.4f}")

# 3. The gradient with respect to S_raw: autograd and formula
z = Tensor(np.array([-0.6, -0.2, 0.1, 0.3, 0.8]))
fi(z).sum().backward()                 # loss = sum of the outputs
Phi = z.data / S                       # uncertainty, z0 = 0
f_i, h_i = 1 / np.cosh(2 * Phi), np.tanh(2 * Phi)
delta = -2 * f_i * h_i                 # dL/dPhi
formula = -(1 - S / 2) * np.sum(delta * Phi)
print(f"dL/dS_raw  autograd: {np.ravel(fi.S.grad)[0]:.6f}"
      f"  formula: {formula:.6f}")
