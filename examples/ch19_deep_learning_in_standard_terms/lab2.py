import numpy as np
import torch
from machinegnostics.magnet import configure, Tensor, Fi

# 1. Choose where MAGNET runs: device, precision and seed
config = configure(device="cpu", dtype="float64", seed=42)
print(config)

# 2. A MAGNET tensor: the data live in a torch tensor
z = Tensor(np.linspace(-1.5, 1.5, 7), requires_grad=True)
print(z, z.dtype)

# 3. The gnostic activation with centre z0 = 0 and scale S = 0.8
fi = Fi(initial_S=0.8, initial_z0=0.0)
a = fi(z)                             # forward pass
a.sum().backward()                    # backward pass by torch autograd

# 4. Torch's gradient against the closed form df_i/dPhi = -2 f_i h_i
# Autograd works per unit of the input z = S * Phi (z0 = 0), so its
# gradient times S is the derivative with respect to Phi.
S = float(np.ravel(fi.effective_S.data)[0])
Phi = z.data / S                      # uncertainty, since z0 = 0
f_i, h_i = 1 / np.cosh(2 * Phi), np.tanh(2 * Phi)
print("autograd x S:", np.round(np.asarray(z.grad) * S, 4))
print("-2 f_i h_i:  ", np.round(-2 * f_i * h_i, 4))

# 5. Exchange values with plain torch, and back
t = torch.as_tensor(z.data)
back = Tensor.from_torch(torch.sin(t))
print(back, np.round(back.numpy()[:3], 4))
