# Two interlocking moons: a traditional network and a MAGNET network.
# The model code is that of the working paper's experiments.
import numpy as np
from machinegnostics.magnet import (Dense, SGD, InfidelityLoss, MSE,
                                    Sigmoid, ReLU, Fi, Sequential,
                                    configure)
from machinegnostics.data import make_moons_check_data
from machinegnostics.models import train_test_split

# setting for M5 Macbook Pro
# this could be different depending on the device used
configure(device='cpu',
          omp_threads=1,
          mkl_threads=1)

X, y = make_moons_check_data(n_samples=500, noise=0.1)
X, X_val, y, y_val = train_test_split(X, y, test_size=0.2,
                                      random_seed=42)
y = y.reshape(-1, 1)
y_val = y_val.reshape(-1, 1)

# traditional network: ReLU and sigmoid, MSE loss
model_traditional = Sequential([Dense(2, 8), ReLU(),
                                Dense(8, 8), ReLU(),
                                Dense(8, 1), Sigmoid()])
model_traditional.compile(loss=MSE(), optimizer=SGD(lr=0.01))
history_traditional = model_traditional.fit(
    X, y, epochs=1000, validation_data=(X_val, y_val))

# MAGNET network: Fi activations, infidelity loss
model_magnet = Sequential([Dense(2, 8), ReLU(),
                           Dense(8, 8), Fi(),
                           Dense(8, 1), Fi()])
model_magnet.compile(loss=InfidelityLoss(), optimizer=SGD(lr=0.01))
history_magnet = model_magnet.fit(
    X, y, epochs=1000, validation_data=(X_val, y_val))

for name, model in (("traditional", model_traditional),
                    ("MAGNET", model_magnet)):
    acc = [np.mean((model.predict(A) > 0.5) == b)
           for A, b in ((X, y), (X_val, y_val))]
    print(f"{name:12s} accuracy  training {acc[0]:.4f}"
          f"  validation {acc[1]:.4f}")

# The scale of the loss varied, 100 epochs each
for s in [0.5, 1.0, 1.5, 2.0]:
    model = Sequential([Dense(2, 8), ReLU(),
                        Dense(8, 8), Fi(),
                        Dense(8, 1), Fi()])
    model.compile(loss=InfidelityLoss(S=s), optimizer=SGD(lr=0.01))
    model.fit(X, y, epochs=100)
    print(f"loss scale S = {s}: training accuracy"
          f" {np.mean((model.predict(X) > 0.5) == y):.4f}")
