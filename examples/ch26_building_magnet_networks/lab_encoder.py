# The 8-3-8 encoder: a traditional and a MAGNET autoencoder.
# The model code is that of the working paper's experiments.
import numpy as np
from machinegnostics.magnet import (Dense, SGD, InfidelityLoss, MSE,
                                    Sigmoid, Fi, Sequential, configure)

# setting for M5 Macbook Pro
# this could be different depending on the device used
configure(device='cpu',
          omp_threads=1,
          mkl_threads=1)

X = np.eye(8)                  # eight one-hot inputs
y = X                          # each input is its own target

encoder_traditional = Sequential([Dense(8, 3),
                                  Dense(3, 8), Sigmoid()])
encoder_traditional.compile(optimizer=SGD(learning_rate=0.1),
                            loss=MSE())
history_traditional = encoder_traditional.fit(X, y, epochs=1000)

encoder_magnet = Sequential([Dense(8, 3),
                             Dense(3, 8), Fi()])
encoder_magnet.compile(optimizer=SGD(learning_rate=0.1),
                       loss=InfidelityLoss(0.5))
history_magnet = encoder_magnet.fit(X, y, epochs=1000)

for name, enc in (("traditional", encoder_traditional),
                  ("MAGNET", encoder_magnet)):
    mse = np.mean((enc.predict(X) - y) ** 2)
    latent = np.asarray(enc.layers[0](X, training=False))
    ranges = latent.max(axis=0) - latent.min(axis=0)
    print(f"{name:12s} reconstruction MSE {mse:.3e}"
          f"  latent ranges {np.round(ranges, 2)}")
