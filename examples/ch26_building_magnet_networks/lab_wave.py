# A noisy wave: a traditional network and a MAGNET network.
# The model code is that of the working paper's experiments.
import numpy as np
from machinegnostics.magnet import (Dense, InfidelityLoss, MSE, Adam,
                                    ReLU, Tanh, Fi, Sequential,
                                    configure)
from machinegnostics.metrics import r2_score

# setting for M5 Macbook Pro
# this could be different depending on the device used
configure(device='cpu',
          omp_threads=1,
          mkl_threads=1)

def wave(x):
    return np.sin(x) + 0.25 * np.sin(5 * x)

np.random.seed(42)
X_wave = np.linspace(0, 4 * np.pi, 500).reshape(-1, 1)
Y_wave = wave(X_wave) + np.random.normal(0, 0.1, size=(500, 1))
X_wave_val = np.linspace(0, 4 * np.pi, 100).reshape(-1, 1)
Y_wave_val = wave(X_wave_val) + np.random.normal(0, 0.3, size=(100, 1))

# traditional network: ReLU and tanh, MSE loss
model_reg = Sequential([
    Dense(1, 8), ReLU(),
    Dense(8, 16), ReLU(),
    Dense(16, 16), Tanh(),
    Dense(16, 8), Tanh(),
    Dense(8, 1)
])
model_reg.compile(optimizer=Adam(learning_rate=0.001), loss=MSE())
history_reg = model_reg.fit(
    X_wave, Y_wave, epochs=1000,
    validation_data=(X_wave_val, Y_wave_val))

# MAGNET network: Fi activations, infidelity loss
model_magnet_reg = Sequential([
    Dense(1, 8), Fi(),
    Dense(8, 16), Fi(),
    Dense(16, 16), Fi(),
    Dense(16, 8), Fi(),
    Dense(8, 1)
])
model_magnet_reg.compile(optimizer=Adam(learning_rate=0.001),
                         loss=InfidelityLoss())
history_magnet_reg = model_magnet_reg.fit(
    X_wave, Y_wave, epochs=1000,
    validation_data=(X_wave_val, Y_wave_val))

for name, model in (("traditional", model_reg),
                    ("MAGNET", model_magnet_reg)):
    for split, A, b in (("training", X_wave, Y_wave),
                        ("validation", X_wave_val, Y_wave_val)):
        p = model.predict(A)
        print(f"{name:12s} {split:10s}  MSE {np.mean((p - b)**2):.4f}"
              f"  R2 {float(r2_score(b, p)):.4f}")
