import numpy as np
from machinegnostics.magnet import (Dense, Adam, MSE, Fi, Sequential,
                                    configure, Tensor, InfidelityLoss,
                                    FidelityLoss, RSSLoss, ISSLoss,
                                    ResidualEntropyLoss)

# setting for M5 Macbook Pro
# this could be different depending on the device used
configure(device='cpu',
          omp_threads=1,
          mkl_threads=1)

# Part A: the five losses on four outputs, against their formulas
y_true = np.array([[0.0], [1.0], [0.5], [2.0]])
y_pred = np.array([[0.1], [0.7], [0.5], [3.0]])
Phi = (y_pred - y_true) / 1.0          # loss scale S = 1
f_i, f_j = 1 / np.cosh(2 * Phi), np.cosh(2 * Phi)
h_i, h_j = np.tanh(2 * Phi), np.sinh(2 * Phi)
formulas = {"InfidelityLoss": np.mean(f_j),
            "FidelityLoss": np.mean(f_i),
            "RSSLoss": np.sum(h_i**2),
            "ISSLoss": np.sum(h_j**2),
            "ResidualEntropyLoss": np.mean(f_j - f_i)}
for L in (InfidelityLoss, FidelityLoss, RSSLoss, ISSLoss,
          ResidualEntropyLoss):
    value = np.ravel(L(S=1)(Tensor(y_pred), Tensor(y_true)).data)[0]
    print(f"{L.__name__:20s} {value:8.4f}"
          f"  formula {formulas[L.__name__]:8.4f}")

# Part B: the wave of Chapter 25, fitted with each loss
np.random.seed(42)
X_wave = np.linspace(0, 4 * np.pi, 500).reshape(-1, 1)
y_wave = (np.sin(X_wave).ravel() + 0.25 * np.sin(5 * X_wave).ravel()
          + np.random.normal(0, 0.1, size=X_wave.shape[0]))

LOSS = [InfidelityLoss(), FidelityLoss(), RSSLoss(), ISSLoss(),
        ResidualEntropyLoss()]
LR = 0.01
EPOCHS = 1000

for loss in LOSS:
    model = Sequential([
        Dense(1, 8), Fi(),
        Dense(8, 16), Fi(),
        Dense(16, 16), Fi(),
        Dense(16, 8), Fi(),
        Dense(8, 1)
    ])
    model.compile(optimizer=Adam(learning_rate=LR), loss=loss)
    history = model.fit(X_wave, y_wave.reshape(-1, 1), epochs=EPOCHS)
    loss_value = model.evaluate(X_wave, y_wave.reshape(-1, 1))
    y_pred = model.predict(X_wave)
    mse_value = MSE()(y_wave.reshape(-1, 1), y_pred)
    print(f"{loss.__class__.__name__:20s} final loss {loss_value:8.4f}"
          f"  MSE {float(np.ravel(mse_value.data)[0]):.4f}")
