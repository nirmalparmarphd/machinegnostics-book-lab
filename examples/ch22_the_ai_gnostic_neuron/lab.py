# Logic gates with a traditional neuron and a gnostic neuron.
# The model code is that of the working paper's experiments.
import numpy as np
from machinegnostics.magnet import (Dense, SGD, InfidelityLoss, MSE,
                                    Sigmoid, Fi, Sequential, configure)

# setting for M5 Macbook Pro
# this could be different depending on the device used
configure(device='cpu',
          omp_threads=1,
          mkl_threads=1)

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
gates = {"AND": [[0], [0], [0], [1]],
         "OR": [[0], [1], [1], [1]],
         "XOR": [[0], [1], [1], [0]]}

LEARNING_RATE = 0.05
EPOCHS = 1000

for name, y in gates.items():
    # traditional neuron: Dense layer + Sigmoid activation, MSE loss
    model = Sequential([Dense(2, 1), Sigmoid()])
    model.compile(loss=MSE(), optimizer=SGD(lr=LEARNING_RATE))
    history = model.fit(X, y, epochs=EPOCHS)
    pred = model.predict(X)
    print(f"{name:3s} traditional  accuracy "
          f"{(pred.round(0) == y).mean()}"
          f"  predictions {pred.round(0).ravel()}"
          f"  loss {history['loss'][-1]:.4f}")

    # gnostic neuron: Dense layer + Fi activation, infidelity loss
    gn_model = Sequential([Dense(2, 1), Fi()])
    gn_model.compile(loss=InfidelityLoss(0.45),  # the loss's own scale
                     optimizer=SGD(lr=LEARNING_RATE))
    gn_history = gn_model.fit(X, y, epochs=EPOCHS)
    gn_pred = gn_model.predict(X)
    fi = gn_model.layers[1]                      # the Fi activation
    print(f"{name:3s} gnostic      accuracy "
          f"{(gn_pred.round(0) == y).mean()}"
          f"  predictions {gn_pred.round(0).ravel()}"
          f"  loss {gn_history['loss'][-1]:.4f}")
    print(f"    learned by the neuron: S = "
          f"{np.ravel(fi.effective_S.data)[0]:.3f},"
          f" z0 = {np.ravel(fi.z0.data)[0]:.3f}")

# The scale of the loss, varied for XOR (the neuron learns its own S)
y = np.array([[0], [1], [1], [0]])
for s in [0.5, 1.0, 1.5, 2.0]:
    model_magnet = Sequential([Dense(2, 1), Fi()])
    model_magnet.compile(loss=InfidelityLoss(S=s),
                         optimizer=SGD(lr=0.01))
    model_magnet.fit(np.array(X), y, epochs=EPOCHS)
    accuracy = np.mean((model_magnet.predict(np.array(X)) > 0.5) == y)
    loss = model_magnet.evaluate(np.array(X), y)
    print(f"loss scale S = {s}: accuracy {accuracy}, loss {loss:.4f}")
