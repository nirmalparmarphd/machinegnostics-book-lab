import numpy as np
from machinegnostics.magnet import (Sequential, Dense, Fi,
                                    InfidelityLoss, Adam)

# The same 200 points and the same rule
rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (200, 2))
y = ((X[:, 0] * X[:, 1]) > 0).astype(float).reshape(-1, 1)

model = Sequential([Dense(2, 8), Fi(), Dense(8, 1), Fi()])
model.compile(loss=InfidelityLoss(), optimizer=Adam(learning_rate=0.01))
history = model.fit(X, y, epochs=300, batch_size=200)  # 4 steps inside
p = np.asarray(model.predict(X))

print("final loss:", round(history["loss"][-1], 4))
print("accuracy:", np.mean((p > 0.5) == y))
