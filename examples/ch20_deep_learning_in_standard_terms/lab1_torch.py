import numpy as np
import torch
import torch.nn as nn

# 200 points in a square; class 1 when x1 and x2 have the same sign
rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (200, 2))
y = ((X[:, 0] * X[:, 1]) > 0).astype(float).reshape(-1, 1)

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(),
                    nn.Linear(8, 1), nn.Sigmoid())
optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
loss_fn = nn.BCELoss()
xt = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(y, dtype=torch.float32)

for epoch in range(300):
    optimizer.zero_grad()              # clear the old gradients
    loss = loss_fn(net(xt), yt)        # forward pass and loss
    loss.backward()                    # backward pass
    optimizer.step()                   # update the weights

p = net(xt).detach().numpy()
print("final loss:", round(loss.item(), 4))
print("accuracy:", np.mean((p > 0.5) == y))
