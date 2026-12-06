# Draws the figures of Chapter 19: two_networks.png and autograd.png
# (and their _bw versions), from the same code as the labs.
import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from matplotlib.colors import ListedColormap
from machinegnostics.magnet import (Sequential, Dense, Fi, InfidelityLoss,
                                    Adam, configure, Tensor)

rng = np.random.default_rng(1)
X = rng.uniform(-1, 1, (200, 2))
y = ((X[:, 0] * X[:, 1]) > 0).astype(float).reshape(-1, 1)

# PyTorch network (lab1_torch.py), with the loss of every epoch
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1), nn.Sigmoid())
opt = torch.optim.Adam(net.parameters(), lr=0.01)
loss_fn = nn.BCELoss()
xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
torch_loss = []
for epoch in range(300):
    opt.zero_grad(); loss = loss_fn(net(xt), yt); loss.backward(); opt.step()
    torch_loss.append(loss.item())

# MAGNET network (lab1_magnet.py)
model = Sequential([Dense(2, 8), Fi(), Dense(8, 1), Fi()])
model.compile(loss=InfidelityLoss(), optimizer=Adam(learning_rate=0.01))
hist = model.fit(X, y, epochs=300, batch_size=200)

g = np.linspace(-1, 1, 200)
gx, gy = np.meshgrid(g, g)
grid = np.c_[gx.ravel(), gy.ravel()]
p_t = net(torch.tensor(grid, dtype=torch.float32)).detach().numpy().reshape(gx.shape)
p_m = np.asarray(model.predict(grid)).reshape(gx.shape)

# Autograd check (lab2.py) on a fine grid
configure(device="cpu", dtype="float64", seed=42)
zs = np.linspace(-2, 2, 401)
z = Tensor(zs, requires_grad=True)
fi = Fi(initial_S=0.8, initial_z0=0.0)
a = fi(z); a.sum().backward()
S = 0.8
f_i, h_i = 1 / np.cosh(2 * zs / S), np.tanh(2 * zs / S)

for P in (COLOUR, GREY):
    cmap = ListedColormap(["#FFFFFF", P["c3"]])
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.2))
    for ax, pr, title in ((axes[0, 0], p_t, "(a) PyTorch: ReLU and sigmoid, BCE loss"),
                          (axes[0, 1], p_m, "(b) MAGNET: Fi, infidelity loss")):
        ax.contourf(gx, gy, (pr > 0.5).astype(int), levels=[-0.5, 0.5, 1.5], cmap=cmap, alpha=0.45)
        ax.contour(gx, gy, pr, levels=[0.5], colors=P["gn"], linewidths=1.6)
        ax.scatter(X[y[:, 0] == 1, 0], X[y[:, 0] == 1, 1], s=14, color=P["gn"], label="class 1")
        ax.scatter(X[y[:, 0] == 0, 0], X[y[:, 0] == 0, 1], s=14, facecolor="none",
                   edgecolor=P["std"], label="class 0")
        ax.set_title(title, fontsize=10); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
        ax.set_aspect("equal")
    axes[0, 0].legend(fontsize=8, loc="lower left", framealpha=0.9)
    axes[1, 0].plot(torch_loss, color=P["std"], lw=2)
    axes[1, 0].set_title("(c) PyTorch loss (binary cross-entropy)", fontsize=10)
    axes[1, 1].plot(hist["loss"], color=P["gn"], lw=2)
    axes[1, 1].axhline(1, color=P["true"], ls=":", lw=1)
    axes[1, 1].set_title("(d) MAGNET loss (infidelity, lower bound 1)", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    tidy(*axes.ravel()); save(fig, "two_networks", P)

    fig, (l, r) = plt.subplots(1, 2, figsize=(10, 3.8))
    l.plot(zs, np.asarray(a.data), color=P["gn"], lw=2.2, label="$f_i$ from Fi()")
    l.set_title("(a) The activation, $z_0 = 0$, $S = 0.8$", fontsize=10)
    l.set_xlabel("input $z$"); l.set_ylabel("$f_i$"); l.legend(fontsize=8, frameon=False)
    r.plot(zs / S, -2 * f_i * h_i, color=P["std"], lw=4, alpha=0.5, label="formula $-2f_ih_i$")
    r.plot(zs[::16] / S, S * np.asarray(z.grad)[::16], "o", ms=4, color=P["gn"],
           label="torch autograd $\\times S$")
    r.axhline(0, color=P["true"], lw=0.6)
    r.set_title("(b) Its derivative in $\\Phi$: autograd and formula agree", fontsize=10)
    r.set_xlabel("uncertainty $\\Phi = z/S$"); r.set_ylabel("$df_i/d\\Phi$"); r.legend(fontsize=8, frameon=False)
    tidy(l, r); save(fig, "autograd", P)
