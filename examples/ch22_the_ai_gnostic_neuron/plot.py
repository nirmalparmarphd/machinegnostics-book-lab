# Draws the figure of Chapter 22: gates.png (and gates_bw.png),
# from the same models as lab.py.
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.magnet import (Dense, SGD, InfidelityLoss, MSE,
                                    Sigmoid, Fi, Sequential, configure)

configure(device='cpu', omp_threads=1, mkl_threads=1)
X = [[0, 0], [0, 1], [1, 0], [1, 1]]
gates = {"AND": [[0], [0], [0], [1]], "OR": [[0], [1], [1], [1]], "XOR": [[0], [1], [1], [0]]}
models, gn_hist = {}, {}
for name, y in gates.items():
    m = Sequential([Dense(2, 1), Sigmoid()])
    m.compile(loss=MSE(), optimizer=SGD(lr=0.05)); m.fit(X, y, epochs=1000)
    g = Sequential([Dense(2, 1), Fi()])
    g.compile(loss=InfidelityLoss(0.45), optimizer=SGD(lr=0.05))
    gn_hist[name] = g.fit(X, y, epochs=1000)["loss"]
    models[name] = (m, g)
sweep = {}
for s in [0.5, 1.0, 1.5, 2.0]:
    mm = Sequential([Dense(2, 1), Fi()])
    mm.compile(loss=InfidelityLoss(S=s), optimizer=SGD(lr=0.01))
    sweep[s] = mm.fit(np.array(X), np.array(gates["XOR"]), epochs=1000)["loss"]

u = np.linspace(-0.25, 1.25, 121)
gx, gy = np.meshgrid(u, u)
grid = np.c_[gx.ravel(), gy.ravel()]
Xa, ya = np.array(X), np.array(gates["XOR"]).ravel()
for P in (COLOUR, GREY):
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.4))
    for a, k, title in ((ax[0, 0], 0, "(a) Traditional neuron on XOR"), (ax[0, 1], 1, "(b) Gnostic neuron on XOR")):
        out = np.asarray(models["XOR"][k].predict(grid)).reshape(gx.shape)
        cs = a.contourf(gx, gy, out, levels=np.linspace(0, 1, 11), cmap="Greys" if P is GREY else "BuGn")
        a.contour(gx, gy, out, levels=[0.5], colors=P["true"], linewidths=1.2)
        a.scatter(Xa[ya == 1, 0], Xa[ya == 1, 1], s=70, color=P["gn"], edgecolor="black", zorder=3, label="output 1")
        a.scatter(Xa[ya == 0, 0], Xa[ya == 0, 1], s=70, color="white", edgecolor="black", zorder=3, label="output 0")
        a.set_title(title, fontsize=10); a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$"); a.set_aspect("equal")
        fig.colorbar(cs, ax=a, shrink=0.8, label="neuron output")
    ax[0, 0].legend(fontsize=8, loc="center", framealpha=0.9)
    for (name, h), ls in zip(gn_hist.items(), ("-", "--", ":")):
        ax[1, 0].plot(h, ls, color=P["gn"], lw=2, label=name)
    ax[1, 0].set_title("(c) Gnostic neurons: infidelity loss", fontsize=10)
    for (s, h), ls in zip(sweep.items(), ("-", "--", "-.", ":")):
        ax[1, 1].plot(h, ls, color=P["std"] if s > 1 else P["gn"], lw=2, label=f"loss scale $S={s}$")
    ax[1, 1].set_title("(d) XOR: the scale of the loss varied", fontsize=10)
    for a in ax[1]:
        a.set_xlabel("epoch"); a.set_ylabel("infidelity loss"); a.set_ylim(0.9, 3)
        a.axhline(1, color=P["true"], ls=":", lw=0.8); a.legend(fontsize=8, frameon=False)
    tidy(*ax[1]); save(fig, "gates", P)
