# Draws the figure of Chapter 24: losses.png (and losses_bw.png).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.magnet import (Dense, Adam, MSE, Fi, Sequential, configure,
                                    InfidelityLoss, FidelityLoss, RSSLoss, ISSLoss,
                                    ResidualEntropyLoss)

configure(device='cpu', omp_threads=1, mkl_threads=1)
np.random.seed(42)
X = np.linspace(0, 4 * np.pi, 500).reshape(-1, 1)
y = (np.sin(X).ravel() + 0.25 * np.sin(5 * X).ravel()
     + np.random.normal(0, 0.1, size=X.shape[0])).reshape(-1, 1)
names, mse, fits = [], [], []
for loss in [InfidelityLoss(), FidelityLoss(), RSSLoss(), ISSLoss(), ResidualEntropyLoss()]:
    m = Sequential([Dense(1, 8), Fi(), Dense(8, 16), Fi(), Dense(16, 16), Fi(),
                    Dense(16, 8), Fi(), Dense(8, 1)])
    m.compile(optimizer=Adam(learning_rate=0.01), loss=loss)
    m.fit(X, y, epochs=1000)
    p = np.asarray(m.predict(X))
    names.append(loss.__class__.__name__.replace("Loss", "")); mse.append(np.mean((p - y) ** 2)); fits.append(p)

Phi = np.linspace(-1, 1, 400)
f_i, f_j, h_i, h_j = 1 / np.cosh(2 * Phi), np.cosh(2 * Phi), np.tanh(2 * Phi), np.sinh(2 * Phi)
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for v, lab, ls, c in ((f_j, "infidelity $f_j$", "-", P["gn"]), (f_i, "fidelity $f_i$", "--", P["gn"]),
                          (h_i**2, "RSS term $h_i^2$", "-", P["std"]), (h_j**2, "ISS term $h_j^2$", "--", P["std"]),
                          (f_j - f_i, "residual entropy $f_j - f_i$", ":", P["true"])):
        a.plot(Phi, v, ls, color=c, lw=2, label=lab)
    a.set_ylim(0, 4); a.set_xlabel("uncertainty of an output $\\Phi = (\\hat y - y)/S$")
    a.set_ylabel("term per output"); a.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.38))
    a.set_title("(a) What each loss adds up", fontsize=10)
    b.barh(names[::-1], mse[::-1], color=P["gn"])
    for i, v in enumerate(mse[::-1]):
        b.text(v + 0.0003, i, f"{v:.4f}", va="center", fontsize=8)
    b.set_xlabel("mean squared error of the fit"); b.set_xlim(0, max(mse) * 1.25)
    b.set_title("(b) The wave fitted with each loss", fontsize=10)
    tidy(a, b); save(fig, "losses", P)
