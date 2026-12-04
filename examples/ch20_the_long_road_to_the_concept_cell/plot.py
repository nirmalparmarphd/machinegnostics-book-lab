# Draws the figure of Chapter 20: responses.png (and responses_bw.png).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.magnet import fi

z = np.linspace(-3, 3, 400)
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    a.plot(z, 1 / (1 + np.exp(-z)), color=P["std"], lw=2.2, label="sigmoid")
    a.plot(z, np.tanh(z), "--", color=P["std"], lw=1.6, label="tanh")
    a.plot(z, np.maximum(z, 0) / 3, ":", color=P["true"], lw=1.6, label="ReLU (scaled)")
    a.set_title("(a) Standard activations rise across the range", fontsize=10)
    for S, ls in ((0.5, "-"), (1.0, "--"), (2.0, ":")):
        b.plot(z, fi(z, S=S, z0=0.0), ls, color=P["gn"], lw=2.2, label=f"$f_i$, $S={S}$")
    b.axvline(0, color=P["true"], lw=0.6)
    b.text(0.05, 0.03, "concept\ncentre $z_0$", fontsize=8)
    b.set_title("(b) The gnostic activation peaks at the concept", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("input $z$"); ax.set_ylabel("response"); ax.legend(fontsize=8, frameon=False)
    tidy(a, b); save(fig, "responses", P)
