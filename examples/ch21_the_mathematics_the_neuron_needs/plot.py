# Draws the figure of Chapter 21: characteristics.png (and _bw).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.magnet import fi, fj, hi, hj

Phi = np.linspace(-1.2, 1.2, 400)          # S = 1, z0 = 0, so z = Phi
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(Phi, fi(Phi), color=P["gn"], lw=2.2, label="$f_i$ (fidelity)")
    a.plot(Phi, hi(Phi), "--", color=P["std"], lw=2, label="$h_i$ (relevance)")
    a.set_title("(a) Estimating: bounded", fontsize=10)
    a.set_ylim(-1.1, 1.1)
    b.plot(Phi, fj(Phi), color=P["gn"], lw=2.2, label="$f_j$ (infidelity)")
    b.plot(Phi, hj(Phi), "--", color=P["std"], lw=2, label="$h_j$ (irrelevance)")
    b.plot(Phi, fj(Phi) - fi(Phi), ":", color=P["true"], lw=1.6, label="$RE = f_j - f_i$")
    b.set_title("(b) Quantifying: unbounded", fontsize=10)
    for ax in (a, b):
        ax.axhline(0, color=P["true"], lw=0.5); ax.axvline(0, color=P["true"], lw=0.5)
        ax.set_xlabel("uncertainty $\\Phi = (z - z_0)/S$")
        ax.legend(fontsize=8, frameon=False)
    tidy(a, b); save(fig, "characteristics", P)
