# Draws the figure of Chapter 23: scale_gate.png (and _bw).
import sys, numpy as np
sys.path.insert(0, "..")
from mgplot import plt, COLOUR, GREY, tidy, save
from machinegnostics.magnet import Fi

r = np.linspace(-6, 6, 400)
S = 2 / (1 + np.exp(-r))
check = [np.ravel(Fi(initial_S=s).effective_S.data)[0] for s in (0.2, 0.5, 1, 1.5, 1.8)]
raw = [np.ravel(Fi(initial_S=s).S.data)[0] for s in (0.2, 0.5, 1, 1.5, 1.8)]
for P in (COLOUR, GREY):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(r, S, color=P["gn"], lw=2.2, label="$S = 2\\sigma(S_{raw})$")
    a.plot(raw, check, "o", color=P["std"], ms=6, label="Fi(initial_S=...)")
    for y in (0, 2):
        a.axhline(y, color=P["true"], ls=":", lw=0.8)
    a.set_xlabel("raw value $S_{raw}$"); a.set_ylabel("scale $S$")
    a.set_title("(a) The gate keeps $S$ between 0 and 2", fontsize=10)
    b.plot(S, 1 - S / 2, color=P["gn"], lw=2.2, label="gate term $g = 1 - S/2$")
    b.plot(S, S * (1 - S / 2), "--", color=P["std"], lw=2, label="$\\partial S/\\partial S_{raw} = S(1 - S/2)$")
    b.set_xlabel("scale $S$"); b.set_title("(b) The factors of the gradient", fontsize=10)
    for ax in (a, b):
        ax.legend(fontsize=8, frameon=False)
    tidy(a, b); save(fig, "scale_gate", P)
