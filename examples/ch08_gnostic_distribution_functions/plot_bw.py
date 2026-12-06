# Greyscale versions of the four library plots of Chapter 8 (egdf_plot_bw.png,
# eldf_plot_bw.png, qgdf_plot_bw.png, qldf_plot_bw.png), redrawn from the same
# fits with line styles in place of colours. The colour edition uses the
# library's own plot().
import sys, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, "..")
from mgplot import plt, GREY, save, gdf_bounds
from machinegnostics.magcal import EGDF, ELDF, QGDF, QLDF

data = np.array([49.2, 50.8, 50.1, 49.6, 51.0, 50.4, 48.9, 50.6, 80.0, 49.9])
for cls in (EGDF, ELDF, QGDF, QLDF):
    g = cls(verbose=False, flush=False)
    g.fit(data)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    gdf_bounds(ax, g, cls.__name__, GREY)
    save(fig, f"{cls.__name__.lower()}_plot", GREY)
