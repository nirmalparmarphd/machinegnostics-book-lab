import numpy as np, warnings
warnings.filterwarnings("ignore")
from machinegnostics.magcal import EGDF, ELDF

# Ten readings, one of them an outlier (80.0)
with_outlier = np.array([49.2, 50.8, 50.1, 49.6, 51.0,
                         50.4, 48.9, 50.6, 80.0, 49.9])
without_outlier = np.delete(with_outlier, 8)

for label, data in [("with outlier   ", with_outlier),
                    ("without outlier", without_outlier)]:
    # Global estimate: LB, UB and S_global are optimised together
    egdf = EGDF()
    egdf.fit(data)
    p = egdf.params
    z0 = egdf.results()['z0']
    print(f"EGDF {label}: z0 {z0:.2f}  S_global {p['S_global']:.3f}")
    print(f"  data bounds DLB {p['DLB']:.2f} DUB {p['DUB']:.2f}"
          f"  probable bounds LB {p['LB']:.2f} UB {p['UB']:.2f}")

    # Local estimate: S_local is calculated from the readings
    eldf = ELDF()
    eldf.fit(data)
    z0, s = eldf.results()['z0'], eldf.params['S_local']
    print(f"ELDF {label}: z0 {z0:.2f}  S_local {s:.3f}")
