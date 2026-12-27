import numpy as np, warnings
warnings.filterwarnings("ignore")
from machinegnostics.magcal import IntervalAnalysis

data = np.array([-13.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

ia = IntervalAnalysis(verbose=False, n_points=20)
ia.fit(data)
r = ia.results()
for key, value in r.items():
    print(f"{key:4s} {value:8.2f}")
