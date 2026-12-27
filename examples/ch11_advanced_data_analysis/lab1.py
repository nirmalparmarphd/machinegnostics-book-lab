import numpy as np, warnings
warnings.filterwarnings("ignore")
from machinegnostics.magcal import (EGDF, ELDF, QLDF, DataHomogeneity,
    DataMembership, DataCluster, ClusterAnalysis, IntervalAnalysis,
    DataIntervals)

data = np.array([-13.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# 1. Is the sample homogeneous? (see Gnostic data tests)
egdf = EGDF(verbose=False)
egdf.fit(data)
print("homogeneous:",
      DataHomogeneity(gdf=egdf, verbose=False).fit(plot=False))

# 2. Sample bounds
member = DataMembership(gdf=egdf, verbose=False)
lsb, usb = member.fit()
print("sample bounds LSB, USB:",
      round(float(lsb), 2), round(float(usb), 2))

# 3. Cluster bounds, from a fitted distribution
eldf = ELDF(verbose=False)
eldf.fit(data)
clb, cub = DataCluster(gdf=eldf, verbose=False).fit()
print("cluster ELDF LCB, UCB:",
      round(float(clb), 2), round(float(cub), 2))

qldf = QLDF(verbose=False)
qldf.fit(data)
clb, cub = DataCluster(gdf=qldf, verbose=False).fit()
print("cluster QLDF LCB, UCB:",
      round(float(clb), 2), round(float(cub), 2))

# 4. Cluster bounds, from the raw data
ca = ClusterAnalysis(verbose=False, flush=False)
clb, cub = ca.fit(data)
print("ClusterAnalysis LCB, UCB:",
      round(float(clb), 2), round(float(cub), 2))

# 5. Interval analysis, from the raw data
ia = IntervalAnalysis(verbose=False, n_points=20)
ia.fit(data)
r = ia.results()
print("IntervalAnalysis typical ZL, ZU:",
      round(r["ZL"], 2), round(r["ZU"], 2))
print("IntervalAnalysis tolerance Z0L, Z0, Z0U:",
      round(r["Z0L"], 2), round(r["Z0"], 2), round(r["Z0U"], 2))
print("IntervalAnalysis probable LB, UB:",
      round(r["LB"], 2), round(r["UB"], 2))
print("IntervalAnalysis sample LSB, USB:",
      round(r["LSB"], 2), round(r["USB"], 2))

# 6. Data intervals, from a fitted distribution
di = DataIntervals(gdf=eldf)
di.fit()
d = di.results()
print("DataIntervals typical ZL, ZU:",
      round(d["ZL"], 2), round(d["ZU"], 2))
print("DataIntervals tolerance Z0L, Z0U:",
      round(d["Z0L"], 2), round(d["Z0U"], 2))
