import pandas as pd, numpy as np

d = pd.read_csv("data/prepared.csv")
r = d[d.hrs_since_maint == 0]
ok = len(r) > 0 and np.allclose(r.vibration_24h, r.vibration)
print("Maintenance boundaries checked:", len(r))
print("AT-01", "PASS" if ok else "FAIL")