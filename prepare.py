import pandas as pd

def load(name):
    df = pd.read_csv(f"data/raw/PdM_{name}.csv")
    if "datetime" in df:
        df["datetime"] = pd.to_datetime(df["datetime"])
    return df

t = load("telemetry").sort_values(["machineID", "datetime"])
f, m, e = load("failures"), load("maint"), load("errors")
key = ["machineID", "datetime"]

# past 24h sensor averages
for c in ["volt", "rotate", "pressure", "vibration"]:
    t[c + "_24h"] = t.groupby("machineID")[c].transform(lambda s: s.rolling(24).mean())

# errors in past 24h
ec = e.groupby(key).size().rename("err").reset_index()
t = t.merge(ec, on=key, how="left").fillna({"err": 0})
t["err_24h"] = t.groupby("machineID")["err"].transform(lambda s: s.rolling(24, min_periods=1).sum())

t = t.merge(load("machines"), on="machineID").sort_values("datetime")

# hours since last maintenance
mt = m[key].drop_duplicates().assign(last_maint=lambda d: d["datetime"]).sort_values("datetime")
t = pd.merge_asof(t, mt, on="datetime", by="machineID")
t["hrs_since_maint"] = (t["datetime"] - t["last_maint"]).dt.total_seconds() / 3600
g = t.sort_values(["machineID", "datetime"]).groupby(["machineID", "last_maint"], dropna=False)
for c in ["volt", "rotate", "pressure", "vibration"]:
    t[c + "_24h"] = g[c].transform(lambda s: s.rolling(24, min_periods=1).mean())
# label: failure within next 24h
ft = f[key].drop_duplicates().assign(next_fail=lambda d: d["datetime"]).sort_values("datetime")
t = pd.merge_asof(t, ft, on="datetime", by="machineID",
                  direction="forward", allow_exact_matches=False)
t["label"] = ((t["next_fail"] - t["datetime"]) <= pd.Timedelta("24h")).astype(int)

# drop failure-time rows and last 24h (future unknown)
t = t.merge(f[key].drop_duplicates(), on=key, how="left", indicator=True)
t = t[(t["_merge"] == "left_only") & (t["datetime"] <= t["datetime"].max() - pd.Timedelta("24h"))]

t = t.drop(columns=["_merge", "last_maint", "next_fail", "err"]).dropna()
t.to_csv("data/prepared.csv", index=False)
print(t.shape)
print(t["label"].value_counts())