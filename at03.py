import pandas as pd, joblib

th = joblib.load("model.pkl")["threshold"]
te = pd.read_csv("data/test_scores.csv", parse_dates=["datetime"])
f = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
f = f[f.datetime >= "2015-11-02"][["machineID", "datetime"]].drop_duplicates()

al = te[te.risk >= th].copy()
al["day"] = al.datetime.dt.date
rank = al.groupby(["day", "machineID"]).risk.max().reset_index()
rank = rank.sort_values(["day", "risk"], ascending=[True, False])

rows = []
for hours in [2, 4, 8, 16]:
    sel = rank.groupby("day").head(hours // 2)
    done = al.merge(sel[["day", "machineID"]], on=["day", "machineID"])
    caught = sum(((done.machineID == m) & (done.datetime < d)
                  & (done.datetime >= d - pd.Timedelta("24h"))).any()
                 for m, d in zip(f.machineID, f.datetime))
    rows.append({"tech_hours_per_day": hours, "inspections": len(sel),
                 "failures_covered": caught, "missed": len(f) - caught})

res = pd.DataFrame(rows)
res.to_csv("at03_results.csv", index=False)
print(res.to_string(index=False))