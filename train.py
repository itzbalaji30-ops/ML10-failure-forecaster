import pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve

df = pd.read_csv("data/prepared.csv", parse_dates=["datetime"])
X = ["volt", "rotate", "pressure", "vibration", "volt_24h", "rotate_24h",
     "pressure_24h", "vibration_24h", "err_24h", "age", "hrs_since_maint"]

# time split with 24h gaps
gap = pd.Timedelta("24h")
a, b = pd.Timestamp("2015-09-01"), pd.Timestamp("2015-11-01")
tr = df[df.datetime < a - gap]
va = df[(df.datetime >= a) & (df.datetime < b - gap)]
te = df[df.datetime >= b].copy()

fails = pd.read_csv("data/raw/PdM_failures.csv", parse_dates=["datetime"])
fails = fails[fails.datetime >= b + gap][["machineID", "datetime"]].drop_duplicates()
days = te.datetime.dt.date.nunique()

def evaluate(name, va_score, te_score):
    p, r, th = precision_recall_curve(va.label, va_score)
    f1 = 2 * p * r / (p + r + 1e-9)
    t = th[f1[:-1].argmax()]          # threshold from validation only
    pred = te_score >= t
    tp = (pred & (te.label == 1)).sum()
    alerts = te[pred]
    caught = sum(((alerts.machineID == m) & (alerts.datetime >= d - gap)
                  & (alerts.datetime < d)).any()
                 for m, d in zip(fails.machineID, fails.datetime))
    fa = te[pred & (te.label == 0)]
    fa_day = len(fa.assign(day=fa.datetime.dt.date)[["machineID", "day"]].drop_duplicates()) / days
    print(f"{name}: precision={tp / max(pred.sum(), 1):.2f} recall={tp / te.label.sum():.2f} "
          f"failures_caught={caught}/{len(fails)} false_alarms/day={fa_day:.2f}")
    return t

evaluate("Usage-age baseline", va.hrs_since_maint, te.hrs_since_maint)

models = {
    "Logistic": make_pipeline(StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=1000)),
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=12,
                min_samples_leaf=20, class_weight="balanced_subsample",
                n_jobs=-1, random_state=42),
}
for name, mod in models.items():
    mod.fit(tr[X], tr.label)
    score = mod.predict_proba(te[X])[:, 1]
    t = evaluate(name, mod.predict_proba(va[X])[:, 1], score)

# save RandomForest for dashboard
te["risk"] = score
te.to_csv("data/test_scores.csv", index=False)
joblib.dump({"model": models["RandomForest"], "features": X, "threshold": float(t)},
            "model.pkl")
print("Saved model.pkl")