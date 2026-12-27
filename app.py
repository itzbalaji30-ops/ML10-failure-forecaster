import pandas as pd, numpy as np, joblib, os
import streamlit as st

@st.cache_resource
def load():
    d = pd.read_csv("data/test_scores.csv", parse_dates=["datetime"])
    return d, joblib.load("model.pkl")

df, b = load()
X, th, model = b["features"], b["threshold"], b["model"]

st.title("Workshop Machine Failure Forecaster")
st.caption("Offline replay. Inspection advice only; synthetic data.")

day = st.sidebar.date_input("Date", df.datetime.min().date(),
        min_value=df.datetime.min().date(), max_value=df.datetime.max().date())
hour = st.sidebar.slider("Hour", 0, 23, 12)
tech = st.sidebar.slider("Technician hours", 0, 40, 8)
per = st.sidebar.number_input("Hours per inspection", 1, 8, 2)

now = df[df.datetime == pd.Timestamp(day) + pd.Timedelta(hours=hour)]
al = now[now.risk >= th].sort_values("risk", ascending=False).copy()
slots = int(tech // per)
al["action"] = ["Inspect" if i < slots else "Waiting" for i in range(len(al))]

c1, c2, c3 = st.columns(3)
c1.metric("Alerts", len(al))
c2.metric("Can inspect", min(slots, len(al)))
c3.metric("Not covered", max(len(al) - slots, 0))

if al.empty:
    st.info("No alerts at this time. This does not guarantee no failure.")
else:
    trees = np.array([t.predict_proba(al[X].values)[:, 1] for t in model.estimators_])
    al["uncertainty"] = trees.std(axis=0)
    ok = df[df.label == 0][X]
    z = (al[X] - ok.mean()) / ok.std()
    al["key_factors"] = [", ".join(r.abs().nlargest(3).index) for _, r in z.iterrows()]
    al["window"] = "within 24h"
    st.dataframe(al[["machineID", "risk", "uncertainty", "window",
                     "key_factors", "action"]], hide_index=True)

    st.subheader("Human override")
    m = st.selectbox("Machine", al.machineID)
    decision = st.radio("Decision", ["Inspect", "Skip"])
    reason = st.text_input("Reason")
    if st.button("Save") and reason:
        pd.DataFrame([{"saved_at": pd.Timestamp.now(), "replay_time": now.datetime.iloc[0],
                       "machineID": m, "decision": decision, "reason": reason}]).to_csv(
            "audit_log.csv", mode="a", index=False,
            header=not os.path.exists("audit_log.csv"))
        st.success("Saved to audit log")
st.subheader("Machine applicability check")
hist = set(pd.read_csv("data/history.csv").machineID)
mid = st.number_input("Machine ID", 1, 999, 1)
if mid not in df.machineID.values:
    st.warning("Unknown machine: no sensor or failure history. Model does not apply. Follow normal inspection schedule.")
elif mid not in hist:
    st.warning("No failure history in training data: treat risk score with caution.")
else:
    st.info("Failure history available. Score is still not a certainty.")
st.subheader("Trends: last 72 hours")
end = pd.Timestamp(day) + pd.Timedelta(hours=hour)
g = df[(df.machineID == mid) & (df.datetime <= end)
       & (df.datetime > end - pd.Timedelta("72h"))].set_index("datetime")
if g.empty:
    st.info("No data for this machine and time.")
else:
    st.caption("Risk score")
    st.line_chart(g["risk"])
    st.caption("Vibration")
    st.line_chart(g["vibration"])

st.subheader("Technician hours vs missed failures")
st.bar_chart(pd.read_csv("at03_results.csv"), x="tech_hours_per_day", y="missed")