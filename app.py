"""Streamlit app: estimate 10-year heart-disease risk and explain it.
Run: streamlit run app.py   (after python train.py)
For education only. Not medical advice.
"""
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Heart Disease Risk Explainer", layout="centered")


@st.cache_resource
def load():
    bundle = joblib.load("model/chd_model.joblib")
    model = bundle["model"]
    prep, clf = model[:-1], model[-1]
    ref = pd.DataFrame(prep.transform(bundle["X_reference"]), columns=bundle["features"])
    return bundle, model, prep, shap.LinearExplainer(clf, ref)


bundle, model, prep, explainer = load()
ref = bundle["X_reference"]

st.title("Heart Disease Risk Explainer")
st.caption("Logistic Regression trained on the Framingham Heart Study data. "
           "For learning purposes only, not medical advice.")

c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age", 30, 75, 50)
    male = st.radio("Sex", ["Female", "Male"], horizontal=True) == "Male"
    sys_bp = st.slider("Systolic blood pressure (mmHg)", 90, 220, 130)
    dia_bp = st.slider("Diastolic blood pressure (mmHg)", 50, 140, 82)
    tot_chol = st.slider("Total cholesterol (mg/dL)", 120, 400, 235)
    glucose = st.slider("Glucose (mg/dL)", 50, 300, 80)
    bmi = st.slider("BMI", 15.0, 50.0, 25.5, 0.1)
with c2:
    cigs = st.slider("Cigarettes per day", 0, 60, 0)
    heart_rate = st.slider("Heart rate (bpm)", 45, 140, 75)
    education = st.selectbox("Education level (1 = lowest, 4 = highest)", [1, 2, 3, 4], index=1)
    bp_meds = st.checkbox("Takes blood pressure medication")
    prev_hyp = st.checkbox("History of hypertension")
    prev_stroke = st.checkbox("History of stroke")
    diabetes = st.checkbox("Diabetes")

row = {"male": int(male), "age": age, "education": education, "currentSmoker": int(cigs > 0),
       "cigsPerDay": cigs, "BPMeds": int(bp_meds), "prevalentStroke": int(prev_stroke),
       "prevalentHyp": int(prev_hyp), "diabetes": int(diabetes), "totChol": tot_chol, "sysBP": sys_bp,
       "diaBP": dia_bp, "BMI": bmi, "heartRate": heart_rate, "glucose": glucose}
X = pd.DataFrame([row])[bundle["features"]]

p = float(model.predict_proba(X)[0, 1])
flag = p >= 0.5
st.divider()
st.metric("Model risk score", f"{p:.0%}")
if flag:
    st.error("Flagged for follow-up screening.")
else:
    st.success("Not flagged.")
st.caption("The model is tuned to catch most at-risk patients, so it flags many people who turn out fine. "
           "A score is a reason to check further, not a diagnosis.")

st.subheader("Why this score?")
sv = explainer(pd.DataFrame(prep.transform(X), columns=bundle["features"]))
contrib = pd.Series(sv.values[0], index=bundle["features"])
contrib = contrib.reindex(contrib.abs().sort_values().index).tail(8)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.barh(contrib.index, contrib.values, color=np.where(contrib.values > 0, "#d1495b", "#3c8dbc"))
ax.axvline(0, color="#555", lw=0.8)
ax.set_xlabel("Push toward higher risk (red) or lower risk (blue), SHAP log-odds")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
plt.tight_layout()
st.pyplot(fig)
