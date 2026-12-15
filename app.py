"""Streamlit UI only. All logic lives in src/services. Run: streamlit run app.py"""
import matplotlib.pyplot as plt
import streamlit as st

from src.services.explainer import Explainer
from src.services.predictor import Predictor

st.set_page_config(page_title="Adult ASD Screening - Explainable ML", layout="centered")
st.title("Adult Autism Screening: Explainable ML demo")
st.warning("Educational project. This is NOT a diagnostic tool. Only a qualified clinician can assess autism.")


@st.cache_resource
def load_services():
    predictor = Predictor.load()
    return predictor, Explainer(predictor.pipeline)


try:
    predictor, explainer = load_services()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

options = predictor.categories

st.subheader("AQ-10 screening answers (1 = answer points toward autism traits)")
cols = st.columns(5)
record = {f"A{i}_Score": cols[(i - 1) % 5].selectbox(f"A{i}", [0, 1], key=f"a{i}") for i in range(1, 11)}

uses_demographics = any(f in predictor.required_features for f in ("age", *options))
if uses_demographics:
    st.subheader("About the person")
    c1, c2 = st.columns(2)
    record["age"] = c1.number_input("Age", 18, 90, 30)
    record["gender"] = c2.selectbox("Gender", options["gender"])
    record["ethnicity"] = c1.selectbox("Ethnicity", options["ethnicity"])
    record["contry_of_res"] = c2.selectbox("Country of residence", options["contry_of_res"])
    record["jundice"] = c1.selectbox("Born with jaundice?", options["jundice"])
    record["austim"] = c2.selectbox("Family member with ASD?", options["austim"])
else:
    st.info("This model uses only the ten screening answers. In testing, adding age, gender, "
            "ethnicity or country did not improve it, so they are not asked for.")

st.caption(f"Total AQ-10 score: {sum(record[f'A{i}_Score'] for i in range(1, 11))} / 10")

if st.button("Predict", type="primary"):
    try:
        prob = predictor.predict_proba(record)
    except ValueError as err:
        st.error(str(err))
        st.stop()
    shown = "<1%" if prob < 0.01 else ">99%" if prob > 0.99 else f"{prob:.0%}"
    st.metric("Estimated probability of ASD traits", shown)
    top = explainer.contributions(predictor.to_frame(record))
    labels = [f"{n.replace('_Score', '')} = {record[n]}" if n in record else n for n in top.index]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(labels, top.values, color=["#d62728" if v > 0 else "#1f77b4" for v in top.values])
    ax.set_xlabel("Impact on prediction (contribution to log-odds): red raises, blue lowers")
    st.pyplot(fig)
