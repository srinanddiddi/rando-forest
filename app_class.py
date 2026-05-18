import streamlit as st
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title="RandomForest Classification", layout="wide")
st.title("RandomForest Classification (Breast Cancer)")

st.markdown(
    "Predict using a **RandomForestClassifier** trained on the built-in **sklearn breast cancer** dataset."
)

with st.sidebar:
    st.header("Model Controls")
    n_estimators = st.slider(
        "Number of trees (n_estimators)", min_value=10, max_value=500, value=200, step=10
    )
    random_state = st.number_input("Random state", min_value=0, max_value=10_000, value=42, step=1)
    predict_button = st.button("Predict")


@st.cache_data(show_spinner=False)
def load_dataset():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")
    target_names = data.target_names
    return X, y, target_names


X, y, target_names = load_dataset()

st.subheader("Input values")
user_row = {}
cols = st.columns(2)
for i, feature in enumerate(X.columns):
    with cols[i % 2]:
        user_row[feature] = st.number_input(
            feature,
            value=float(X[feature].mean()),
            format="%.6f",
        )

input_df = pd.DataFrame([user_row], columns=X.columns)

if predict_button:
    with st.spinner("Training model and predicting..."):
        model = RandomForestClassifier(n_estimators=int(n_estimators), random_state=int(random_state))
        model.fit(X, y)
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

    pred_label = target_names[int(pred)]
    proba_best = float(np.max(proba))

    st.divider()
    st.success(f"Prediction: {pred_label}")
    st.caption(f"Confidence (max class probability): {proba_best:.4f}")



