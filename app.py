from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Heart Disease Analyzer", page_icon="❤️", layout="wide")
DATA = Path(__file__).parent / "heart.csv"
TARGET = "HeartDisease"


def load_data():
    df = pd.read_csv(DATA)
    # zero is impossible for these two, so treat it as missing
    df[["Cholesterol", "RestingBP"]] = df[["Cholesterol", "RestingBP"]].replace(0, np.nan)
    return df


def build_models(X):
    text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    nums = [c for c in X.columns if c not in text]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), text)])
    return {
        "Logistic Regression": make_pipeline(prep, LogisticRegression(max_iter=1000)),
        "Random Forest": make_pipeline(prep, RandomForestClassifier(
            n_estimators=200, max_depth=7, random_state=42))}


@st.cache_resource
def train():
    try:
        b = joblib.load(Path(__file__).parent / "heart_models.joblib")
        return b["models"], b["scores"], b["X_test"], b["y_test"]
    except Exception:
        pass  # missing or incompatible model file, so train again
    df = load_data()
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    models, scores = build_models(X), {}
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    for name, m in models.items():
        cv = cross_validate(m, X_train, y_train, cv=5, scoring=metrics)
        scores[name] = {k: cv[f"test_{k}"].mean() for k in metrics}
        m.fit(X_train, y_train)
    return models, scores, X_test, y_test


df = st.cache_data(load_data)()
models, scores, X_test, y_test = train()

st.title("❤️ Heart Disease Analyzer")
st.caption("Educational project only. Not a medical diagnostic tool.")
name = st.sidebar.selectbox("Model", list(models))
model = models[name]
overview, explore, performance, predict = st.tabs(
    ["📋 Overview", "📊 Explore", "🎯 Model", "🩺 Predict"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Patients", len(df))
    b.metric("With heart disease", int(df[TARGET].sum()))
    c.metric("Disease rate", f"{df[TARGET].mean():.1%}")
    st.dataframe(df.head(20))
    st.dataframe(df.describe().T)

with explore:
    cats = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]
    factor = st.selectbox("Category", cats)
    st.subheader(f"Disease rate by {factor}")
    st.bar_chart(df.groupby(factor)[TARGET].mean())
    num = st.selectbox("Numeric feature", ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"])
    st.subheader(f"Average {num} (0 = no disease, 1 = disease)")
    st.bar_chart(df.groupby(TARGET)[num].mean())

with performance:
    st.subheader("5-fold cross-validation on training data")
    st.dataframe(pd.DataFrame(scores).T.round(3))
    st.subheader(f"Test set confusion matrix: {name}")
    st.table(pd.DataFrame(confusion_matrix(y_test, model.predict(X_test)),
                          index=["Actual normal", "Actual disease"],
                          columns=["Predicted normal", "Predicted disease"]))
    st.metric("Test accuracy", f"{model.score(X_test, y_test):.1%}")

with predict:
    with st.form("patient"):
        left, right = st.columns(2)
        values = {}
        for i, col in enumerate(X_test.columns):
            box = left if i % 2 == 0 else right
            if col == "FastingBS":
                values[col] = box.selectbox("FastingBS > 120 mg/dL", [0, 1],
                                            format_func=["No", "Yes"].__getitem__)
            elif not pd.api.types.is_numeric_dtype(df[col]):
                values[col] = box.selectbox(col, sorted(df[col].unique()))
            else:
                cast = float if col == "Oldpeak" else int
                values[col] = box.number_input(
                    col, cast(df[col].min()), cast(df[col].max()), cast(df[col].median()))
        submitted = st.form_submit_button("Analyze risk")
    if submitted:
        risk = model.predict_proba(pd.DataFrame([values]))[0, 1]
        st.metric("Model risk score", f"{risk:.0%}")
        st.progress(float(risk))
        if risk >= 0.5:
            st.error("Pattern resembles heart disease cases. Please consult a doctor.")
        else:
            st.success("Lower-risk pattern. This does not rule out disease.")
