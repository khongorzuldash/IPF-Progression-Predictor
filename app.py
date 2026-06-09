import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load model
# -----------------------------
model = joblib.load("ipf_progression_model_core5.pkl")

core_genes = [
    "IGKV1D-13",
    "CACNA2D2",
    "ENSG00000213280",
    "SAXO2",
    "FRMPD3"
]

# -----------------------------
# Helper functions
# -----------------------------
def get_probability(model, X):
    try:
        prob = model.predict_proba(X)[:, 1]
    except Exception:
        try:
            logit = model.decision_function(X)
            prob = 1 / (1 + np.exp(-logit))
        except Exception:
            pred = model.predict(X)
            prob = pred.astype(float)
    return prob

def get_category(score):
    if score <= 30:
        return "Stable-like", "Low progression risk", "green"
    elif score <= 70:
        return "Intermediate", "Moderate progression risk", "orange"
    else:
        return "Progressive-like", "High progression risk", "red"

def show_gauge(score):
    st.markdown(
        f"""
        <div style="margin-top:20px; margin-bottom:20px;">
            <div style="display:flex; justify-content:space-between; font-size:14px; font-weight:bold;">
                <span style="color:green;">0 Stable-like</span>
                <span style="color:orange;">31 Intermediate</span>
                <span style="color:red;">71 Progressive-like</span>
                <span>100</span>
            </div>
            <div style="height:24px; border-radius:12px; background:linear-gradient(to right, #2ecc71 0%, #2ecc71 30%, #f1c40f 30%, #f1c40f 70%, #e74c3c 70%, #e74c3c 100%); position:relative;">
                <div style="position:absolute; left:{score}%; top:-8px; transform:translateX(-50%);">
                    <div style="width:4px; height:40px; background:black;"></div>
                </div>
            </div>
            <div style="text-align:center; margin-top:8px; font-size:18px; font-weight:bold;">
                Current score: {score:.1f}/100
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# -----------------------------
# Page
# -----------------------------
st.set_page_config(
    page_title="IPF Progression Predictor",
    page_icon="🫁",
    layout="wide"
)

# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div style="text-align:center; padding: 10px 0 20px 0;">
        <h1 style="font-size:46px; margin-bottom:5px;">
            🫁 IPF Progression Prediction
        </h1>
        <h3 style="color:#2E4053; margin-bottom:5px;">
            Proteostasis Network Lab (PNL)
        </h3>
        <p style="font-size:16px; line-height:1.5;">
            Department of Pharmacy, Chungbuk National University<br>
            194-21 Osongsaengmyeong 1-ro, Osong-eup,<br>
            Heungdeok-gu, Cheongju-si, Chungcheongbuk-do 28160<br>
            Republic of Korea
        </p>
        <p style="font-size:16px; color:#555;">
            Prototype model for predicting IPF progression risk using a core 5-gene expression signature.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Risk categories: 0–30 = Stable-like, 31–70 = Intermediate, 71–100 = Progressive-like. "
    "Age and sex are displayed for patient information only; the current model uses the five gene-expression values."
)

# -----------------------------
# Patient info
# -----------------------------
st.subheader("Patient information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=65
    )

with col2:
    sex = st.selectbox(
        "Sex",
        ["Female", "Male"]
    )

# -----------------------------
# Gene input
# -----------------------------
st.subheader("Core 5-gene expression input")

default_values = {
    "IGKV1D-13": 8.0,
    "CACNA2D2": 7.0,
    "ENSG00000213280": 5.8,
    "SAXO2": 4.5,
    "FRMPD3": 6.0
}

cols = st.columns(5)
gene_values = {}

for i, gene in enumerate(core_genes):
    gene_values[gene] = cols[i].number_input(
        gene,
        value=float(default_values[gene]),
        step=0.1
    )

# -----------------------------
# Single prediction
# -----------------------------
if st.button("Predict IPF progression risk", type="primary"):

    X = pd.DataFrame([gene_values])[core_genes]

    prob = get_probability(model, X)[0]
    score = round(float(prob) * 100, 1)

    category, explanation, color = get_category(score)

    if category == "Stable-like":
        st.success(f"Prediction: {category} — {explanation}")
    elif category == "Intermediate":
        st.warning(f"Prediction: {category} — {explanation}")
    else:
        st.error(f"Prediction: {category} — {explanation}")

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Age", age)

    with m2:
        st.metric("Sex", sex)

    with m3:
        st.metric("IPF Progression Score", f"{score}/100")

    show_gauge(score)

    st.subheader("Interpretation")

    if category == "Stable-like":
        st.write(
            "This sample shows a molecular profile more similar to the stable IPF group. "
            "Based on the current 5-gene model, the predicted progression risk is low."
        )
    elif category == "Intermediate":
        st.write(
            "This sample shows mixed molecular characteristics between stable-like and progressive-like IPF profiles. "
            "This category may indicate an intermediate or transitional molecular state and may require closer monitoring."
        )
    else:
        st.write(
            "This sample shows a molecular profile more similar to the progressive IPF group. "
            "Based on the current 5-gene model, the predicted progression risk is high."
        )

    result = pd.DataFrame({
        "Age": [age],
        "Sex": [sex],
        "IGKV1D-13": [gene_values["IGKV1D-13"]],
        "CACNA2D2": [gene_values["CACNA2D2"]],
        "ENSG00000213280": [gene_values["ENSG00000213280"]],
        "SAXO2": [gene_values["SAXO2"]],
        "FRMPD3": [gene_values["FRMPD3"]],
        "Progressive_probability": [round(float(prob), 4)],
        "IPF_Progression_Score": [score],
        "Risk_Category": [category]
    })

    st.subheader("Prediction Report")
    st.dataframe(result, use_container_width=True)

    st.download_button(
        "Download single-patient report",
        result.to_csv(index=False).encode("utf-8"),
        file_name="IPF_single_patient_prediction_report.csv",
        mime="text/csv"
    )

# -----------------------------
# Batch prediction
# -----------------------------
st.divider()

st.subheader("Batch prediction")

st.caption(
    "Upload a CSV file containing the five gene-expression columns. "
    "Age and Sex columns are optional."
)

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Uploaded data preview")
    st.dataframe(df.head(), use_container_width=True)

    missing = [g for g in core_genes if g not in df.columns]

    if len(missing) > 0:
        st.error(f"Missing genes: {missing}")

    else:
        X = df[core_genes]

        probs = get_probability(model, X)
        scores = probs * 100

        categories = []
        explanations = []

        for s in scores:
            cat, exp, _ = get_category(float(s))
            categories.append(cat)
            explanations.append(exp)

        out = df.copy()
        out["Progressive_probability"] = np.round(probs, 4)
        out["IPF_Progression_Score"] = np.round(scores, 1)
        out["Risk_Category"] = categories
        out["Interpretation"] = explanations

        st.subheader("Batch prediction results")
        st.dataframe(out, use_container_width=True)

        st.download_button(
            "Download batch results",
            out.to_csv(index=False).encode("utf-8"),
            file_name="IPF_batch_prediction_results.csv",
            mime="text/csv"
        )

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.caption(
    "© 2026 Proteostasis Network Lab (PNL), Chungbuk National University. "
    "This application is a research prototype and is not intended for clinical diagnosis or treatment decision-making."
)