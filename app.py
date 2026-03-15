import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, classification_report

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Health Risk Intelligence Platform",
    layout="wide"
)

st.title("Health Risk Intelligence Platform")
st.markdown("### Interactive Disease Pattern Analysis System")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
heart_data = pd.read_csv("heart.csv")
diabetes_data = pd.read_csv("diabetes.csv")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

heart_saved = load_model("heart_model.pkl")
diabetes_saved = load_model("diabetes_model.pkl")

heart_model = heart_saved["model"]
heart_features = heart_saved["features"]

diabetes_model = diabetes_saved["model"]
diabetes_features = diabetes_saved["features"]

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("Navigation Panel")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dataset Exploration",
        "Model Evaluation",
        "Explainable AI",
        "Patient Risk Simulator",
        "Visual Analysis"
    ]
)

disease_type = st.sidebar.selectbox(
    "Select Disease",
    ["Heart Disease", "Diabetes"]
)

if disease_type == "Heart Disease":
    data = heart_data
    model = heart_model
    features = heart_features
else:
    data = diabetes_data
    model = diabetes_model
    features = diabetes_features

# --------------------------------------------------
# DATASET EXPLORATION
# --------------------------------------------------
if page == "Dataset Exploration":

    st.header("📊 Interactive Dataset Exploration")

    st.subheader("Raw Dataset Preview")
    st.dataframe(data, use_container_width=True)

    st.subheader("Statistical Summary")
    st.write(data.describe())

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(data.corr(), annot=False, cmap="coolwarm")
    st.pyplot(fig)

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------
elif page == "Model Evaluation":

    st.header("⚙️ Model Evaluation (Production Model)")

    X = data[features]
    y = data.iloc[:, -1]

    predictions = model.predict(X)
    cm = confusion_matrix(y, predictions)

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    st.pyplot(fig)

    st.subheader("Classification Report")
    st.text(classification_report(y, predictions))

# --------------------------------------------------
# EXPLAINABLE AI
# --------------------------------------------------
elif page == "Explainable AI":

    st.header("🔍 Explainable AI - Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    st.dataframe(importance_df, use_container_width=True)

    fig, ax = plt.subplots()
    ax.barh(importance_df["Feature"], importance_df["Importance"])
    ax.invert_yaxis()
    st.pyplot(fig)

# --------------------------------------------------
# PATIENT RISK SIMULATOR
# --------------------------------------------------
elif page == "Patient Risk Simulator":

    st.header("🧑‍⚕️ Patient Risk Simulator")

    input_data = []

    for feature in features:
        value = st.number_input(f"Enter value for {feature}", value=0.0)
        input_data.append(value)

    if st.button("Predict Risk"):

        input_array = np.array(input_data).reshape(1, -1)

        prediction = model.predict(input_array)[0]
        probability = model.predict_proba(input_array)[0][1]

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={'text': "Disease Risk %"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red"},
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        if probability < 0.3:
            st.success("Low Risk 🟢")
        elif probability < 0.7:
            st.warning("Moderate Risk 🟡")
        else:
            st.error("High Risk 🔴")

        st.write(f"Predicted Probability: {probability:.4f}")

# --------------------------------------------------
# POWER BI DASHBOARD (FIXED WHITE SPACE)
# --------------------------------------------------
elif page == "Visual Analysis":

    st.header("Interactive Dashboard")

    powerbi_url = "https://app.powerbi.com/view?r=eyJrIjoiYWQzNGJhMDUtODFmMC00ODhhLWJiYzktZDc1OThjOTNmMjNmIiwidCI6ImUxNGU3M2ViLTUyNTEtNDM4OC04ZDY3LThmOWYyZTJkNWE0NiIsImMiOjEwfQ%3D%3D"

    st.markdown(
        f"""
        <style>
        .report-container {{
            position: relative;
            width: 100%;
            height: 90vh;
        }}
        .report-container iframe {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            border: none;
        }}
        </style>

        <div class="report-container">
            <iframe src="{powerbi_url}" allowFullScreen="true"></iframe>
        </div>
        """,
        unsafe_allow_html=True
    )