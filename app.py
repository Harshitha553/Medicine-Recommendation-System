import streamlit as st
import pickle

from helper import (
    get_description,
    get_diets,
    get_workouts,
    get_precautions,
    get_medications
)

# -----------------------------
# LOAD MODEL & SYMPTOMS
# -----------------------------

model = pickle.load(open("models/disease_model.pkl", "rb"))

all_symptoms = pickle.load(open("models/symptoms.pkl", "rb"))

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="Medicine Recommendation System",
    page_icon="💊",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: white;
}

.stButton button {
    width: 100%;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    background-color: #FF4B4B;
    color: white;
    border: none;
}

.stButton button:hover {
    background-color: #ff7070;
    color: white;
}

.card {
    padding: 20px;
    border-radius: 15px;
    background-color: #1c1f26;
    margin-bottom: 20px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.3);
}

.big-font {
    font-size: 20px !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.title("🩺 Health Assistant")

st.sidebar.markdown("""
This AI-powered system predicts diseases based on symptoms
and provides:

- 💊 Medications
- 🛡 Precautions
- 🥗 Diet plans
- 🏃 Workout suggestions
""")

st.sidebar.info(
    "Developed using Machine Learning and Streamlit"
)

# -----------------------------
# HEADER
# -----------------------------

st.markdown("""
<div style='text-align:center;'>

<h1 style='font-size:55px; color:#4CAF50;'>
💊 Medicine Recommendation System
</h1>

<p style='font-size:20px; color:lightgray;'>
AI-powered Disease Prediction and Healthcare Recommendation
</p>

</div>
""", unsafe_allow_html=True)

# -----------------------------
# FORMAT SYMPTOMS
# -----------------------------

formatted_symptoms = {
    symptom: symptom.replace("_", " ").title()
    for symptom in all_symptoms
}

# -----------------------------
# SYMPTOM SELECTION
# -----------------------------

selected_display = st.multiselect(
    "🔍 Select Symptoms",
    list(formatted_symptoms.values())
)

# Convert formatted names back
selected_symptoms = []

for display_name in selected_display:

    for original, formatted in formatted_symptoms.items():

        if formatted == display_name:

            selected_symptoms.append(original)

# -----------------------------
# PREDICT BUTTON
# -----------------------------

if st.button("Predict Disease"):

    # Input vector
    input_vector = [0] * len(all_symptoms)

    for symptom in selected_symptoms:

        index = all_symptoms.index(symptom)

        input_vector[index] = 1

    # -----------------------------
    # PREDICTION
    # -----------------------------

    probabilities = model.predict_proba([input_vector])[0]

    prediction_index = probabilities.argmax()

    prediction = model.classes_[prediction_index]

    confidence = probabilities[prediction_index] * 100

    # -----------------------------
    # TOP 3 DISEASES
    # -----------------------------

    top_indices = probabilities.argsort()[-3:][::-1]

    # -----------------------------
    # METRICS
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="🦠 Predicted Disease",
            value=prediction
        )

    with col2:
        st.metric(
            label="📊 Confidence Score",
            value=f"{confidence:.2f}%"
        )

    # -----------------------------
    # TOP 3 DISEASES
    # -----------------------------

    st.markdown("## 🔍 Top 3 Possible Diseases")

    for i in top_indices:

        disease_name = model.classes_[i]

        disease_confidence = probabilities[i] * 100

        st.write(
            f"✔ {disease_name} — {disease_confidence:.2f}%"
        )

    # -----------------------------
    # GET RECOMMENDATIONS
    # -----------------------------

    description = get_description(prediction)

    precautions = get_precautions(prediction)

    medications = get_medications(prediction)

    diets = get_diets(prediction)

    workouts = get_workouts(prediction)

    # -----------------------------
    # TABS
    # -----------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🩺 Description",
        "🛡 Precautions",
        "💊 Medications",
        "🥗 Diet",
        "🏃 Workout"
    ])

    # -----------------------------
    # DESCRIPTION TAB
    # -----------------------------

    with tab1:

        st.markdown(
            f"""
            <div class="card">
            <p class="big-font">{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -----------------------------
    # PRECAUTIONS TAB
    # -----------------------------

    with tab2:

        st.markdown('<div class="card">', unsafe_allow_html=True)

        for p in precautions:
            st.write(f"✔ {p}")

        st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------
    # MEDICATIONS TAB
    # -----------------------------

    with tab3:

        st.markdown('<div class="card">', unsafe_allow_html=True)

        for med in medications:
            st.write(f"💊 {med}")

        st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------
    # DIET TAB
    # -----------------------------

    with tab4:

        st.markdown('<div class="card">', unsafe_allow_html=True)

        for d in diets:
            st.write(f"🥗 {d}")

        st.markdown('</div>', unsafe_allow_html=True)

    # -----------------------------
    # WORKOUT TAB
    # -----------------------------

    with tab5:

        st.markdown('<div class="card">', unsafe_allow_html=True)

        for w in workouts:
            st.write(f"🏃 {w}")

        st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# DISCLAIMER
# -----------------------------

st.markdown("---")

st.warning(
    "⚠ This system provides preliminary health predictions based on symptoms and should not be considered a substitute for professional medical advice, diagnosis, or treatment."
)

# -----------------------------
# FOOTER
# -----------------------------

st.caption(
    "Developed using Machine Learning, Streamlit, and Healthcare Datasets"
)