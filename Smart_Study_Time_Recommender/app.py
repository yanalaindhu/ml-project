import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

st.set_page_config(page_title="Smart Study Recommender", layout="centered")

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Load dataset (IMPORTANT: semicolon separator)
data = pd.read_csv("student-mat.csv", sep=";", encoding="latin1")
data = data[["studytime", "failures", "absences", "G1", "G2", "G3"]]

st.title(" 📚 Smart Study Time Recommender")

# ==========================
# INPUT SECTION
# ==========================

st.subheader("Enter Your Academic Details")

studytime = st.slider("Study Time (1-4)", 1, 4)
failures = st.number_input("Past Failures", 0, 4)
absences = st.number_input("Absences", 0, 100)
G1 = st.slider("Grade 1 (0-20)", 0, 20)
G2 = st.slider("Grade 2 (0-20)", 0, 20)

# ==========================
# PREDICTION
# ==========================

if st.button("Predict Final Grade"):

    input_data = np.array([[studytime, failures, absences, G1, G2]])
    prediction = model.predict(input_data)
    predicted_score = round(prediction[0], 2)

    st.success(f"Predicted Final Grade (G3): {predicted_score}")

    # Study Recommendation
    target = 15
    recommended_studytime = studytime

    while predicted_score < target and recommended_studytime < 4:
        recommended_studytime += 1
        new_pred = model.predict([[recommended_studytime, failures, absences, G1, G2]])
        predicted_score = round(new_pred[0], 2)

    st.info(f"Recommended Study Time Level: {recommended_studytime}")

    st.markdown("---")

    # ==========================
    # VISUALIZATION 1: BAR CHART
    # ==========================

    st.subheader("📊 Marks Comparison")

    labels = ["G1", "G2", "Predicted G3"]
    values = [G1, G2, predicted_score]

    fig1, ax1 = plt.subplots()
    ax1.bar(labels, values)
    ax1.set_ylim(0, 20)
    ax1.set_ylabel("Marks")
    st.pyplot(fig1)

    # ==========================
    # VISUALIZATION 2: LINE GRAPH
    # ==========================

    st.subheader("📈 Academic Progress Trend")

    fig2, ax2 = plt.subplots()
    ax2.plot(labels, values, marker="o")
    ax2.set_ylim(0, 20)
    ax2.set_ylabel("Marks")
    st.pyplot(fig2)