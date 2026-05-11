import streamlit as st
import joblib
from preprocess import clean_text

# Load saved model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("📰 Fake News Detection System")
st.write("Enter a news article and check if it's REAL or FAKE")

user_input = st.text_area("Paste News Text Here")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter text")
    else:
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.success("✔ REAL NEWS")
        else:
            st.error("🚨 FAKE NEWS")