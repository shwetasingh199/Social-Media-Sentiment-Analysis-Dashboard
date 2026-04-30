# app/app.py
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import io


from src.preprocess import clean_text

# -----------------------------
# 🔄 LOAD MODEL & VECTORIZER
# -----------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("models/sentiment_model.pkl", "rb"))
    vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))
    return model, vectorizer

model, vectorizer = load_model()

# -----------------------------
# 🎯 PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

st.title("📊 Social Media Sentiment Analysis Dashboard")

# -----------------------------
# 📌 TEXT INPUT SECTION
# -----------------------------
st.header("🔍 Analyze Single Text")

user_input = st.text_area("Enter your comment:")

if st.button("Analyze Text"):
    if user_input.strip() != "":
        cleaned = clean_text(user_input)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        st.success(f"Predicted Sentiment: {prediction}")
    else:
        st.warning("Please enter some text.")

# -----------------------------
# 📂 FILE UPLOAD SECTION
# -----------------------------
st.header("📁 Upload CSV for Bulk Analysis")

uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "text" not in df.columns:
        st.error("CSV must contain a 'text' column.")
    else:
        st.write("📄 Uploaded Data Preview:")
        st.dataframe(df.head())

        # Clean
        df["cleaned_text"] = df["text"].apply(clean_text)

        # Transform
        X = vectorizer.transform(df["cleaned_text"])

        # Predict
        df["predicted_sentiment"] = model.predict(X)

        st.write("✅ Predictions:")
        st.dataframe(df.head())

        # -----------------------------
        # 📥 DOWNLOAD BUTTON (FIXED)
        # -----------------------------
        csv = df.to_csv(index=False).encode('utf-8')

        st.download_button(
            label="📥 Download Results as CSV",
            data=csv,
            file_name="sentiment_results.csv",
            mime="text/csv",
        )

        # -----------------------------
        # 📊 VISUALIZATION (FIXED)
        # -----------------------------
        sentiment_counts = df["predicted_sentiment"].value_counts()

        if len(sentiment_counts) > 0:

            # Pie Chart
            fig1, ax1 = plt.subplots()
            ax1.pie(
                sentiment_counts,
                labels=sentiment_counts.index,
                autopct="%1.1f%%"
            )
            ax1.set_title("Sentiment Distribution")
            st.pyplot(fig1)

            # Bar Chart
            fig2, ax2 = plt.subplots()
            sentiment_counts.plot(kind="bar", ax=ax2)
            ax2.set_title("Sentiment Count")
            st.pyplot(fig2)

        else:
            st.warning("No predictions available for visualization.")

else:
    st.info("📂 Please upload a CSV file to see predictions and graphs.")
# After prediction
if user_input:
    single_df = pd.DataFrame({"sentiment": [prediction]})

    fig, ax = plt.subplots()
    single_df["sentiment"].value_counts().plot(kind="bar", ax=ax)
    st.pyplot(fig)
# -----------------------------
# 💾 DOWNLOAD RESULTS
# -----------------------------
csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Download Results",
    data=csv,
    file_name="sentiment_results.csv",
    mime="text/csv"
)