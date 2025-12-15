import streamlit as st
import pandas as pd
import pickle
import time
from textblob import TextBlob

# Load the trained model and vectorizer
@st.cache_resource
def load_model():
    try:
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found. Please run model_trainer.py first.")
        return None, None

model, vectorizer = load_model()

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detector")
st.markdown("Enter a news headline below to check if it's **REAL** or **FAKE**.")

# Tabs for Single Check vs Batch Check
tab1, tab2 = st.tabs(["🔍 Single Check", "📂 Batch Upload"])

with tab1:
    st.subheader("Check a Single Headline")
    user_input = st.text_area("Enter News Headline:", height=100, placeholder="e.g. Aliens land in New York City...")

    if st.button("Analyze Headline", type="primary"):
        if user_input.strip():
            if model and vectorizer:
                # Transform input
                vectorized_input = vectorizer.transform([user_input])
                # Predict
                prediction = model.predict(vectorized_input)[0]
                # Probability (Confidence)
                proba = model.predict_proba(vectorized_input)[0]
                confidence = max(proba) * 100

                # Display Result
                with st.spinner('Analyzing...'):
                    time.sleep(0.5) # UX delay
                
                if prediction == "REAL":
                    st.success(f"✅ Prediction: **REAL NEWS** (Confidence: {confidence:.2f}%)")
                else:
                    st.error(f"🚨 Prediction: **FAKE NEWS** (Confidence: {confidence:.2f}%)")
        else:
            st.warning("Please enter some text to analyze.")


with tab2:
    st.subheader("Batch Check via CSV")
    uploaded_file = st.file_uploader("Upload a CSV file (must have a 'text' column)", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            if 'text' in df.columns:
                if st.button("Process CSV"):
                    if model and vectorizer:
                        with st.spinner('Processing...'):
                            # Vectorize
                            vectors = vectorizer.transform(df['text'].astype(str))
                            # Predict
                            df['Prediction'] = model.predict(vectors)
                            # Confidence
                            probas = model.predict_proba(vectors)
                            df['Confidence'] = [max(p) * 100 for p in probas]
                            
                            st.dataframe(df[['text', 'Prediction', 'Confidence']])
                            
                            # Download result
                            csv = df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="Download Results as CSV",
                                data=csv,
                                file_name='fake_news_predictions.csv',
                                mime='text/csv',
                            )
            else:
                st.error("CSV must contain a column named 'text'.")
        except Exception as e:
            st.error(f"Error processing file: {e}")

st.markdown("---")
st.caption("Powered by Scikit-Learn & Streamlit")
