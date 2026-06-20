import streamlit as st
import pickle

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Page config
st.set_page_config(
    page_title="Movie Sentiment Analyser",
    page_icon="🎬",
    layout="centered"
)

# Header
st.title("🎬 Movie Review Sentiment Analyser")
st.markdown("Built from scratch using TF-IDF and Logistic Regression")
st.markdown("---")

# Input
review = st.text_area(
    "Enter a movie review:",
    placeholder="e.g. This movie was absolutely fantastic...",
    height=150
)

# Predict button
if st.button("Analyse Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review first.")
    else:
        # Vectorize and predict
        review_vec = vectorizer.transform([review])
        prediction = model.predict(review_vec)[0]
        confidence = model.predict_proba(review_vec)[0]
        score = max(confidence) * 100

        # Show result
        st.markdown("---")
        if prediction == "positive":
            st.success(f"✅ Positive Review — {score:.1f}% confidence")
        else:
            st.error(f"❌ Negative Review — {score:.1f}% confidence")

# Footer
st.markdown("---")
st.markdown("by Shaista Naaz · github.com/shaistanz7")