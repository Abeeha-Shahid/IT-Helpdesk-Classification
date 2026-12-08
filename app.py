
import streamlit as st
import joblib
import re

# Load saved model and vectorizer
model = joblib.load("best_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")


# Same preprocessing used during training
def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# Page configuration
st.set_page_config(
    page_title="IT Help Desk Classifier",
    page_icon="🎫",
    layout="centered"
)


# Application heading
st.title("🎫 IT Help Desk Ticket Classifier")

st.write(
    "An NLP and Machine Learning application "
    "that automatically categorizes IT support tickets."
)

st.divider()


# User input
st.subheader("Enter Your Support Ticket")

user_text = st.text_area(
    "Ticket Description",

    placeholder=(
        "Example: Please reset my password "
        "because I cannot access my account."
    ),

    height=150
)


# Prediction
if st.button("Classify Ticket", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter a ticket description.")

    else:

        # Clean input
        cleaned_text = clean_text(user_text)

        # Convert to TF-IDF
        text_vector = tfidf.transform([cleaned_text])

        # Predict category
        prediction = model.predict(text_vector)[0]

        # Calculate probabilities
        probabilities = model.predict_proba(text_vector)[0]

        # Display result
        st.divider()

        st.subheader("Classification Result")

        st.success(f"Predicted Category: {prediction}")

        # Confidence
        confidence = max(probabilities) * 100

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # All category probabilities
        st.subheader("Category Probability Scores")

        for label, probability in zip(
            model.classes_,
            probabilities
        ):

            st.write(
                f"{label}: {probability * 100:.2f}%"
            )

            st.progress(float(probability))

        # Show cleaned text
        with st.expander("View Processed Text"):

            st.write(cleaned_text)


st.divider()

st.caption(
    "NLP Multiclass Text Classification | "
    "IT Help Desk Support System"
)
