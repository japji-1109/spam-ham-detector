import re

import joblib
import streamlit as st

st.set_page_config(page_title="Spam Email Detector", page_icon="📧")


@st.cache_resource
def load_model():
    data = joblib.load("spam_detection_model.pkl")
    return data["vectorizer"], data["model"], data["stop_words"]


def preprocess(text: str, stop_words) -> str:
    """Same steps as the notebook: lowercase -> strip punctuation -> remove stopwords."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = [w for w in text.split() if w not in stop_words]
    return " ".join(tokens)


st.title("📧 Spam Email Detector")
st.write("Paste an email below to check whether it is **spam** or **not spam (ham)**.")

try:
    vectorizer, model, stop_words = load_model()
except Exception as e:
    st.error(f"Could not load the model file: {e}")
    st.stop()

email_text = st.text_area("Email text", height=250, placeholder="Subject: ...\n\nPaste the email body here")

if st.button("Check Email", type="primary"):
    if not email_text.strip():
        st.warning("Please enter some email text first.")
    else:
        cleaned = preprocess(email_text, stop_words)
        if not cleaned:
            st.warning("Nothing left to analyse after cleaning the text. Try a longer email.")
        else:
            features = vectorizer.transform([cleaned])
            prediction = int(model.predict(features)[0])
            spam_prob = float(model.predict_proba(features)[0][1])

            if prediction == 1:
                st.error(f"🚨 This looks like **SPAM** (confidence: {spam_prob:.1%})")
            else:
                st.success(f"✅ This looks like **NOT SPAM** (confidence: {1 - spam_prob:.1%})")

            st.progress(spam_prob, text=f"Spam probability: {spam_prob:.1%}")

st.caption("Model: Logistic Regression + CountVectorizer (5000 features), trained on the Enron email dataset.")
