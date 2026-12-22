"""A local Streamlit demonstration of the binary sentiment classifier."""

import joblib
import streamlit as st

from train import ROOT, normalize

MODEL_PATH = ROOT / "models" / "sentiment.joblib"

st.set_page_config(page_title="Amazon Food Review Sentiment", page_icon="📝")
st.title("Amazon Food Review Sentiment")
st.caption("Reese (Reezy) Hudson · NLP and supervised learning")
st.write(
    "Enter a food review to explore a classification model trained on review text "
    "and rating-derived positive and negative labels."
)


@st.cache_resource
def load_model():
    # Only load the model produced by the included training pipeline.
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.is_file():
    st.warning("Model not trained yet. Run `python train.py` from the project folder.")
    st.stop()

try:
    model = load_model()
except Exception:
    st.error("The saved model could not be loaded. Retrain it with your installed dependencies.")
    st.stop()

text = st.text_area("Review text", placeholder="Describe your experience with the product…")
if st.button("Predict sentiment"):
    cleaned = normalize(text)
    if not cleaned:
        st.warning("Enter non-empty review text before predicting.")
    else:
        label = int(model.predict([cleaned])[0])
        score = float(model.predict_proba([cleaned])[0, 1])
        st.metric("Predicted sentiment", "Positive" if label else "Negative")
        st.metric("Positive model score", f"{score:.1%}")
        st.caption("This is a model score, not a calibrated probability or a product-quality assessment.")

st.divider()
st.markdown(
    "**Label definition:** 1–2 stars = negative; 4–5 stars = positive. "
    "Neutral 3-star reviews were excluded from binary training."
)
