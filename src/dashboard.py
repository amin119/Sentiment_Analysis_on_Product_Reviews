import streamlit as st
from model import load_sentiment_pipeline, load_emotion_pipeline

st.set_page_config(page_title="Sentiment & Emotion Analyzer", layout="centered")

@st.cache_resource
def get_pipes():
    return load_sentiment_pipeline(), load_emotion_pipeline()

sentiment_pipe, emotion_pipe = get_pipes()

st.title("🚀 Sentiment & Emotion Analyzer (GPU Ready)")

with st.form("analysis_form"):
    text = st.text_area("Enter your review or text here:", height=150)
    submitted = st.form_submit_button("Analyze")

if submitted and text.strip():
    with st.spinner("Analyzing..."):
        sentiment = sentiment_pipe(text)
        emotion = emotion_pipe(text)
    st.subheader("Sentiment Result:")
    st.json(sentiment)
    st.subheader("Emotion Result:")
    st.json(emotion)