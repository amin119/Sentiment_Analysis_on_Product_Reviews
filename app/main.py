from fastapi import FastAPI
from pydantic import BaseModel
from src.model import load_sentiment_pipeline, load_emotion_pipeline

app = FastAPI(
    title="Sentiment & Emotion Analysis API",
    description="GPU-accelerated REST API using SOTA NLP transformers.",
    version="1.0.0"
)

sentiment_pipe = load_sentiment_pipeline()
emotion_pipe = load_emotion_pipeline()

class TextIn(BaseModel):
    text: str

@app.post("/predict/")
def predict(data: TextIn):
    sentiment = sentiment_pipe(data.text)
    emotion = emotion_pipe(data.text)
    return {"sentiment": sentiment, "emotion": emotion}