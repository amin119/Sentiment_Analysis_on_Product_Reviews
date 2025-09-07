from transformers import pipeline, Pipeline
import torch

def _get_device() -> int:
    """Return 0 if GPU is available, else -1 (CPU)."""
    return 0 if torch.cuda.is_available() else -1

def load_sentiment_pipeline() -> Pipeline:
    """
    Loads a sentiment analysis pipeline using a SOTA transformer model.
    Uses GPU if available.
    """
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=_get_device()
    )

def load_emotion_pipeline() -> Pipeline:
    """
    Loads an emotion classification pipeline using a DistilRoBERTa model.
    Uses GPU if available.
    """
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        return_all_scores=True,
        device=_get_device()
    )

def analyze_sentiment(sentiment_pipe: Pipeline, text: str):
    """Run sentiment analysis on input text."""
    return sentiment_pipe(text)

def analyze_emotion(emotion_pipe: Pipeline, text: str):
    """Run emotion analysis on input text."""
    return emotion_pipe(text)