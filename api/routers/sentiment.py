"""
Sentiment Analysis API Router.
Uses DistilBERT as primary model, sklearn as fallback.
"""

import os
import time
import logging

import joblib
from fastapi import APIRouter, Depends, HTTPException, status

from api.auth.jwt_handler import get_current_user
from api.config import settings
from api.database.models import User
from api.middleware.rate_limiter import check_rate_limit_dependency
from api.schemas.requests import TextInput, BatchTextInput
from api.schemas.responses import SentimentResponse, SentimentBatchResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sentiment", tags=["Sentiment Analysis"])

# Models loaded at startup
_sklearn_model = None
_distilbert_pipeline = None


def load_sentiment_models():
    """Load sentiment analysis models."""
    global _sklearn_model, _distilbert_pipeline

    # Load sklearn fallback model
    model_path = os.path.join(
        settings.base_dir, settings.SENTIMENT_MODEL_PATH
    )
    if os.path.exists(model_path):
        _sklearn_model = joblib.load(model_path)
        logger.info("Sklearn sentiment model loaded from %s", model_path)
    else:
        logger.warning("Sklearn sentiment model not found at %s", model_path)

    # Try to load DistilBERT
    try:
        from transformers import pipeline as hf_pipeline
        _distilbert_pipeline = hf_pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
        logger.info("DistilBERT sentiment pipeline loaded successfully")
    except Exception as e:
        logger.warning("DistilBERT not available: %s. Using sklearn.", e)


def _predict_distilbert(text: str) -> dict:
    """Run prediction using DistilBERT."""
    result = _distilbert_pipeline(text, truncation=True, max_length=512)[0]
    label = result["label"].lower()
    score = result["score"]

    # Map POSITIVE/NEGATIVE to scores dict
    if label == "positive":
        scores = {
            "positive": round(score, 4),
            "negative": round(1 - score, 4),
            "neutral": 0.0,
        }
        sentiment = "positive"
    else:
        scores = {
            "positive": round(1 - score, 4),
            "negative": round(score, 4),
            "neutral": 0.0,
        }
        sentiment = "negative"

    return {
        "sentiment": sentiment,
        "confidence": round(score, 4),
        "scores": scores,
        "model_used": "distilbert",
    }


def _predict_sklearn(text: str) -> dict:
    """Run prediction using sklearn model."""
    prediction = _sklearn_model.predict([text])[0]
    probabilities = _sklearn_model.predict_proba([text])[0]

    # Map 0/1 to sentiment labels
    sentiment = "positive" if prediction == 1 else "negative"
    confidence = float(max(probabilities))

    scores = {
        "positive": round(float(probabilities[1]), 4)
        if len(probabilities) > 1
        else round(float(probabilities[0]), 4),
        "negative": round(float(probabilities[0]), 4),
        "neutral": 0.0,
    }

    return {
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "scores": scores,
        "model_used": "sklearn",
    }


def _predict_sentiment(text: str) -> dict:
    """Run sentiment prediction, preferring DistilBERT over sklearn."""
    start = time.time()

    if _distilbert_pipeline is not None:
        try:
            result = _predict_distilbert(text)
        except Exception as e:
            logger.warning("DistilBERT failed: %s. Falling back.", e)
            if _sklearn_model is not None:
                result = _predict_sklearn(text)
            else:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="No sentiment model available.",
                )
    elif _sklearn_model is not None:
        result = _predict_sklearn(text)
    else:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No sentiment model loaded. Please train the model first.",
        )

    result["latency_ms"] = round((time.time() - start) * 1000, 2)
    return result


@router.post("/analyze", response_model=SentimentResponse)
async def analyze_sentiment(
    request: TextInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """
    Analyze the sentiment of the given text.
    Uses DistilBERT as primary model, sklearn as fallback.
    """
    result = _predict_sentiment(request.text)
    return SentimentResponse(**result)


@router.post("/batch", response_model=SentimentBatchResponse)
async def analyze_sentiment_batch(
    request: BatchTextInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """Batch sentiment analysis for multiple texts."""
    start = time.time()
    results = [_predict_sentiment(text) for text in request.texts]
    total_latency = (time.time() - start) * 1000

    return SentimentBatchResponse(
        results=[SentimentResponse(**r) for r in results],
        total=len(results),
        latency_ms=round(total_latency, 2),
    )
