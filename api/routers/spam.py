"""
Spam Detection API Router.
Provides single and batch text classification endpoints.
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
from api.schemas.responses import SpamResponse, SpamBatchResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/spam", tags=["Spam Detection"])

# Model loaded at module level (set during app startup)
_spam_model = None


def load_spam_model():
    """Load the spam detection model from disk."""
    global _spam_model
    model_path = os.path.join(
        settings.base_dir, settings.SPAM_MODEL_PATH
    )
    if os.path.exists(model_path):
        _spam_model = joblib.load(model_path)
        logger.info("Spam model loaded from %s", model_path)
    else:
        logger.warning("Spam model not found at %s", model_path)


def get_spam_model():
    """Get the loaded spam model."""
    if _spam_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Spam detection model not loaded. Please train the model first.",
        )
    return _spam_model


def _predict_spam(text: str) -> dict:
    """Run spam prediction on a single text."""
    model = get_spam_model()
    start = time.time()

    prediction = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]

    latency_ms = (time.time() - start) * 1000
    is_spam = bool(prediction == 1)
    confidence = float(max(probabilities))
    label = "spam" if is_spam else "ham"

    return {
        "is_spam": is_spam,
        "confidence": round(confidence, 4),
        "label": label,
        "model_version": "1.0",
        "latency_ms": round(latency_ms, 2),
    }


@router.post("/detect", response_model=SpamResponse)
async def detect_spam(
    request: TextInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """
    Detect if the given text is spam or not.
    Returns classification label, confidence, and latency.
    """
    result = _predict_spam(request.text)
    return SpamResponse(**result)


@router.post("/batch", response_model=SpamBatchResponse)
async def detect_spam_batch(
    request: BatchTextInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """
    Batch spam detection for multiple texts.
    """
    start = time.time()
    results = [_predict_spam(text) for text in request.texts]
    total_latency = (time.time() - start) * 1000

    return SpamBatchResponse(
        results=[SpamResponse(**r) for r in results],
        total=len(results),
        latency_ms=round(total_latency, 2),
    )
