"""
Language Detection API Router.
Uses the langdetect library for language identification.
"""

import time
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from langdetect import detect, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from api.auth.jwt_handler import get_current_user
from api.database.models import User
from api.middleware.rate_limiter import check_rate_limit_dependency
from api.schemas.requests import TextInput
from api.schemas.responses import LanguageResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/language", tags=["Language Detection"])

# ISO 639-1 language code to full name mapping
LANGUAGE_NAMES = {
    "af": "Afrikaans", "ar": "Arabic", "bg": "Bulgarian",
    "bn": "Bengali", "ca": "Catalan", "cs": "Czech",
    "cy": "Welsh", "da": "Danish", "de": "German",
    "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "fa": "Persian", "fi": "Finnish",
    "fr": "French", "gu": "Gujarati", "he": "Hebrew",
    "hi": "Hindi", "hr": "Croatian", "hu": "Hungarian",
    "id": "Indonesian", "it": "Italian", "ja": "Japanese",
    "kn": "Kannada", "ko": "Korean", "lt": "Lithuanian",
    "lv": "Latvian", "mk": "Macedonian", "ml": "Malayalam",
    "mr": "Marathi", "ne": "Nepali", "nl": "Dutch",
    "no": "Norwegian", "pa": "Punjabi", "pl": "Polish",
    "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sk": "Slovak", "sl": "Slovenian", "so": "Somali",
    "sq": "Albanian", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "th": "Thai",
    "tl": "Tagalog", "tr": "Turkish", "uk": "Ukrainian",
    "ur": "Urdu", "vi": "Vietnamese", "zh-cn": "Chinese (Simplified)",
    "zh-tw": "Chinese (Traditional)",
}


@router.post("/detect", response_model=LanguageResponse)
async def detect_language(
    request: TextInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """
    Detect the language of the given text.
    Returns primary language with confidence and alternatives.
    """
    start = time.time()

    try:
        # Get primary detection
        primary_code = detect(request.text)

        # Get all language probabilities
        lang_probs = detect_langs(request.text)

        # Build alternatives list (exclude primary)
        alternatives = []
        primary_confidence = 0.0

        for lang_prob in lang_probs:
            code = str(lang_prob.lang)
            prob = round(lang_prob.prob, 4)

            if code == primary_code:
                primary_confidence = prob
            else:
                alternatives.append({
                    "language": LANGUAGE_NAMES.get(code, code),
                    "code": code,
                    "confidence": prob,
                })

        latency_ms = (time.time() - start) * 1000

        return LanguageResponse(
            language=LANGUAGE_NAMES.get(primary_code, primary_code),
            code=primary_code,
            confidence=primary_confidence,
            alternatives=alternatives[:5],  # Top 5 alternatives
            latency_ms=round(latency_ms, 2),
        )

    except LangDetectException as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Language detection failed: {str(e)}. "
                   "Ensure the text is long enough for detection.",
        )
