"""
Text Summarization API Router.
Uses sumy library with multiple extractive summarization algorithms.
"""

import time
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from api.auth.jwt_handler import get_current_user
from api.database.models import User
from api.middleware.rate_limiter import check_rate_limit_dependency
from api.schemas.requests import SummarizationInput
from api.schemas.responses import (
    SummarizationResponse,
    SummarizationMethodsResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/summarization", tags=["Text Summarization"])

# Available summarization methods
METHODS = {
    "lsa": {
        "name": "LSA (Latent Semantic Analysis)",
        "description": "Uses singular value decomposition for topic extraction",
    },
    "lexrank": {
        "name": "LexRank",
        "description": "Graph-based method using eigenvector centrality",
    },
    "luhn": {
        "name": "Luhn",
        "description": "Classic frequency-based summarization algorithm",
    },
}


def _get_summarizer(method: str):
    """Get the appropriate sumy summarizer."""
    if method == "lsa":
        from sumy.summarizers.lsa import LsaSummarizer
        return LsaSummarizer()
    elif method == "lexrank":
        from sumy.summarizers.lex_rank import LexRankSummarizer
        return LexRankSummarizer()
    elif method == "luhn":
        from sumy.summarizers.luhn import LuhnSummarizer
        return LuhnSummarizer()
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown method: {method}. "
                   f"Available: {list(METHODS.keys())}",
        )


def _summarize_text(text: str, num_sentences: int, method: str) -> dict:
    """Run extractive summarization."""
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.nlp.stemmers import Stemmer

    start = time.time()

    # Parse the input text
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    stemmer = Stemmer("english")

    # Get summarizer
    summarizer = _get_summarizer(method)
    summarizer.stem_word = stemmer

    # Generate summary
    sentences = summarizer(parser.document, num_sentences)
    summary = " ".join(str(sentence) for sentence in sentences)

    latency_ms = (time.time() - start) * 1000

    original_length = len(text)
    summary_length = len(summary)
    compression_ratio = (
        round(summary_length / original_length, 4)
        if original_length > 0
        else 0
    )

    return {
        "summary": summary,
        "original_length": original_length,
        "summary_length": summary_length,
        "compression_ratio": compression_ratio,
        "method": method,
        "num_sentences": num_sentences,
        "latency_ms": round(latency_ms, 2),
    }


@router.post("/summarize", response_model=SummarizationResponse)
async def summarize_text(
    request: SummarizationInput,
    current_user: User = Depends(get_current_user),
    _rate_limit=Depends(check_rate_limit_dependency),
):
    """
    Summarize the input text using extractive summarization.
    Supports LSA, LexRank, and Luhn algorithms.
    """
    try:
        result = _summarize_text(
            request.text, request.num_sentences, request.method
        )
        return SummarizationResponse(**result)
    except ImportError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Summarization dependencies not available: {e}",
        )


@router.get("/methods", response_model=SummarizationMethodsResponse)
async def list_methods(
    current_user: User = Depends(get_current_user),
):
    """List available summarization algorithms."""
    methods_list = [
        {"key": key, **value} for key, value in METHODS.items()
    ]
    return SummarizationMethodsResponse(methods=methods_list)
