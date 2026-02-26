"""
Pydantic response schemas for API output serialization.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime


class SpamResponse(BaseModel):
    """Response for spam detection."""
    is_spam: bool
    confidence: float = Field(..., ge=0, le=1)
    label: str  # "spam" or "ham"
    model_version: str = "1.0"
    latency_ms: float


class SpamBatchResponse(BaseModel):
    """Response for batch spam detection."""
    results: List[SpamResponse]
    total: int
    latency_ms: float


class SentimentResponse(BaseModel):
    """Response for sentiment analysis."""
    sentiment: str  # positive, negative, neutral
    confidence: float = Field(..., ge=0, le=1)
    scores: Dict[str, float]
    model_used: str  # "distilbert" or "sklearn"
    latency_ms: float


class SentimentBatchResponse(BaseModel):
    """Response for batch sentiment analysis."""
    results: List[SentimentResponse]
    total: int
    latency_ms: float


class SummarizationResponse(BaseModel):
    """Response for text summarization."""
    summary: str
    original_length: int
    summary_length: int
    compression_ratio: float
    method: str
    num_sentences: int
    latency_ms: float


class SummarizationMethodsResponse(BaseModel):
    """Available summarization methods."""
    methods: List[Dict[str, str]]


class LanguageResponse(BaseModel):
    """Response for language detection."""
    language: str
    code: str
    confidence: float = Field(..., ge=0, le=1)
    alternatives: List[Dict[str, float]]
    latency_ms: float


class TokenResponse(BaseModel):
    """JWT token response."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    """User information response."""
    id: int
    username: str
    email: str
    tier: str
    is_active: bool
    created_at: datetime
    total_requests: int = 0


class RegisterResponse(BaseModel):
    """Registration response."""
    id: int
    username: str
    email: str
    api_key: str
    tier: str
    message: str = "Registration successful"


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    status_code: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str
    environment: str
    models_loaded: Dict[str, bool]
