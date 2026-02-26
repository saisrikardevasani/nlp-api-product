"""
Pydantic request schemas for API input validation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class TextInput(BaseModel):
    """Single text input for NLP processing."""
    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="Text to analyze"
    )


class BatchTextInput(BaseModel):
    """Batch text input for processing multiple texts."""
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze"
    )


class SummarizationInput(BaseModel):
    """Input for text summarization."""
    text: str = Field(
        ...,
        min_length=50,
        max_length=100000,
        description="Text to summarize"
    )
    num_sentences: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Number of sentences in the summary"
    )
    method: Optional[str] = Field(
        default="lsa",
        description="Summarization method: lsa, lexrank, or luhn"
    )


class AuthCredentials(BaseModel):
    """Login credentials."""
    username: str = Field(
        ..., min_length=3, max_length=50,
        description="Username"
    )
    password: str = Field(
        ..., min_length=6, max_length=100,
        description="Password"
    )


class RegisterRequest(BaseModel):
    """User registration request."""
    username: str = Field(
        ..., min_length=3, max_length=50,
        description="Desired username"
    )
    email: str = Field(
        ..., description="Email address"
    )
    password: str = Field(
        ..., min_length=6, max_length=100,
        description="Password"
    )
