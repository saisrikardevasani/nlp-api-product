"""
SQLAlchemy ORM models for the application database.
"""

from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Boolean, ForeignKey
)
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from api.database.db import Base


class User(Base):
    """User accounts for API access."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(50), unique=True, index=True, nullable=False)
    email = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    api_key = Column(String(64), unique=True, index=True, nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    is_active = Column(Boolean, default=True)
    tier = Column(String(10), default="free")  # free or pro

    request_logs = relationship("RequestLog", back_populates="user")


class RequestLog(Base):
    """Log of every API request for analytics and auditing."""
    __tablename__ = "request_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    endpoint = Column(String(200), nullable=False)
    method = Column(String(10), nullable=False)
    input_text_length = Column(Integer, nullable=True)
    prediction = Column(String(100), nullable=True)
    confidence = Column(Float, nullable=True)
    latency_ms = Column(Float, nullable=True)
    status_code = Column(Integer, nullable=True)
    ip_address = Column(String(45), nullable=True)
    timestamp = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )

    user = relationship("User", back_populates="request_logs")


class RateLimitLog(Base):
    """Track rate limit windows per API key."""
    __tablename__ = "rate_limit_logs"

    id = Column(Integer, primary_key=True, index=True)
    api_key = Column(String(64), nullable=False, index=True)
    endpoint = Column(String(200), nullable=False)
    request_count = Column(Integer, default=0)
    window_start = Column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
