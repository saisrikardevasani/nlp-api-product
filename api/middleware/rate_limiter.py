"""
Rate limiting middleware using Redis (or fakeredis for local dev).
Implements sliding window counter per API key with tier-based limits.
"""

import time
import logging
from typing import Optional

from fastapi import Request, HTTPException, status, Depends
from sqlalchemy.orm import Session

from api.config import settings
from api.database.db import get_db
from api.database.models import User

logger = logging.getLogger(__name__)

# Redis client (lazy initialization)
_redis_client = None


def get_redis_client():
    """Get or create the Redis client."""
    global _redis_client
    if _redis_client is None:
        if settings.use_fakeredis:
            import fakeredis
            _redis_client = fakeredis.FakeRedis(decode_responses=True)
            logger.info("Using fakeredis for rate limiting")
        else:
            import redis
            _redis_client = redis.from_url(
                settings.REDIS_URL, decode_responses=True
            )
            logger.info(f"Using Redis at {settings.REDIS_URL}")
    return _redis_client


def reset_redis_client():
    """Reset the Redis client (used in tests)."""
    global _redis_client
    _redis_client = None


class RateLimiter:
    """
    Sliding window rate limiter.
    Tracks request counts per API key in 60-second windows.
    """

    def __init__(self):
        self.window_seconds = 60

    def _get_limit_for_tier(self, tier: str) -> int:
        """Get the rate limit based on user tier."""
        if tier == "pro":
            return settings.RATE_LIMIT_PER_MINUTE_PRO
        return settings.RATE_LIMIT_PER_MINUTE_FREE

    def check_rate_limit(
        self, api_key: str, tier: str = "free"
    ) -> dict:
        """
        Check if the request is within the rate limit.
        Returns a dict with limit info.
        Raises HTTPException with 429 if limit exceeded.
        """
        redis_client = get_redis_client()
        limit = self._get_limit_for_tier(tier)
        now = time.time()
        window_key = f"rate_limit:{api_key}:{int(now // self.window_seconds)}"

        # Increment the counter
        current_count = redis_client.incr(window_key)

        # Set expiry on first request in window
        if current_count == 1:
            redis_client.expire(window_key, self.window_seconds + 1)

        # Check if over limit
        remaining = max(0, limit - current_count)
        reset_time = int(
            (int(now // self.window_seconds) + 1) * self.window_seconds
        )

        rate_info = {
            "limit": limit,
            "remaining": remaining,
            "reset": reset_time,
            "current": current_count,
        }

        if current_count > limit:
            retry_after = reset_time - int(now)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. {limit} requests per minute allowed.",
                headers={
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_time),
                },
            )

        return rate_info


# Singleton instance
rate_limiter = RateLimiter()


async def check_rate_limit_dependency(
    request: Request,
    db: Session = Depends(get_db),
):
    """
    FastAPI dependency for rate limiting.
    Extracts the API key from the authenticated user and checks the limit.
    """
    # Try to get user from request state (set by auth middleware)
    user: Optional[User] = getattr(request.state, "user", None)

    if user:
        rate_info = rate_limiter.check_rate_limit(
            api_key=user.api_key, tier=user.tier
        )
        # Attach rate limit info to request state for response headers
        request.state.rate_limit_info = rate_info
    else:
        # For unauthenticated endpoints, rate limit by IP
        client_ip = request.client.host if request.client else "unknown"
        rate_info = rate_limiter.check_rate_limit(
            api_key=f"ip:{client_ip}", tier="free"
        )
        request.state.rate_limit_info = rate_info

    return rate_info
