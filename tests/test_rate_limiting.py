"""
Tests for rate limiting.
"""

import pytest
from api.middleware.rate_limiter import reset_redis_client


class TestRateLimiting:
    """Test rate limiting functionality."""

    def test_requests_within_limit(self, client, auth_headers):
        """Test that requests within the limit succeed."""
        reset_redis_client()
        # Free tier: 10 requests/minute
        for i in range(5):
            response = client.get(
                "/api/v1/auth/me", headers=auth_headers
            )
            assert response.status_code == 200, (
                f"Request {i+1} should succeed"
            )

    def test_rate_limit_exceeded(self, client, auth_headers):
        """Test that the 11th request in 1 minute returns 429."""
        reset_redis_client()
        # Make 10 requests (at the limit)
        for i in range(10):
            response = client.post(
                "/api/v1/spam/detect",
                json={"text": f"Test message number {i}"},
                headers=auth_headers,
            )
            # First 10 should succeed (200) or model not loaded (503)
            assert response.status_code in [200, 503], (
                f"Request {i+1} failed unexpectedly with {response.status_code}"
            )

        # 11th request should be rate limited
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "This should be rate limited"},
            headers=auth_headers,
        )
        assert response.status_code == 429
        assert "Rate limit exceeded" in response.json()["detail"]

    def test_rate_limit_headers(self, client, auth_headers):
        """Test that rate limit headers are set on 429 response."""
        reset_redis_client()
        # Exhaust rate limit
        for i in range(11):
            response = client.post(
                "/api/v1/spam/detect",
                json={"text": f"Message {i}"},
                headers=auth_headers,
            )

        # Check the 429 response has proper headers
        assert response.status_code == 429
        assert "Retry-After" in response.headers
        assert "X-RateLimit-Limit" in response.headers
        assert "X-RateLimit-Remaining" in response.headers

    def test_different_endpoints_share_limit(self, client, auth_headers):
        """Test that rate limit is shared across endpoints per API key."""
        reset_redis_client()
        # Use up limit across different endpoints
        for i in range(5):
            client.post(
                "/api/v1/spam/detect",
                json={"text": f"Spam test {i}"},
                headers=auth_headers,
            )
        for i in range(5):
            client.post(
                "/api/v1/sentiment/analyze",
                json={"text": f"Sentiment test {i}"},
                headers=auth_headers,
            )

        # 11th request should fail
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "Should be rate limited"},
            headers=auth_headers,
        )
        assert response.status_code == 429

    def test_unauthenticated_not_rate_limited_by_api_key(self, client):
        """Test that unauthenticated requests still require auth."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "Test"},
        )
        # Should get 401 (unauthorized), not 429
        assert response.status_code == 401
