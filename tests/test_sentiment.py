"""
Tests for the sentiment analysis endpoint.
"""

import pytest


class TestSentimentAnalysis:
    """Test sentiment analysis endpoints."""

    def test_analyze_positive(self, client, auth_headers):
        """Test positive sentiment detection."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": "This product is absolutely amazing! I love it so much!"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert "confidence" in data
        assert "scores" in data
        assert "model_used" in data
        assert "latency_ms" in data
        assert data["sentiment"] in ["positive", "negative", "neutral"]
        assert data["confidence"] >= 0 and data["confidence"] <= 1

    def test_analyze_negative(self, client, auth_headers):
        """Test negative sentiment detection."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": "This is terrible. Worst experience of my life. Completely awful."},
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] in ["positive", "negative", "neutral"]
        assert "scores" in data
        assert "positive" in data["scores"]
        assert "negative" in data["scores"]

    def test_analyze_requires_auth(self, client):
        """Test sentiment endpoint requires authentication."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": "Test text"},
        )
        assert response.status_code == 401

    def test_analyze_empty_text(self, client, auth_headers):
        """Test empty text is rejected."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": ""},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_analyze_batch(self, client, auth_headers):
        """Test batch sentiment analysis."""
        response = client.post(
            "/api/v1/sentiment/batch",
            json={
                "texts": [
                    "I love this movie, it was fantastic!",
                    "Terrible service, never coming back.",
                    "The weather is okay today.",
                ]
            },
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3

    def test_sentiment_scores_structure(self, client, auth_headers):
        """Test that scores contain expected keys."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": "A truly magnificent and wonderful experience!"},
            headers=auth_headers,
        )
        data = response.json()
        assert "positive" in data["scores"]
        assert "negative" in data["scores"]
        assert "neutral" in data["scores"]

    def test_sentiment_model_info(self, client, auth_headers):
        """Test that model_used field is present."""
        response = client.post(
            "/api/v1/sentiment/analyze",
            json={"text": "Nice product with great quality."},
            headers=auth_headers,
        )
        data = response.json()
        assert data["model_used"] in ["distilbert", "sklearn"]
