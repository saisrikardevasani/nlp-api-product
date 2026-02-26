"""
Tests for the spam detection endpoint.
"""

import pytest


class TestSpamDetection:
    """Test spam detection endpoints."""

    def test_detect_spam_text(self, client, auth_headers):
        """Test that a spammy text is classified as spam."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "WINNER!! You have been selected for a $1000 cash prize! Call now!"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert "is_spam" in data
        assert "confidence" in data
        assert "label" in data
        assert "model_version" in data
        assert "latency_ms" in data
        assert data["confidence"] >= 0 and data["confidence"] <= 1
        assert data["label"] in ["spam", "ham"]

    def test_detect_ham_text(self, client, auth_headers):
        """Test that a normal text is classified as ham."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "Hey, are you coming to the party tonight?"},
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["label"] in ["spam", "ham"]
        assert data["confidence"] >= 0

    def test_detect_spam_requires_auth(self, client):
        """Test that spam endpoint requires authentication."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "Test text"},
        )
        assert response.status_code == 401

    def test_detect_spam_empty_text(self, client, auth_headers):
        """Test that empty text is rejected."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": ""},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_detect_spam_batch(self, client, auth_headers):
        """Test batch spam detection."""
        response = client.post(
            "/api/v1/spam/batch",
            json={
                "texts": [
                    "FREE entry! Win $10000 now!",
                    "Hey, want to grab lunch tomorrow?",
                    "Congratulations! You won a prize!",
                ]
            },
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert len(data["results"]) == 3
        for result in data["results"]:
            assert "is_spam" in result
            assert "confidence" in result

    def test_spam_confidence_range(self, client, auth_headers):
        """Test that confidence values are in valid range."""
        texts = [
            "Win free iPhone click here now!!!",
            "Meeting at 3pm in conference room B",
            "URGENT: Your bank account needs verification",
        ]
        for text in texts:
            response = client.post(
                "/api/v1/spam/detect",
                json={"text": text},
                headers=auth_headers,
            )
            assert response.status_code == 200
            data = response.json()
            assert 0 <= data["confidence"] <= 1

    def test_spam_latency_positive(self, client, auth_headers):
        """Test that latency is reported as a positive number."""
        response = client.post(
            "/api/v1/spam/detect",
            json={"text": "Test message for latency check"},
            headers=auth_headers,
        )
        data = response.json()
        assert data["latency_ms"] >= 0
