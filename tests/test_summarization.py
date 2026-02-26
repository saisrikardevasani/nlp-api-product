"""
Tests for the text summarization endpoint.
"""

import pytest

LONG_TEXT = (
    "Artificial intelligence has transformed the way we interact with technology. "
    "Machine learning algorithms can now process vast amounts of data at unprecedented speeds. "
    "Natural language processing enables computers to understand and generate human language. "
    "Deep learning models have achieved remarkable results in image recognition and speech processing. "
    "The field continues to evolve rapidly, with new breakthroughs occurring every month. "
    "Researchers are exploring ways to make AI more efficient and accessible to everyone. "
    "Ethical considerations around AI development have become increasingly important. "
    "Governments worldwide are developing frameworks to regulate AI technologies. "
    "The impact of AI on the job market is a topic of ongoing debate among economists. "
    "Despite challenges, the potential benefits of AI for society are enormous. "
    "Healthcare applications of AI include disease diagnosis and drug discovery. "
    "Autonomous vehicles powered by AI are being tested on roads around the world. "
    "AI-powered chatbots and virtual assistants have become commonplace in customer service. "
    "The integration of AI into education promises personalized learning experiences for students."
)


class TestSummarization:
    """Test text summarization endpoints."""

    def test_summarize_text(self, client, auth_headers):
        """Test basic text summarization."""
        response = client.post(
            "/api/v1/summarization/summarize",
            json={"text": LONG_TEXT, "num_sentences": 3},
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert "summary" in data
        assert "original_length" in data
        assert "summary_length" in data
        assert "compression_ratio" in data
        assert "method" in data
        assert "latency_ms" in data

    def test_summary_shorter_than_original(self, client, auth_headers):
        """Test that summary is shorter than original text."""
        response = client.post(
            "/api/v1/summarization/summarize",
            json={"text": LONG_TEXT, "num_sentences": 2},
            headers=auth_headers,
        )
        data = response.json()
        assert data["summary_length"] < data["original_length"]
        assert data["compression_ratio"] < 1.0

    def test_summarize_with_methods(self, client, auth_headers):
        """Test all summarization methods."""
        for method in ["lsa", "lexrank", "luhn"]:
            response = client.post(
                "/api/v1/summarization/summarize",
                json={
                    "text": LONG_TEXT,
                    "num_sentences": 3,
                    "method": method,
                },
                headers=auth_headers,
            )
            assert response.status_code == 200
            data = response.json()
            assert data["method"] == method
            assert len(data["summary"]) > 0

    def test_summarize_requires_auth(self, client):
        """Test summarization requires authentication."""
        response = client.post(
            "/api/v1/summarization/summarize",
            json={"text": LONG_TEXT, "num_sentences": 3},
        )
        assert response.status_code == 401

    def test_summarize_short_text_rejected(self, client, auth_headers):
        """Test that text shorter than minimum is rejected."""
        response = client.post(
            "/api/v1/summarization/summarize",
            json={"text": "Too short.", "num_sentences": 3},
            headers=auth_headers,
        )
        assert response.status_code == 422

    def test_list_methods(self, client, auth_headers):
        """Test listing available summarization methods."""
        response = client.get(
            "/api/v1/summarization/methods",
            headers=auth_headers,
        )
        assert response.status_code == 200
        data = response.json()
        assert "methods" in data
        assert len(data["methods"]) >= 3
        method_keys = [m["key"] for m in data["methods"]]
        assert "lsa" in method_keys
        assert "lexrank" in method_keys
        assert "luhn" in method_keys

    def test_summarize_num_sentences(self, client, auth_headers):
        """Test that num_sentences parameter is respected."""
        response = client.post(
            "/api/v1/summarization/summarize",
            json={"text": LONG_TEXT, "num_sentences": 1},
            headers=auth_headers,
        )
        data = response.json()
        assert data["num_sentences"] == 1
