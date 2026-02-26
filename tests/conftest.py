"""
Shared pytest fixtures for the NLP API test suite.
Provides a TestClient with auth token, fakeredis, and test database.
"""

import os
import sys
import secrets

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure project root is in path
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# Set test environment BEFORE importing app
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = "sqlite:///./test_nlp_api.db"
os.environ["SECRET_KEY"] = "test-secret-key-for-testing"
os.environ["REDIS_URL"] = ""  # Use fakeredis


from api.database.db import Base, get_db  # noqa: E402
from api.main import app  # noqa: E402
from api.middleware.rate_limiter import reset_redis_client  # noqa: E402

# Test database
TEST_DATABASE_URL = "sqlite:///./test_nlp_api.db"
test_engine = create_engine(
    TEST_DATABASE_URL, connect_args={"check_same_thread": False}
)
TestSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=test_engine
)


def override_get_db():
    """Override the database dependency for tests."""
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    """Create test database tables once for the session."""
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)
    # Cleanup test database file
    if os.path.exists("./test_nlp_api.db"):
        os.remove("./test_nlp_api.db")


@pytest.fixture(scope="session")
def session_client(setup_test_db):
    """
    Session-scoped TestClient that uses context manager
    so the lifespan (startup/shutdown with model loading) runs.
    """
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    """Reset the rate limiter before each test."""
    reset_redis_client()
    yield


@pytest.fixture
def client(session_client):
    """Provide a TestClient instance (delegates to session client)."""
    return session_client


@pytest.fixture
def test_user_data():
    """Generate unique test user credentials."""
    unique = secrets.token_hex(4)
    return {
        "username": f"testuser_{unique}",
        "email": f"test_{unique}@example.com",
        "password": "testpassword123",
    }


@pytest.fixture
def registered_user(client, test_user_data):
    """Register a test user and return user data + API key."""
    response = client.post(
        "/api/v1/auth/register", json=test_user_data
    )
    assert response.status_code == 201
    data = response.json()
    return {**test_user_data, "api_key": data["api_key"], "id": data["id"]}


@pytest.fixture
def auth_token(client, registered_user):
    """Get a JWT token for the registered test user."""
    response = client.post(
        "/api/v1/auth/token",
        json={
            "username": registered_user["username"],
            "password": registered_user["password"],
        },
    )
    assert response.status_code == 200
    return response.json()["access_token"]


@pytest.fixture
def auth_headers(auth_token):
    """Provide authorization headers with Bearer token."""
    return {"Authorization": f"Bearer {auth_token}"}
