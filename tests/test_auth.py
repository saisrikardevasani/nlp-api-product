"""
Tests for the authentication endpoints.
"""

import pytest


class TestAuth:
    """Test authentication endpoints."""

    def test_register_user(self, client):
        """Test successful user registration."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "username": "newuser_reg",
                "email": "newuser_reg@example.com",
                "password": "securepassword123",
            },
        )
        assert response.status_code == 201
        data = response.json()
        assert data["username"] == "newuser_reg"
        assert data["email"] == "newuser_reg@example.com"
        assert "api_key" in data
        assert len(data["api_key"]) == 64  # hex(32) = 64 chars
        assert data["tier"] == "free"

    def test_register_duplicate_username(self, client, registered_user):
        """Test registration with duplicate username fails."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "username": registered_user["username"],
                "email": "different@example.com",
                "password": "password123",
            },
        )
        assert response.status_code == 400
        assert "already registered" in response.json()["detail"]

    def test_register_duplicate_email(self, client, registered_user):
        """Test registration with duplicate email fails."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "username": "different_user",
                "email": registered_user["email"],
                "password": "password123",
            },
        )
        assert response.status_code == 400
        assert "already registered" in response.json()["detail"]

    def test_login_success(self, client, registered_user):
        """Test successful login returns JWT token."""
        response = client.post(
            "/api/v1/auth/token",
            json={
                "username": registered_user["username"],
                "password": registered_user["password"],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert data["expires_in"] > 0

    def test_login_invalid_password(self, client, registered_user):
        """Test login with wrong password fails."""
        response = client.post(
            "/api/v1/auth/token",
            json={
                "username": registered_user["username"],
                "password": "wrongpassword",
            },
        )
        assert response.status_code == 401
        assert "Invalid" in response.json()["detail"]

    def test_login_nonexistent_user(self, client):
        """Test login with non-existent user fails."""
        response = client.post(
            "/api/v1/auth/token",
            json={
                "username": "nonexistent_user_xyz",
                "password": "password123",
            },
        )
        assert response.status_code == 401

    def test_get_me_authenticated(self, client, auth_headers):
        """Test /auth/me returns user info when authenticated."""
        response = client.get(
            "/api/v1/auth/me", headers=auth_headers
        )
        assert response.status_code == 200
        data = response.json()
        assert "username" in data
        assert "email" in data
        assert "tier" in data
        assert data["is_active"] is True

    def test_get_me_unauthenticated(self, client):
        """Test /auth/me fails without token."""
        response = client.get("/api/v1/auth/me")
        assert response.status_code == 401

    def test_get_me_invalid_token(self, client):
        """Test /auth/me fails with invalid token."""
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalid_token_xyz"},
        )
        assert response.status_code == 401

    def test_register_short_password(self, client):
        """Test registration with too-short password fails."""
        response = client.post(
            "/api/v1/auth/register",
            json={
                "username": "shortpw_user",
                "email": "short@example.com",
                "password": "abc",
            },
        )
        assert response.status_code == 422
