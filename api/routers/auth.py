"""
Authentication router.
Provides user registration, login (JWT token), and user info endpoints.
"""

import secrets
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from api.auth.jwt_handler import (
    create_access_token,
    get_current_user,
    get_password_hash,
    verify_password,
)
from api.config import settings
from api.database.db import get_db
from api.database.models import User, RequestLog
from api.schemas.requests import AuthCredentials, RegisterRequest
from api.schemas.responses import (
    RegisterResponse,
    TokenResponse,
    UserResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    """Register a new user account and return an API key."""
    # Check if username already exists
    if db.query(User).filter(User.username == request.username).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered",
        )

    # Check if email already exists
    if db.query(User).filter(User.email == request.email).first():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    # Create user
    api_key = secrets.token_hex(32)
    user = User(
        username=request.username,
        email=request.email,
        hashed_password=get_password_hash(request.password),
        api_key=api_key,
        tier="free",
        is_active=True,
        created_at=datetime.now(timezone.utc),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return RegisterResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        api_key=user.api_key,
        tier=user.tier,
    )


@router.post("/token", response_model=TokenResponse)
async def login(credentials: AuthCredentials, db: Session = Depends(get_db)):
    """Authenticate user and return a JWT access token."""
    user = (
        db.query(User)
        .filter(User.username == credentials.username)
        .first()
    )

    if not user or not verify_password(
        credentials.password, user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    access_token = create_access_token(data={"sub": user.username})

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get current user info and usage stats."""
    total_requests = (
        db.query(RequestLog)
        .filter(RequestLog.user_id == current_user.id)
        .count()
    )

    return UserResponse(
        id=current_user.id,
        username=current_user.username,
        email=current_user.email,
        tier=current_user.tier,
        is_active=current_user.is_active,
        created_at=current_user.created_at,
        total_requests=total_requests,
    )
