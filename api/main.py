"""
FastAPI Main Application.
Registers all routers, middleware, Prometheus metrics, CORS,
and custom exception handlers.
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import settings
from api.database.db import init_db
from api.middleware.logging_middleware import LoggingMiddleware
from api.routers import auth, spam, sentiment, summarization, language
from api.schemas.responses import HealthResponse

# -------------------------------------------------------------------
# Logging
# -------------------------------------------------------------------
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("nlp_api.log", mode="a"),
    ],
)
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# Track loaded models
# -------------------------------------------------------------------
models_loaded = {"spam": False, "sentiment_sklearn": False,
                 "sentiment_distilbert": False}


# -------------------------------------------------------------------
# Lifespan (startup / shutdown)
# -------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # ---- STARTUP ----
    logger.info("Starting NLP API Product v%s (%s)",
                settings.APP_VERSION, settings.ENVIRONMENT)

    # Init database tables
    init_db()
    logger.info("Database initialized")

    # Load ML models
    try:
        spam.load_spam_model()
        models_loaded["spam"] = spam._spam_model is not None
    except Exception as e:
        logger.error("Failed to load spam model: %s", e)

    try:
        sentiment.load_sentiment_models()
        models_loaded["sentiment_sklearn"] = (
            sentiment._sklearn_model is not None
        )
        models_loaded["sentiment_distilbert"] = (
            sentiment._distilbert_pipeline is not None
        )
    except Exception as e:
        logger.error("Failed to load sentiment models: %s", e)

    # Download NLTK data for sumy
    try:
        import nltk
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
    except Exception as e:
        logger.warning("NLTK download failed: %s", e)

    logger.info("Models loaded: %s", models_loaded)
    logger.info("API ready to serve requests")

    yield  # ---- APP IS RUNNING ----

    # ---- SHUTDOWN ----
    logger.info("Shutting down NLP API Product...")


# -------------------------------------------------------------------
# Create App
# -------------------------------------------------------------------
app = FastAPI(
    title=settings.APP_TITLE,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# -------------------------------------------------------------------
# CORS
# -------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------------------------------------------
# Custom Logging Middleware
# -------------------------------------------------------------------
app.add_middleware(LoggingMiddleware)

# -------------------------------------------------------------------
# Prometheus Metrics
# -------------------------------------------------------------------
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")
    logger.info("Prometheus metrics enabled at /metrics")
except ImportError:
    logger.warning("prometheus-fastapi-instrumentator not installed")

# -------------------------------------------------------------------
# Include Routers
# -------------------------------------------------------------------
API_PREFIX = "/api/v1"

app.include_router(auth.router, prefix=API_PREFIX)
app.include_router(spam.router, prefix=API_PREFIX)
app.include_router(sentiment.router, prefix=API_PREFIX)
app.include_router(summarization.router, prefix=API_PREFIX)
app.include_router(language.router, prefix=API_PREFIX)


# -------------------------------------------------------------------
# Exception Handlers (always return JSON, never HTML)
# -------------------------------------------------------------------
@app.exception_handler(404)
async def not_found_handler(request: Request, exc):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error": "Not Found",
                 "detail": str(exc.detail) if hasattr(exc, "detail") else "Resource not found",
                 "status_code": 404},
    )


@app.exception_handler(500)
async def internal_error_handler(request: Request, exc):
    logger.error("Internal server error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal Server Error",
                 "detail": "An unexpected error occurred",
                 "status_code": 500},
    )


@app.exception_handler(422)
async def validation_error_handler(request: Request, exc):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"error": "Validation Error",
                 "detail": str(exc.detail) if hasattr(exc, "detail") else "Invalid input",
                 "status_code": 422},
    )


# -------------------------------------------------------------------
# Health Check
# -------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint for monitoring and load balancers."""
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        models_loaded=models_loaded,
    )


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.APP_TITLE,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }
