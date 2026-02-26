# 🧠 NLP API Product — Production-Grade Multi-Feature NLP REST API

[![CI/CD Pipeline](https://github.com/saisrikardevasani/nlp-api-product/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/saisrikardevasani/nlp-api-product/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **production-ready REST API** that wraps multiple ML models to provide 4 NLP services — **Spam Detection**, **Sentiment Analysis**, **Text Summarization**, and **Language Detection**. Built with security, observability, testing, and deployment best practices.

---

## 🎯 Key Features

- **4 NLP Endpoints** — Spam detection, sentiment analysis, extractive summarization, language detection
- **JWT Authentication** — Secure user registration and token-based access
- **Tier-Based Rate Limiting** — Free (10 req/min) and Pro (100 req/min) via Redis sliding-window
- **Request Logging** — Every request logged to SQLite with latency, status, and user info (privacy-first: no input text logged)
- **Prometheus Metrics** — Built-in `/metrics` endpoint for monitoring
- **Dual Sentiment Models** — DistilBERT (primary, high accuracy) with sklearn fallback
- **Batch Processing** — All NLP endpoints support single and batch requests
- **Dockerized** — Production and dev Docker configurations with health checks
- **CI/CD Ready** — GitHub Actions pipeline with linting, testing, coverage, and Docker build
- **36 Passing Tests** — Comprehensive test suite covering auth, all endpoints, and rate limiting

---

## 📋 Table of Contents

- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [API Documentation](#-api-documentation)
- [Authentication Guide](#-authentication-guide)
- [Rate Limiting](#-rate-limiting)
- [NLP Endpoints](#-nlp-endpoints)
- [Model Training](#-model-training)
- [Docker Deployment](#-docker-deployment)
- [Testing](#-testing)
- [Monitoring](#-monitoring)
- [CI/CD Pipeline](#-cicd-pipeline)
- [Environment Variables](#-environment-variables)

---

## 🛠 Tech Stack

| Category | Technology |
|----------|-----------|
| **API Framework** | FastAPI 0.104 + Uvicorn |
| **ML Models** | scikit-learn (TF-IDF + MultinomialNB, LogisticRegression) |
| **Deep Learning** | HuggingFace Transformers (DistilBERT-SST2) |
| **Summarization** | sumy (LSA, LexRank, Luhn algorithms) |
| **Language Detection** | langdetect |
| **Authentication** | JWT via python-jose + bcrypt password hashing |
| **Rate Limiting** | Redis (production) / fakeredis (dev) |
| **Database** | SQLite + SQLAlchemy ORM |
| **Monitoring** | Prometheus + prometheus-fastapi-instrumentator |
| **Testing** | pytest + httpx (36 tests, 5 test files) |
| **CI/CD** | GitHub Actions |
| **Containerization** | Docker + docker-compose |

---

## 📁 Project Structure

```
nlp-api-product/
├── .github/
│   └── workflows/
│       └── ci-cd.yml              # GitHub Actions CI/CD pipeline
├── api/
│   ├── main.py                    # FastAPI app, lifespan, middleware, routers
│   ├── config.py                  # Pydantic BaseSettings configuration
│   ├── auth/
│   │   └── jwt_handler.py         # JWT create/verify, password hashing
│   ├── database/
│   │   ├── db.py                  # SQLAlchemy engine + session
│   │   └── models.py             # User, RequestLog, RateLimitLog tables
│   ├── middleware/
│   │   ├── rate_limiter.py        # Sliding-window rate limiter (Redis/fakeredis)
│   │   └── logging_middleware.py  # Request logging to SQLite + JSON
│   ├── routers/
│   │   ├── auth.py                # Register, login, user info
│   │   ├── spam.py                # Spam detection (single + batch)
│   │   ├── sentiment.py           # Sentiment analysis (DistilBERT + sklearn)
│   │   ├── summarization.py       # Extractive summarization (LSA/LexRank/Luhn)
│   │   └── language.py            # Language detection
│   └── schemas/
│       ├── requests.py            # Pydantic input validation models
│       └── responses.py           # Pydantic output serialization models
├── models/
│   ├── train_spam.py              # Spam model training script
│   ├── train_sentiment.py         # Sentiment model training script
│   └── saved/                     # Trained model files (.pkl)
│       ├── spam_model.pkl
│       ├── spam_vectorizer.pkl
│       └── sentiment_model.pkl
├── tests/
│   ├── conftest.py                # Shared fixtures (TestClient, auth helpers)
│   ├── test_auth.py               # Auth endpoint tests (10 tests)
│   ├── test_spam.py               # Spam endpoint tests (7 tests)
│   ├── test_sentiment.py          # Sentiment endpoint tests (7 tests)
│   ├── test_summarization.py      # Summarization tests (7 tests)
│   └── test_rate_limiting.py      # Rate limiter tests (5 tests)
├── docker/
│   ├── Dockerfile                 # Production (multi-stage, non-root)
│   └── Dockerfile.dev             # Development (hot reload)
├── docker-compose.yml             # Production: api + redis + prometheus
├── docker-compose.dev.yml         # Development: with volume mounts
├── prometheus.yml                 # Prometheus scrape configuration
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── .gitignore                     # Git ignore rules
├── PROJECT.md                     # Detailed project documentation
└── README.md                      # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip
- (Optional) Docker & docker-compose

### 1. Clone the Repository

```bash
git clone https://github.com/saisrikardevasani/nlp-api-product.git
cd nlp-api-product
```

### 2. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

### 3. Setup Environment

```bash
cp .env.example .env
# Defaults work for local dev — edit for production
```

### 4. Download NLTK Data (required for summarization)

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 5. Train ML Models

```bash
python models/train_spam.py       # Trains spam detection (98.3% accuracy)
python models/train_sentiment.py  # Trains sentiment analysis (85% sklearn + DistilBERT)
```

### 6. Start the API

```bash
uvicorn api.main:app --reload
```

### 7. Open Swagger UI

Visit **[http://localhost:8000/docs](http://localhost:8000/docs)** to explore all endpoints interactively.

---

## 📖 API Documentation

### Base URL

```
http://localhost:8000/api/v1
```

### All Endpoints

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| `POST` | `/auth/register` | ❌ | Create user account, get API key |
| `POST` | `/auth/token` | ❌ | Login, get JWT access token |
| `GET` | `/auth/me` | ✅ | Get current user info + usage stats |
| `POST` | `/spam/detect` | ✅ | Classify single text as spam/ham |
| `POST` | `/spam/batch` | ✅ | Classify multiple texts |
| `POST` | `/sentiment/analyze` | ✅ | Analyze sentiment of text |
| `POST` | `/sentiment/batch` | ✅ | Batch sentiment analysis |
| `POST` | `/summarization/summarize` | ✅ | Summarize text (extractive) |
| `GET` | `/summarization/methods` | ✅ | List available summarization algorithms |
| `POST` | `/language/detect` | ✅ | Detect language of text |
| `GET` | `/health` | ❌ | Health check + model status |
| `GET` | `/metrics` | ❌ | Prometheus metrics |

---

## 🔐 Authentication Guide

### Step 1: Register a User

```bash
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{
    "username": "myuser",
    "email": "myuser@example.com",
    "password": "securepassword123"
  }'
```

**Response:**
```json
{
  "id": 1,
  "username": "myuser",
  "email": "myuser@example.com",
  "api_key": "a1b2c3d4e5f6...",
  "tier": "free",
  "message": "Registration successful"
}
```

### Step 2: Get a JWT Token

```bash
curl -X POST http://localhost:8000/api/v1/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username": "myuser", "password": "securepassword123"}'
```

**Response:**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer",
  "expires_in": 1800
}
```

### Step 3: Use the Token

Add the token to the `Authorization` header for all protected endpoints:

```bash
curl -X POST http://localhost:8000/api/v1/spam/detect \
  -H "Authorization: Bearer YOUR_TOKEN_HERE" \
  -H "Content-Type: application/json" \
  -d '{"text": "Win a free iPhone now!!!"}'
```

---

## ⚡ Rate Limiting

Rate limiting uses a **sliding-window algorithm** per API key via Redis (or fakeredis in development).

| Tier | Requests/Minute | How to Upgrade |
|------|----------------|----------------|
| **Free** | 10 | Default for new users |
| **Pro** | 100 | Update user `tier` in database |

**Response Headers** (on every request):

| Header | Description |
|--------|-------------|
| `X-RateLimit-Limit` | Max requests per window |
| `X-RateLimit-Remaining` | Remaining requests in window |
| `X-RateLimit-Reset` | Unix timestamp when window resets |
| `Retry-After` | Seconds until next allowed request (on 429) |

When limit is exceeded, the API returns **HTTP 429** with:
```json
{"detail": "Rate limit exceeded. 10 requests per minute allowed."}
```

---

## 🔬 NLP Endpoints

### 1. Spam Detection

```bash
curl -X POST http://localhost:8000/api/v1/spam/detect \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text": "WINNER!! You have been selected for a $1000 cash prize! Call now!"}'
```

```json
{
  "is_spam": true,
  "confidence": 0.9992,
  "label": "spam",
  "model_version": "1.0",
  "latency_ms": 1.0
}
```

**Model**: TF-IDF (10K features, 1-2 ngrams) + MultinomialNB — **98.3% accuracy**

### 2. Sentiment Analysis

```bash
curl -X POST http://localhost:8000/api/v1/sentiment/analyze \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing! I love it so much!"}'
```

```json
{
  "sentiment": "positive",
  "confidence": 0.9999,
  "scores": {"positive": 0.9999, "negative": 0.0001, "neutral": 0.0},
  "model_used": "distilbert",
  "latency_ms": 169.43
}
```

**Models**: DistilBERT-SST2 (primary, ~95% accuracy) with sklearn LogisticRegression fallback (85%)

### 3. Text Summarization

```bash
curl -X POST http://localhost:8000/api/v1/summarization/summarize \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text": "Long article text here...", "num_sentences": 3, "method": "lsa"}'
```

```json
{
  "summary": "Extracted key sentences...",
  "original_length": 522,
  "summary_length": 187,
  "compression_ratio": 0.3582,
  "method": "lsa",
  "num_sentences": 2,
  "latency_ms": 16.59
}
```

**Available Methods**: `lsa` (LSA), `lexrank` (LexRank), `luhn` (Luhn)

### 4. Language Detection

```bash
curl -X POST http://localhost:8000/api/v1/language/detect \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"text": "Bonjour tout le monde, comment allez-vous?"}'
```

```json
{
  "language": "French",
  "code": "fr",
  "confidence": 1.0,
  "alternatives": [],
  "latency_ms": 164.55
}
```

Supports **55+ languages** including English, French, Spanish, German, Chinese, Japanese, Hindi, Telugu, and more.

---

## 🏋️ Model Training

### Spam Detection Model

```bash
python models/train_spam.py
```

- **Dataset**: UCI SMS Spam Collection (5,574 messages)
- **Pipeline**: TF-IDF Vectorizer (10K features, 1-2 ngrams) → MultinomialNB
- **Accuracy**: 98.3% (chosen over LogisticRegression at 96.9%)
- **Output**: `models/saved/spam_model.pkl`, `models/saved/spam_vectorizer.pkl`

### Sentiment Analysis Model

```bash
python models/train_sentiment.py
```

- **Dataset**: IMDB Movie Reviews (5K train, 1K test subset)
- **sklearn Pipeline**: TF-IDF (20K features) → LogisticRegression — 85% accuracy
- **Primary Model**: DistilBERT-SST2 (pre-trained, no fine-tuning needed) — ~95% accuracy
- **Output**: `models/saved/sentiment_model.pkl`

---

## 🐳 Docker Deployment

### Production

```bash
# Build and start all services
docker-compose up -d

# Services started:
# - api:        http://localhost:8000
# - redis:      localhost:6379
# - prometheus: http://localhost:9090
```

### Development (with hot reload)

```bash
docker-compose -f docker-compose.dev.yml up
```

### Docker Features
- **Multi-stage build** — Small final image (~500MB)
- **Non-root user** — Security best practice
- **Health checks** — All services monitored
- **Volume mounts** — Dev mode auto-reloads on code changes

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=api --cov-report=term-missing

# Run specific test file
python -m pytest tests/test_spam.py -v
```

### Test Results: **36/36 Passing ✅**

| Test File | Tests | What's Tested |
|-----------|-------|--------------|
| `test_auth.py` | 10 | Registration, login, token validation, duplicates, invalid credentials |
| `test_spam.py` | 7 | Spam/ham detection, batch, auth required, confidence range |
| `test_sentiment.py` | 7 | Positive/negative, batch, scores structure, model info |
| `test_summarization.py` | 7 | All 3 methods, compression ratio, auth, short text rejection |
| `test_rate_limiting.py` | 5 | Within limit, exceeding limit (429), headers, cross-endpoint sharing |

---

## 📈 Monitoring

| Endpoint | Description |
|----------|-------------|
| `GET /health` | API health status + loaded model status |
| `GET /metrics` | Prometheus-formatted metrics |

### Health Check Response

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "environment": "dev",
  "models_loaded": {
    "spam": true,
    "sentiment_sklearn": true,
    "sentiment_distilbert": true
  }
}
```

### Prometheus Metrics Include
- Request count per endpoint
- Request duration histograms
- Response status code distribution
- Active request gauge

---

## 🔄 CI/CD Pipeline

The GitHub Actions pipeline (`.github/workflows/ci-cd.yml`) runs:

### On Every Push
1. ✅ Python setup (3.11)
2. ✅ Install dependencies
3. ✅ Train models
4. ✅ Lint with flake8
5. ✅ Run pytest with coverage (fail if < 80%)
6. ✅ Build Docker image

### On Push to Main
7. ✅ Build and push Docker image to Docker Hub

### On Pull Request
8. ✅ Comment with test results

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ENVIRONMENT` | `dev` | `dev`, `test`, or `production` |
| `SECRET_KEY` | `dev-secret-...` | JWT signing key (change in prod!) |
| `ALGORITHM` | `HS256` | JWT algorithm |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | Token expiry |
| `DATABASE_URL` | `sqlite:///./nlp_api.db` | Database connection string |
| `REDIS_URL` | `` (empty = fakeredis) | Redis URL for rate limiting |
| `RATE_LIMIT_PER_MINUTE_FREE` | `10` | Free tier rate limit |
| `RATE_LIMIT_PER_MINUTE_PRO` | `100` | Pro tier rate limit |
| `LOG_LEVEL` | `INFO` | Logging level |
| `SPAM_MODEL_PATH` | `models/saved/spam_model.pkl` | Path to spam model |
| `SENTIMENT_MODEL_PATH` | `models/saved/sentiment_model.pkl` | Path to sentiment model |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙋 Author

**Sai Sri Kar Devasani** — [GitHub](https://github.com/saisrikardevasani)
