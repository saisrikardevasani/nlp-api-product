# 📄 PROJECT.md — NLP API Product: Complete Technical Documentation

## 1. Project Overview

### What is This?
A **production-grade REST API** that provides 4 Natural Language Processing (NLP) features as microservices. The API wraps multiple machine learning models behind a unified, secured, and monitored interface.

### Why Build This?
This project demonstrates:
- **API-First ML Product Design** — ML models served via REST endpoints
- **Production Engineering** — Auth, rate limiting, logging, monitoring
- **MLOps Practices** — Model training pipelines, versioning, containerization
- **Software Engineering** — Clean architecture, testing, CI/CD

### Who is This For?
- ML Engineers building API products around ML models
- Backend developers learning FastAPI + ML integration
- Portfolio project demonstrating production-grade engineering

---

## 2. Architecture

### System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLIENT REQUEST                            │
│                    (curl / Swagger UI / App)                      │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      FASTAPI APPLICATION                         │
│  ┌──────────┐  ┌──────────────┐  ┌───────────────────────────┐  │
│  │   CORS   │  │   Logging    │  │  Prometheus Instrumentator│  │
│  │Middleware │  │  Middleware   │  │       (Metrics)           │  │
│  └──────────┘  └──────────────┘  └───────────────────────────┘  │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                      AUTH LAYER                             │  │
│  │          JWT Token Verification + Rate Limiting             │  │
│  │       (python-jose + Redis/fakeredis sliding window)        │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────────┐   │
│  │  /spam   │ │/sentiment│ │/summarization│ │  /language    │   │
│  │  detect  │ │  analyze │ │  summarize   │ │   detect     │   │
│  └─────┬────┘ └─────┬────┘ └──────┬───────┘ └──────┬───────┘   │
│        │            │             │                 │            │
│        ▼            ▼             ▼                 ▼            │
│   ┌─────────┐ ┌──────────┐ ┌──────────┐    ┌──────────────┐    │
│   │  Spam   │ │DistilBERT│ │   sumy   │    │  langdetect  │    │
│   │  Model  │ │ Pipeline │ │LSA/LexRk │    │   library    │    │
│   │ (sklearn│ │ + sklearn│ │  /Luhn   │    │              │    │
│   │  .pkl)  │ │ fallback │ │          │    │              │    │
│   └─────────┘ └──────────┘ └──────────┘    └──────────────┘    │
│                                                                  │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                     DATABASE LAYER                          │  │
│  │         SQLite + SQLAlchemy (Users, RequestLogs)            │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### Request Flow

```
1. Client sends HTTP request
2. CORS middleware checks origin
3. Logging middleware starts timer
4. Router receives request
5. JWT token verified → User extracted
6. Rate limit checked (Redis sliding window)
7. ML model processes input
8. Response schema validated (Pydantic)
9. Logging middleware logs to SQLite + JSON
10. Rate limit headers added to response
11. Response returned to client
```

---

## 3. Data & Models

### 3.1 Spam Detection Model

| Property | Details |
|----------|---------|
| **Dataset** | UCI SMS Spam Collection (5,574 messages) |
| **Preprocessing** | Lowercase, remove punctuation, remove digits |
| **Vectorizer** | TF-IDF (max_features=10000, ngram_range=(1,2), stop_words=english) |
| **Models Tested** | MultinomialNB (✅ selected), LogisticRegression |
| **Best Accuracy** | 98.3% (MultinomialNB) |
| **Precision (spam)** | 98% |
| **Recall (spam)** | 89% |
| **F1-Score (spam)** | 93% |
| **Saved Files** | `spam_model.pkl` (full pipeline), `spam_vectorizer.pkl` |

**Why MultinomialNB Won**: Higher recall on spam class (89% vs 77%) — for spam detection, catching spam is more important than minimizing false positives.

### 3.2 Sentiment Analysis Model

| Property | Details |
|----------|---------|
| **Primary Model** | DistilBERT (distilbert-base-uncased-finetuned-sst-2-english) |
| **Primary Accuracy** | ~95% (pre-trained on SST-2, no fine-tuning needed) |
| **Fallback Model** | TF-IDF + LogisticRegression (sklearn) |
| **Fallback Accuracy** | 85% (trained on IMDB 5K subset) |
| **Dataset** | IMDB Movie Reviews (HuggingFace datasets) |
| **Vectorizer** | TF-IDF (max_features=20000, ngram_range=(1,2)) |
| **Saved Files** | `sentiment_model.pkl` (sklearn fallback) |

**Dual Model Strategy**: DistilBERT is used as the primary model for quality; if it fails (e.g., GPU unavailable, import error), the sklearn model provides graceful degradation.

### 3.3 Summarization (No Training)

Uses the **sumy** library for extractive summarization — no model training required.

| Algorithm | Description |
|-----------|-------------|
| **LSA** | Latent Semantic Analysis — uses SVD for topic extraction |
| **LexRank** | Graph-based — eigenvector centrality of sentence similarity |
| **Luhn** | Classic frequency-based — key sentence extraction |

### 3.4 Language Detection (No Training)

Uses the **langdetect** library (port of Google's language-detection). Supports 55+ languages. No training required.

---

## 4. API Design

### Design Principles
1. **Consistent JSON responses** — All endpoints return structured JSON, never HTML
2. **Pydantic validation** — Input validated with type hints and constraints
3. **Error standardization** — Custom exception handlers return `{error, detail, status_code}`
4. **Versioned routes** — All routes prefixed with `/api/v1/`
5. **Batch support** — NLP endpoints support single and batch processing
6. **Latency tracking** — Every response includes `latency_ms`

### Request/Response Schema Design

**Input**: Minimal required fields with sensible defaults
```python
class TextInput(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000)

class SummarizationInput(BaseModel):
    text: str = Field(..., min_length=50, max_length=100000)
    num_sentences: int = Field(default=3, ge=1, le=20)
    method: Optional[str] = Field(default="lsa")
```

**Output**: Rich response with metadata
```python
class SpamResponse(BaseModel):
    is_spam: bool
    confidence: float  # 0.0 to 1.0
    label: str         # "spam" or "ham"
    model_version: str
    latency_ms: float
```

---

## 5. Security

### Authentication Flow

```
Register → Get API Key → Login with credentials → Get JWT → Use JWT in Authorization header
```

| Feature | Implementation |
|---------|---------------|
| Password hashing | bcrypt via passlib |
| Token format | JWT (JSON Web Token) |
| Token signing | HMAC-SHA256 |
| Token expiry | 30 minutes (configurable) |
| Token location | Authorization: Bearer <token> |

### Rate Limiting Strategy

| Feature | Implementation |
|---------|---------------|
| Algorithm | Sliding window counter |
| Storage | Redis (prod) / fakeredis (dev) |
| Key | Per API key (not IP) |
| Free tier | 10 requests/minute |
| Pro tier | 100 requests/minute |
| Exceeded response | HTTP 429 + Retry-After header |

### Privacy

- Input text is **never logged** to the database
- Only metadata is stored: endpoint, latency, status code, user ID
- Structured JSON logging for audit trails

---

## 6. Database Schema

### Users Table

| Column | Type | Description |
|--------|------|-------------|
| id | Integer (PK) | Auto-increment |
| username | String(50) | Unique, indexed |
| email | String(100) | Unique, indexed |
| hashed_password | String(255) | bcrypt hash |
| api_key | String(64) | Unique hex token |
| created_at | DateTime | UTC timestamp |
| is_active | Boolean | Account status |
| tier | String(10) | "free" or "pro" |

### RequestLog Table

| Column | Type | Description |
|--------|------|-------------|
| id | Integer (PK) | Auto-increment |
| user_id | Integer (FK) | References users.id |
| endpoint | String(200) | Request path |
| method | String(10) | HTTP method |
| input_text_length | Integer | Length of input (not content) |
| prediction | String(100) | Model prediction |
| confidence | Float | Prediction confidence |
| latency_ms | Float | Response time |
| status_code | Integer | HTTP status code |
| ip_address | String(45) | Client IP |
| timestamp | DateTime | UTC timestamp |

---

## 7. Testing Strategy

### Test Architecture

```
tests/
├── conftest.py              # Session-scoped TestClient, auth fixtures
├── test_auth.py             # 10 tests: register, login, token, errors
├── test_spam.py             # 7 tests: detect, batch, confidence, auth
├── test_sentiment.py        # 7 tests: positive, negative, batch, model
├── test_summarization.py    # 7 tests: methods, compression, auth
└── test_rate_limiting.py    # 5 tests: within limit, exceeded, headers
```

### Key Testing Decisions

1. **Session-scoped TestClient** — Models load once at session start, not per test (fast tests)
2. **Isolated test database** — `test_nlp_api.db` is created and destroyed per session
3. **fakeredis auto-reset** — Rate limiter resets before each test for isolation
4. **Unique test users** — Each fixture generates unique usernames to avoid conflicts

### Running Tests

```bash
# All tests (verbose)
python -m pytest tests/ -v

# With coverage report
python -m pytest tests/ -v --cov=api --cov-report=term-missing

# Single file
python -m pytest tests/test_spam.py -v
```

---

## 8. Deployment

### Local Development

```bash
source venv/bin/activate
uvicorn api.main:app --reload
```

### Docker Production

```bash
docker-compose up -d
# Starts: api (port 8000), redis (6379), prometheus (9090)
```

### Environment-Specific Configs

| Setting | Dev | Production |
|---------|-----|------------|
| Redis | fakeredis | Real Redis |
| Debug | --reload | Multi-worker |
| SECRET_KEY | dev default | Strong random |
| LOG_LEVEL | DEBUG | INFO |
| Database | SQLite file | SQLite/PostgreSQL |

---

## 9. Monitoring & Observability

| Tool | Endpoint | Purpose |
|------|----------|---------|
| **Health Check** | `GET /health` | Model status, version info |
| **Prometheus** | `GET /metrics` | Request counts, latencies, status codes |
| **SQLite Logs** | `nlp_api.db` | Full request audit trail |
| **JSON Logs** | `nlp_api.log` | Structured application logs |

---

## 10. Future Enhancements

- [ ] PostgreSQL for production database
- [ ] Grafana dashboard for Prometheus metrics
- [ ] Fine-tuned DistilBERT on custom datasets
- [ ] Named Entity Recognition (NER) endpoint
- [ ] Keyword extraction endpoint
- [ ] API key authentication (in addition to JWT)
- [ ] Webhook notifications on rate limit events
- [ ] Redis caching for repeated queries
- [ ] Model A/B testing framework
- [ ] OpenAPI client SDK generation

---

## 11. Files Reference

### Total Files: 35+

| Category | Count | Key Files |
|----------|-------|-----------|
| API Core | 11 | main.py, config.py, 5 routers, jwt_handler, rate_limiter, logging |
| Schemas | 2 | requests.py, responses.py |
| Database | 2 | db.py, models.py |
| ML Training | 2 | train_spam.py, train_sentiment.py |
| Trained Models | 3 | spam_model.pkl, spam_vectorizer.pkl, sentiment_model.pkl |
| Tests | 6 | conftest.py + 5 test files |
| Docker | 4 | 2 Dockerfiles + 2 compose files |
| CI/CD | 1 | ci-cd.yml |
| Config/Docs | 6 | requirements.txt, .env.example, .gitignore, README.md, PROJECT.md, prometheus.yml |
