"""
Logging middleware.
Logs every API request to SQLite and to structured JSON log output.
Privacy-conscious: does NOT log the actual input text.
"""

import time
import logging
import json
from datetime import datetime, timezone

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from api.database.db import SessionLocal
from api.database.models import RequestLog

logger = logging.getLogger("nlp_api.requests")


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that logs every request to the database and
    outputs structured JSON logs.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.time()

        # Process the request
        try:
            response = await call_next(request)
        except Exception as exc:
            # Log failed requests too
            latency_ms = (time.time() - start_time) * 1000
            self._log_request(
                request=request,
                status_code=500,
                latency_ms=latency_ms,
            )
            raise exc

        latency_ms = (time.time() - start_time) * 1000

        # Add timing headers
        response.headers["X-Response-Time-Ms"] = f"{latency_ms:.2f}"

        # Add rate limit headers if available
        rate_info = getattr(request.state, "rate_limit_info", None)
        if rate_info:
            response.headers["X-RateLimit-Limit"] = str(
                rate_info["limit"]
            )
            response.headers["X-RateLimit-Remaining"] = str(
                rate_info["remaining"]
            )
            response.headers["X-RateLimit-Reset"] = str(
                rate_info["reset"]
            )

        # Log the request (skip health and metrics endpoints)
        path = request.url.path
        if path not in ("/health", "/metrics", "/openapi.json", "/docs",
                        "/redoc"):
            self._log_request(
                request=request,
                status_code=response.status_code,
                latency_ms=latency_ms,
            )

        return response

    def _log_request(
        self,
        request: Request,
        status_code: int,
        latency_ms: float,
    ):
        """Log request to database and structured log output."""
        # Get user ID if available
        user = getattr(request.state, "user", None)
        user_id = user.id if user else None
        client_ip = request.client.host if request.client else "unknown"

        # Structured JSON log (no input text for privacy)
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": request.method,
            "endpoint": str(request.url.path),
            "status_code": status_code,
            "latency_ms": round(latency_ms, 2),
            "client_ip": client_ip,
            "user_id": user_id,
        }
        logger.info(json.dumps(log_data))

        # Log to database
        try:
            db = SessionLocal()
            log_entry = RequestLog(
                user_id=user_id,
                endpoint=str(request.url.path),
                method=request.method,
                status_code=status_code,
                latency_ms=round(latency_ms, 2),
                ip_address=client_ip,
                timestamp=datetime.now(timezone.utc),
            )
            db.add(log_entry)
            db.commit()
        except Exception as e:
            logger.error(f"Failed to log request to DB: {e}")
        finally:
            db.close()
