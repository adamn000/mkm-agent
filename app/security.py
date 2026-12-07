"""Autoryzacja tokenem, limit zapytań na klienta i nagłówki bezpieczeństwa (czyste ASGI)."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from datetime import date

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import AccessToken

PROTECTED_PREFIXES = ("/v1/", "/mcp")
MCP_PREFIX = "/mcp"
AUTH_CHECK_PATH = "/v1/auth/check"  # samo sprawdzenie tokenu: bez modelu, nie zużywa limitu
MINUTE_S = 60.0
DAY_S = 86_400.0
# Żądania protokołu MCP (initialize, tools/list, ping…) nie wołają modelu: mają osobny, wyższy limit.
# Wywołania narzędzia (tools/call) liczą się do zwykłego limitu w handlerze narzędzia.
MCP_PROTOCOL_PER_MINUTE = 60
MCP_PROTOCOL_PER_DAY = 3000

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)
SECURITY_HEADERS = (
    (b"content-security-policy", CONTENT_SECURITY_POLICY.encode()),
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    (b"cache-control", b"no-store"),
)


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class TokenAuthenticator:
    """Porównuje skrót tokenu w stałym czasie; na serwerze nie ma jawnych tokenów."""

    def __init__(self, tokens: Iterable[AccessToken], today: Callable[[], date] = date.today) -> None:
        self._tokens = tuple(tokens)
        self._today = today

    def authenticate(self, raw_token: str) -> str | None:
        """Zwraca nazwę klienta albo None (zły lub wygasły token)."""
        if not raw_token:
            return None
        digest = sha256_hex(raw_token)
        match = None
        for token in self._tokens:
            if hmac.compare_digest(digest, token.sha256):
                match = token
        if match is None or match.expires < self._today():
            return None
        return match.name


class RateLimiter:
    """Okno przesuwne na klienta: limit na minutę i na dobę. Stan w pamięci (1 proces)."""

    def __init__(self, per_minute: int, per_day: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._limits = ((MINUTE_S, per_minute), (DAY_S, per_day))
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client: str) -> int | None:
        """Rejestruje zapytanie. Zwraca None albo liczbę sekund do ponowienia."""
        now = self._clock()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] >= DAY_S:
                hits.popleft()
            for window, limit in self._limits:
                in_window = [t for t in hits if now - t < window]
                if len(in_window) >= limit:
                    return max(1, int(window - (now - in_window[0])) + 1)
            hits.append(now)
            return None


def _bearer_token(scope: Scope) -> str:
    for name, value in scope.get("headers", []):
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            return token.strip() if scheme.lower() == "bearer" else ""
    return ""


async def _send_json(send: Send, status: int, body: dict, extra_headers: Iterable[tuple[bytes, bytes]] = ()) -> None:
    payload = json.dumps(body, ensure_ascii=False).encode()
    headers = [(b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(payload)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": [*headers, *extra_headers]})
    await send({"type": "http.response.body", "body": payload})


class AuthRateLimitMiddleware:
    """Chroni REST (/v1/*) i MCP (/mcp): wymaga tokenu Bearer i pilnuje limitów zapytań.

    `limiter` liczy zapytania, które wołają model (REST). Dla MCP middleware stosuje tylko
    `protocol_limiter`; wywołania narzędzia liczy `limiter` w serwerze MCP.
    """

    def __init__(
        self, app: ASGIApp, authenticator: TokenAuthenticator, limiter: RateLimiter, protocol_limiter: RateLimiter
    ) -> None:
        self.app = app
        self.authenticator = authenticator
        self.limiter = limiter
        self.protocol_limiter = protocol_limiter

    def _limiter_for(self, path: str) -> RateLimiter | None:
        if path == AUTH_CHECK_PATH:
            return None
        return self.protocol_limiter if path.startswith(MCP_PREFIX) else self.limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(PROTECTED_PREFIXES):
            await self.app(scope, receive, send)
            return
        client = self.authenticator.authenticate(_bearer_token(scope))
        if client is None:
            await _send_json(
                send, 401, {"error": "unauthorized", "detail": "Brak albo nieprawidłowy token dostępu."},
                [(b"www-authenticate", b'Bearer realm="candidate-agent"')],
            )
            return
        limiter = self._limiter_for(scope["path"])
        retry_after = limiter.check(client) if limiter else None
        if retry_after is not None:
            await _send_json(
                send, 429, {"error": "rate_limited", "detail": "Za dużo zapytań. Spróbuj później."},
                [(b"retry-after", str(retry_after).encode())],
            )
            return
        scope.setdefault("state", {})["client"] = client
        await self.app(scope, receive, send)


class SecurityHeadersMiddleware:
    """Dokłada nagłówki bezpieczeństwa do każdej odpowiedzi HTTP."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {name for name, _ in message.get("headers", [])}
                extra = [(name, value) for name, value in SECURITY_HEADERS if name not in present]
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)

        await self.app(scope, receive, send_with_headers)
