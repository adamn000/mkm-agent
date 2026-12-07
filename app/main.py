"""Aplikacja: czat webowy, REST API (/v1/chat) i MCP (/mcp) na jednym serwerze."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from app.agent import (
    AgentUnavailableError,
    BudgetExceededError,
    CandidateAgent,
    DailyTokenBudget,
    Turn,
)
from app.config import Settings, load_settings
from app.mcp_server import build_mcp_server
from app.security import (
    AuthRateLimitMiddleware,
    RateLimiter,
    SecurityHeadersMiddleware,
    TokenAuthenticator,
)

logger = logging.getLogger("candidate_agent")

STATIC_DIR = Path(__file__).parent / "static"
HARD_MESSAGE_CAP = 10000  # twardy pułap Pydantic; właściwy limit to MAX_MESSAGE_CHARS
HARD_HISTORY_CAP = 20
MCP_MAX_BODY_BYTES = 64 * 1024


class HistoryItem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=HARD_MESSAGE_CAP)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=HARD_MESSAGE_CAP)
    history: list[HistoryItem] = Field(default_factory=list, max_length=HARD_HISTORY_CAP)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    answer: str
    usage: Usage


def _validate_chat(request: ChatRequest, settings: Settings) -> tuple[str, list[Turn]]:
    message = request.message.strip()
    if not message:
        raise HTTPException(422, "Wiadomość nie może być pusta.")
    if len(message) > settings.max_message_chars:
        raise HTTPException(422, f"Wiadomość jest za długa (maksymalnie {settings.max_message_chars} znaków).")
    history = request.history[-settings.max_history_messages:]
    if any(len(item.content) > settings.max_message_chars * 2 for item in history):
        raise HTTPException(422, "Wpis w historii jest za długi.")
    if history and history[0].role != "user":
        history = history[1:]
    expected = "user"
    for item in history:
        if item.role != expected:
            raise HTTPException(422, "Historia musi naprzemiennie zawierać role user i assistant.")
        expected = "assistant" if expected == "user" else "user"
    if history and history[-1].role != "assistant":
        raise HTTPException(422, "Historia musi kończyć się odpowiedzią assistant.")
    return message, [Turn(role=item.role, content=item.content) for item in history]


def _allowed_hosts(settings: Settings) -> list[str]:
    return [settings.public_host, "localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*", *settings.extra_allowed_hosts]


def build_agent(settings: Settings) -> CandidateAgent:
    profile = settings.profile_path.read_text(encoding="utf-8")
    return CandidateAgent(
        client=CandidateAgent.build_client(settings.anthropic_api_key, settings.llm_timeout_s),
        profile=profile,
        model=settings.model,
        max_output_tokens=settings.max_output_tokens,
        budget=DailyTokenBudget(settings.daily_token_budget),
    )


def create_app(settings: Settings, agent: CandidateAgent | None = None) -> FastAPI:
    agent = agent or build_agent(settings)
    mcp_server = build_mcp_server(agent, settings.max_message_chars)
    mcp_app = mcp_server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=MCP_MAX_BODY_BYTES,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=_allowed_hosts(settings),
            allowed_origins=[f"https://{settings.public_host}"],
        ),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(
        title="Agent rekrutacyjny",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/auth/check", summary="Sprawdź token dostępu")
    def auth_check() -> dict[str, str]:
        """Middleware odrzuca zły lub wygasły token (401); tu trafia tylko poprawny."""
        return {"status": "ok"}

    @app.post("/v1/chat", response_model=ChatResponse, summary="Zadaj pytanie o kandydata")
    def chat(payload: ChatRequest, request: Request) -> ChatResponse | JSONResponse:
        message, history = _validate_chat(payload, settings)
        client = getattr(request.state, "client", "unknown")
        try:
            answer = agent.ask(message, history)
        except BudgetExceededError:
            logger.warning("client=%s status=429 reason=budget", client)
            return JSONResponse(
                {"error": "budget_exhausted", "detail": "Dzienny limit kosztów agenta został wyczerpany."},
                status_code=429,
                headers={"retry-after": "3600"},
            )
        except AgentUnavailableError:
            logger.warning("client=%s status=503", client)
            return JSONResponse(
                {"error": "unavailable", "detail": "Agent jest chwilowo niedostępny. Spróbuj za chwilę."},
                status_code=503,
            )
        logger.info(
            "client=%s status=200 chars_in=%d tokens_in=%d tokens_out=%d",
            client, len(message), answer.input_tokens, answer.output_tokens,
        )
        return ChatResponse(
            answer=answer.text,
            usage=Usage(input_tokens=answer.input_tokens, output_tokens=answer.output_tokens),
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/", mcp_app)

    app.add_middleware(
        AuthRateLimitMiddleware,
        authenticator=TokenAuthenticator(settings.access_tokens),
        limiter=RateLimiter(settings.requests_per_minute, settings.requests_per_day),
    )
    app.add_middleware(SecurityHeadersMiddleware)
    return app


def app_factory() -> FastAPI:
    """Punkt wejścia uvicorn (--factory)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app(load_settings())
