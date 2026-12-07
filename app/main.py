"""Aplikacja: czat webowy, REST API (/v1/chat) i MCP (/mcp) na jednym serwerze."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field
from starlette.types import ASGIApp

from app.agent import AgentUnavailableError, BudgetExceededError, CandidateAgent, DailyTokenBudget
from app.config import Settings, load_settings
from app.history import ChatLimits, HistoryError, TurnSigner, validate_history, validate_message
from app.mcp_server import build_mcp_server
from app.security import (
    MCP_PROTOCOL_PER_DAY,
    MCP_PROTOCOL_PER_MINUTE,
    AuthRateLimitMiddleware,
    RateLimiter,
    SecurityHeadersMiddleware,
    TokenAuthenticator,
)

logger = logging.getLogger("candidate_agent")

STATIC_DIR = Path(__file__).parent / "static"
HARD_MESSAGE_CAP = 10_000  # twardy pułap Pydantic; właściwy limit to MAX_MESSAGE_CHARS
HARD_HISTORY_ITEM_CAP = 20_000  # właściwy limit wpisu historii liczy ChatLimits
HARD_HISTORY_CAP = 20
SIGNATURE_MAX_CHARS = 128
MCP_MAX_BODY_BYTES = 64 * 1024
BUDGET_RETRY_AFTER_S = 3600


class HistoryItem(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=HARD_HISTORY_ITEM_CAP)
    signature: str | None = Field(default=None, max_length=SIGNATURE_MAX_CHARS)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=HARD_MESSAGE_CAP)
    history: list[HistoryItem] = Field(default_factory=list, max_length=HARD_HISTORY_CAP)


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int


class ChatResponse(BaseModel):
    answer: str
    usage: Usage
    signature: str = Field(description="Podpis pary (pytanie, odpowiedź); odeślij go w historii przy tej odpowiedzi.")


def _error(status: int, error: str, detail: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": error, "detail": detail}, status_code=status, headers=headers)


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


def _mcp_app(mcp_server: MCPServer, settings: Settings) -> ASGIApp:
    return mcp_server.streamable_http_app(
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


def _answer_chat(
    payload: ChatRequest, client: str, agent: CandidateAgent, limits: ChatLimits, signer: TurnSigner
) -> ChatResponse | JSONResponse:
    try:
        message = validate_message(payload.message, limits)
        history = validate_history(payload.history, limits, signer)
    except HistoryError as error:
        return _error(422, f"invalid_{error.field}", error.detail)
    try:
        answer = agent.ask(message, history)
    except BudgetExceededError:
        logger.warning("client=%s status=429 reason=budget", client)
        return _error(
            429, "budget_exhausted", "Dzienny limit kosztów agenta został wyczerpany.",
            headers={"retry-after": str(BUDGET_RETRY_AFTER_S)},
        )
    except AgentUnavailableError:
        logger.warning("client=%s status=503", client)
        return _error(503, "unavailable", "Agent jest chwilowo niedostępny. Spróbuj za chwilę.")
    logger.info(
        "client=%s status=200 chars_in=%d tokens_in=%d tokens_out=%d",
        client, len(message), answer.input_tokens, answer.output_tokens,
    )
    return ChatResponse(
        answer=answer.text,
        usage=Usage(input_tokens=answer.input_tokens, output_tokens=answer.output_tokens),
        signature=signer.sign(message, answer.text),
    )


def _register_routes(app: FastAPI, agent: CandidateAgent, limits: ChatLimits, signer: TurnSigner) -> None:
    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/auth/check", summary="Sprawdź token dostępu i pobierz limity czatu")
    def auth_check() -> dict:
        """Middleware odrzuca zły lub wygasły token (401); tu trafia tylko poprawny."""
        return {
            "status": "ok",
            "limits": {
                "max_message_chars": limits.max_message_chars,
                "max_answer_chars": limits.max_answer_chars,
                "max_history_messages": limits.max_history_messages,
            },
        }

    @app.post("/v1/chat", response_model=ChatResponse, summary="Zadaj pytanie o kandydata")
    def chat(payload: ChatRequest, request: Request) -> ChatResponse | JSONResponse:
        client = getattr(request.state, "client", "unknown")
        return _answer_chat(payload, client, agent, limits, signer)


def create_app(settings: Settings, agent: CandidateAgent | None = None) -> FastAPI:
    agent = agent or build_agent(settings)
    limits = ChatLimits.from_settings(
        settings.max_message_chars, settings.max_output_tokens, settings.max_history_messages
    )
    limiter = RateLimiter(settings.requests_per_minute, settings.requests_per_day)
    mcp_server = build_mcp_server(agent, settings.max_message_chars, limiter)
    mcp_app = _mcp_app(mcp_server, settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        async with mcp_server.session_manager.run():
            yield

    app = FastAPI(
        title="Agent rekrutacyjny", version="1.1.0", docs_url=None, redoc_url=None,
        openapi_url="/openapi.json", lifespan=lifespan,
    )
    _register_routes(app, agent, limits, TurnSigner())
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.mount("/", mcp_app)
    app.add_middleware(
        AuthRateLimitMiddleware,
        authenticator=TokenAuthenticator(settings.access_tokens),
        limiter=limiter,
        protocol_limiter=RateLimiter(MCP_PROTOCOL_PER_MINUTE, MCP_PROTOCOL_PER_DAY),
    )
    app.add_middleware(SecurityHeadersMiddleware)
    return app


def app_factory() -> FastAPI:
    """Punkt wejścia uvicorn (--factory)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return create_app(load_settings())
