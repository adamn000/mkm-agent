"""Serwer MCP (Streamable HTTP) z jednym narzędziem tylko do odczytu: ask_candidate."""

from __future__ import annotations

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from app.agent import AgentUnavailableError, BudgetExceededError, CandidateAgent
from app.security import RateLimiter

INSTRUCTIONS = (
    "Agent rekrutacyjny kandydata. Zadawaj pytania o jego doświadczenie, projekty, "
    "kompetencje, ograniczenia i dostępność narzędziem ask_candidate. Agent odpowiada tylko na "
    "podstawie zweryfikowanego profilu i mówi wprost, gdy czegoś nie wie."
)
UNKNOWN_CLIENT = "unknown"


def _client_name(ctx: Context) -> str:
    """Nazwa klienta ustawiona przez AuthRateLimitMiddleware w stanie żądania HTTP."""
    try:
        request = ctx.request_context.request
    except ValueError:
        return UNKNOWN_CLIENT
    state = getattr(request, "scope", {}).get("state", {}) if request is not None else {}
    return state.get("client", UNKNOWN_CLIENT)


def build_mcp_server(agent: CandidateAgent, max_question_chars: int, limiter: RateLimiter) -> MCPServer:
    server = MCPServer(name="candidate-agent", instructions=INSTRUCTIONS, version="1.0.0")

    @server.tool(
        name="ask_candidate",
        description=(
            "Zadaj jedno pytanie o kandydata (CV, doświadczenie, projekty, kompetencje, "
            "ograniczenia, dostępność). Zwraca odpowiedź tekstową opartą wyłącznie na jego profilu."
        ),
        annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False),
    )
    async def ask_candidate(question: str, ctx: Context) -> str:
        question = question.strip()
        if not question:
            raise ToolError("Pytanie nie może być puste.")
        if len(question) > max_question_chars:
            raise ToolError(f"Pytanie jest za długie (maksymalnie {max_question_chars} znaków).")
        retry_after = limiter.check(_client_name(ctx))
        if retry_after is not None:
            raise ToolError(f"Za dużo pytań. Spróbuj ponownie za {retry_after} s.")
        try:
            answer = await anyio.to_thread.run_sync(agent.ask, question)
        except BudgetExceededError as error:
            raise ToolError("Dzienny limit kosztów agenta został wyczerpany. Spróbuj jutro.") from error
        except AgentUnavailableError as error:
            raise ToolError("Agent jest chwilowo niedostępny. Spróbuj za chwilę.") from error
        return answer.text

    return server
