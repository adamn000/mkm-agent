"""Wspólne atrapy: model bez sieci, ustawienia testowe, klient HTTP z uruchomionym lifespan."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.agent import CandidateAgent, DailyTokenBudget
from app.config import AccessToken, Settings
from app.main import create_app
from app.security import sha256_hex

TOKEN = "test-token-0123456789abcdef"
EXPIRED_TOKEN = "expired-token-0123456789abcdef"
PROFILE = "# Profil\n- Umiejętności: Python, n8n, Docker\n- Angielski: B2\n"


class FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply = "Kandydat pracuje w Pythonie i n8n."
        self.stop_reason = "end_turn"
        self.error: Exception | None = None
        self.usage = (120, 30)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        reply = self.reply(kwargs) if callable(self.reply) else self.reply
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=reply)],
            stop_reason=self.stop_reason,
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
        )


class FakeClient:
    def __init__(self) -> None:
        self.messages = FakeMessages()


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    profile = tmp_path / "profil.md"
    profile.write_text(PROFILE, encoding="utf-8")
    future = date.today() + timedelta(days=30)
    past = date.today() - timedelta(days=1)
    return Settings(
        anthropic_api_key="sk-test-not-used",
        access_tokens=(
            AccessToken("mkm", sha256_hex(TOKEN), future),
            AccessToken("old", sha256_hex(EXPIRED_TOKEN), past),
        ),
        profile_path=profile,
        public_host="agent.example.com",
        requests_per_minute=5,
        requests_per_day=50,
        daily_token_budget=10_000,
        extra_allowed_hosts=("testserver",),
    )


@pytest.fixture
def agent(settings: Settings, fake_client: FakeClient) -> CandidateAgent:
    return CandidateAgent(
        client=fake_client,
        profile=PROFILE,
        model=settings.model,
        max_output_tokens=settings.max_output_tokens,
        budget=DailyTokenBudget(settings.daily_token_budget),
    )


@pytest.fixture
def client(settings: Settings, agent: CandidateAgent):
    with TestClient(create_app(settings, agent=agent)) as test_client:
        yield test_client


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": f"Bearer {TOKEN}"}
