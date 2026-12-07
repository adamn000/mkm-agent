"""Konfiguracja z zmiennych środowiskowych. Brak wymaganej wartości = błąd na starcie."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DEFAULT_MODEL = "claude-haiku-5-5"


class ConfigError(RuntimeError):
    """Nieprawidłowa albo niepełna konfiguracja."""


@dataclass(frozen=True)
class AccessToken:
    """Dostęp jednego klienta API: nazwa, skrót SHA-256 tokenu i data wygaśnięcia."""

    name: str
    sha256: str
    expires: date


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str
    access_tokens: tuple[AccessToken, ...]
    profile_path: Path
    public_host: str = "localhost"
    model: str = DEFAULT_MODEL
    max_output_tokens: int = 1500
    max_message_chars: int = 4000
    max_history_messages: int = 6
    requests_per_minute: int = 10
    requests_per_day: int = 300
    daily_token_budget: int = 400_000
    llm_timeout_s: float = 30.0
    extra_allowed_hosts: tuple[str, ...] = field(default_factory=tuple)


def parse_access_tokens(raw: str) -> tuple[AccessToken, ...]:
    """Format: `nazwa:sha256hex:RRRR-MM-DD` oddzielone przecinkami."""
    tokens = []
    for item in filter(None, (part.strip() for part in raw.split(","))):
        try:
            name, digest, expires = item.split(":")
            parsed = AccessToken(name=name, sha256=digest.lower(), expires=date.fromisoformat(expires))
        except ValueError as error:
            raise ConfigError(f"ACCESS_TOKENS: zły wpis dla klienta '{item.split(':')[0]}'") from error
        if len(parsed.sha256) != 64 or not all(c in "0123456789abcdef" for c in parsed.sha256):
            raise ConfigError(f"ACCESS_TOKENS: '{name}' nie ma poprawnego skrótu SHA-256")
        tokens.append(parsed)
    if not tokens:
        raise ConfigError("ACCESS_TOKENS jest pusty: agent nie może działać bez autoryzacji")
    return tuple(tokens)


def parse_hosts(raw: str) -> tuple[str, ...]:
    """Lista hostów oddzielonych przecinkami; spacje wokół wpisów są pomijane."""
    return tuple(host.strip() for host in raw.split(",") if host.strip())


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise ConfigError(f"{name} musi być liczbą całkowitą") from error
    if parsed <= 0:
        raise ConfigError(f"{name} musi być większe od zera")
    return parsed


def load_settings() -> Settings:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ConfigError("Brak ANTHROPIC_API_KEY")
    profile_path = Path(os.environ.get("PROFILE_PATH", "/data/profil.md"))
    if not profile_path.is_file():
        raise ConfigError(f"Brak pliku profilu: {profile_path}")
    extra_hosts = parse_hosts(os.environ.get("EXTRA_ALLOWED_HOSTS", ""))
    return Settings(
        anthropic_api_key=api_key,
        access_tokens=parse_access_tokens(os.environ.get("ACCESS_TOKENS", "")),
        profile_path=profile_path,
        public_host=os.environ.get("PUBLIC_HOST", "localhost"),
        model=os.environ.get("MODEL", DEFAULT_MODEL),
        max_output_tokens=_int("MAX_OUTPUT_TOKENS", 1500),
        max_message_chars=_int("MAX_MESSAGE_CHARS", 4000),
        max_history_messages=_int("MAX_HISTORY_MESSAGES", 6),
        requests_per_minute=_int("REQUESTS_PER_MINUTE", 10),
        requests_per_day=_int("REQUESTS_PER_DAY", 300),
        daily_token_budget=_int("DAILY_TOKEN_BUDGET", 400_000),
        extra_allowed_hosts=extra_hosts,
    )
