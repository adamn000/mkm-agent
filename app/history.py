"""Walidacja historii rozmowy przysyłanej przez klienta.

Historia pochodzi od klienta, więc jest niezaufana. Odpowiedzi agenta (role assistant) przyjmujemy
tylko z podpisem HMAC, który serwer wystawił razem z odpowiedzią. Podpis obejmuje parę
(pytanie, odpowiedź), więc nie da się dopisać sfabrykowanej odpowiedzi ani podpiąć prawdziwej
odpowiedzi pod inne pytanie. Klucz jest losowany przy starcie procesu: po restarcie stare
historie przestają być ważne, a klient zaczyna rozmowę od nowa.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.agent import Turn

# Ile znaków może mieć odpowiedź agenta na jeden token wyjścia (z dużym zapasem).
MAX_CHARS_PER_OUTPUT_TOKEN = 8


class HistoryError(ValueError):
    """Złe dane czatu. `field` mówi, czego dotyczy błąd: message albo history."""

    def __init__(self, field: str, detail: str) -> None:
        super().__init__(detail)
        self.field = field
        self.detail = detail


class HistoryEntry(Protocol):
    role: str
    content: str
    signature: str | None


@dataclass(frozen=True)
class ChatLimits:
    max_message_chars: int
    max_answer_chars: int
    max_history_messages: int

    @classmethod
    def from_settings(cls, max_message_chars: int, max_output_tokens: int, max_history_messages: int) -> ChatLimits:
        return cls(
            max_message_chars=max_message_chars,
            max_answer_chars=max(max_message_chars, max_output_tokens * MAX_CHARS_PER_OUTPUT_TOKEN),
            max_history_messages=max_history_messages,
        )


class TurnSigner:
    """Podpisuje i sprawdza pary (pytanie, odpowiedź agenta)."""

    def __init__(self, key: bytes | None = None) -> None:
        self._key = key or secrets.token_bytes(32)

    def sign(self, question: str, answer: str) -> str:
        payload = json.dumps([question, answer], ensure_ascii=False).encode()
        return hmac.new(self._key, payload, hashlib.sha256).hexdigest()

    def verify(self, question: str, answer: str, signature: str | None) -> bool:
        return bool(signature) and hmac.compare_digest(self.sign(question, answer), signature)


def validate_message(message: str, limits: ChatLimits) -> str:
    cleaned = message.strip()
    if not cleaned:
        raise HistoryError("message", "Wiadomość nie może być pusta.")
    if len(cleaned) > limits.max_message_chars:
        raise HistoryError("message", f"Wiadomość jest za długa (maksymalnie {limits.max_message_chars} znaków).")
    return cleaned


def validate_history(entries: Sequence[HistoryEntry], limits: ChatLimits, signer: TurnSigner) -> list[Turn]:
    history = list(entries[-limits.max_history_messages:])
    if history and history[0].role != "user":
        history = history[1:]
    _check_alternation(history)
    for index, entry in enumerate(history):
        _check_length(entry, limits)
        if entry.role == "assistant" and not signer.verify(history[index - 1].content, entry.content, entry.signature):
            raise HistoryError("history", "Historia zawiera odpowiedź, której nie wystawił ten serwer.")
    return [Turn(role=entry.role, content=entry.content) for entry in history]


def _check_alternation(history: Sequence[HistoryEntry]) -> None:
    for index, entry in enumerate(history):
        expected = "user" if index % 2 == 0 else "assistant"
        if entry.role != expected:
            raise HistoryError("history", "Historia musi naprzemiennie zawierać role user i assistant.")
    if history and history[-1].role != "assistant":
        raise HistoryError("history", "Historia musi kończyć się odpowiedzią assistant.")


def _check_length(entry: HistoryEntry, limits: ChatLimits) -> None:
    limit = limits.max_message_chars if entry.role == "user" else limits.max_answer_chars
    if len(entry.content) > limit:
        raise HistoryError("history", "Wpis w historii jest za długi.")
