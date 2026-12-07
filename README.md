# Agent rekrutacyjny

Agent, który reprezentuje kandydata i odpowiada na pytania o jego CV, doświadczenie, projekty, kompetencje i ograniczenia. Działa w przeglądarce (czat) i programowo (REST API oraz MCP).

Repozytorium zawiera sam silnik agenta. Profil kandydata i prompt produkcyjny nie są publikowane: w `app/agent.py` jest przykładowa wersja prompta, a w `profile/profil.example.md` wzór profilu.

## Architektura

```
przeglądarka / agent rekrutera
        │ HTTPS (nginx: TLS, limit 30 zapytań/min na IP, limit rozmiaru treści 64 KB)
        ▼
kontener Docker (FastAPI, 1 proces, tylko do odczytu, bez roota, 256 MB, własna sieć)
   ├─ GET  /            czat webowy (statyczny HTML + JS, CSP bez inline)
   ├─ POST /v1/chat     REST API            ┐ token Bearer (SHA-256 na serwerze, data wygaśnięcia)
   └─ POST /mcp         MCP Streamable HTTP ┘ limit pytań na klienta: 10/min, 300/dzień
        │
        ▼
Claude Haiku 5.5 (Anthropic API): profil kandydata w prompcie systemowym, bez narzędzi
```

- **Wiedza:** jeden zweryfikowany plik `profil.md`, cały w kontekście modelu, montowany tylko do odczytu. Bez RAG i bez bazy danych.
- **Koszty:** osobny klucz API z osobnego workspace z twardym miesięcznym limitem wydatków u dostawcy, plus dzienny budżet tokenów w aplikacji (po przekroczeniu HTTP 429), limit długości pytania i odpowiedzi. Budżet jest twardym limitem: przed wywołaniem modelu aplikacja rezerwuje szacowany koszt (wejście + maks. wyjście), a potem rozlicza faktyczne zużycie; przy przekroczeniu czasu rezerwacja zostaje policzona.
- **Limit zapytań:** 10/min i 300/dzień na klienta liczą się tylko dla pytań (`POST /v1/chat` i wywołania narzędzia MCP `ask_candidate`, wspólna pula). Żądania protokołu MCP (`initialize`, `tools/list`, ping) mają osobny limit 60/min i 3000/dzień.
- **Prompt injection:** model nie ma żadnych narzędzi ani dostępu do danych poza publicznym profilem, więc udany atak nie ma czego wykraść ani zmienić. Dodatkowo: treść od rozmówcy traktowana jako dane, ukryty znacznik w prompcie, a odpowiedź, która go zawiera, jest blokowana; historia rozmowy walidowana (tylko role user/assistant, naprzemiennie, maks. 6 wpisów), a odpowiedzi agenta w historii są przyjmowane tylko z podpisem HMAC wystawionym przez serwer, więc klient nie dopisze sfabrykowanej odpowiedzi „asystenta”.
- **Brak funkcji administracyjnych:** nie ma panelu ani endpointów admina. Zmiana tokenów lub profilu = edycja pliku na serwerze i restart kontenera.
- **Sekrety:** tylko w `.env` na serwerze (`chmod 600`), poza repozytorium i obrazem Dockera. Do API trafia skrót tokenu, nie token.

## Użycie programowe

### REST

```bash
curl -s https://agent.example.com/v1/chat \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"message": "Jakie projekty z agentami AI zrealizował kandydat?", "history": []}'
```

Odpowiedź:

```json
{"answer": "…", "usage": {"input_tokens": 2100, "output_tokens": 180}, "signature": "<hex>"}
```

`history` (opcjonalnie): poprzednie wymiany `[{"role": "user", "content": "…"}, {"role": "assistant", "content": "…", "signature": "<hex>"}]`, maksymalnie 6 ostatnich wpisów. Przy każdej odpowiedzi agenta odeślij `signature` z odpowiedzi, w której ją dostałeś; podpis obejmuje parę pytanie + odpowiedź. Podpisy tracą ważność po restarcie serwera: wtedy serwer zwraca `422 invalid_history`, a klient powinien zacząć rozmowę bez historii. Aktualne limity (`max_message_chars`, `max_answer_chars`, `max_history_messages`) zwraca `GET /v1/auth/check`. Schemat: `GET /openapi.json`.

Kody błędów: `401` brak lub zły token, `422` złe dane (`error`: `invalid_message` albo `invalid_history`), `429` limit zapytań albo dziennego budżetu (nagłówek `Retry-After`), `503` model chwilowo niedostępny.

### MCP (Streamable HTTP)

Adres `https://agent.example.com/mcp`, nagłówek `Authorization: Bearer <TOKEN>`, jedno narzędzie tylko do odczytu: `ask_candidate(question: str) -> str`.

Claude Code:

```bash
claude mcp add --transport http candidate https://agent.example.com/mcp \
  --header "Authorization: Bearer <TOKEN>"
```

Inny klient MCP (JSON):

```json
{"mcpServers": {"candidate": {"type": "http", "url": "https://agent.example.com/mcp",
  "headers": {"Authorization": "Bearer <TOKEN>"}}}}
```

## Uruchomienie lokalne i testy

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                       # bez sieci, model zastąpiony atrapą
```

Testy obejmują: autoryzację (brak, zły, wygasły token), limity zapytań i budżetu, walidację wejścia i historii, brak endpointów admina, tytuł strony odporny na „notatkę testową”, blokadę wycieku promptu, błędy dostawcy bez szczegółów, MCP (lista narzędzi, wywołanie, odrzucenie obcego nagłówka Host, limit liczony tylko dla wywołań narzędzia), podpisy historii (odrzucenie sfabrykowanej odpowiedzi), twardy budżet przy równoległych zapytaniach.

Sprawdzenie żywego agenta (fakty, niewiedza, prompt injection; kilka groszy):

```bash
AGENT_URL=https://agent.example.com AGENT_TOKEN=<TOKEN> python scripts/eval_live.py
```

## Wdrożenie (VPS z Dockerem i nginx)

1. `python scripts/new_token.py mkm 2026-12-31`: token do przekazania i wpis do `ACCESS_TOKENS`.
2. Na serwerze: `.env` z `.env.example` (`chmod 600`), `profile/profil.md` (wzór: `profile/profil.example.md`).
3. `docker compose up -d --build` (kontener słucha tylko na `127.0.0.1:8095`).
4. `deploy/nginx-agent.conf` → `/etc/nginx/conf.d/agent.conf`, `sudo nginx -t && sudo systemctl reload nginx`.
5. `sudo certbot --nginx -d agent.example.com` (HTTPS i przekierowanie z HTTP).

Unieważnienie dostępu: usunąć wpis z `ACCESS_TOKENS` i `docker compose up -d`. Tokeny wygasają same po dacie z wpisu.
