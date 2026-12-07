"use strict";

(() => {
  const MAX_HISTORY = 6;
  const MAX_CHARS = 4000;
  const WARN_CHARS = 3600;
  const MAX_INPUT_PX = 320;
  const state = { token: "", history: [], busy: false };

  const $ = (id) => document.getElementById(id);
  const accessForm = $("access");
  const chat = $("chat");
  const log = $("log");
  const askForm = $("ask");
  const input = $("message");
  const sendButton = $("send");
  const statusLine = $("status");
  const suggestions = $("suggestions");
  const counter = $("counter");
  const tokenInput = $("token");
  const connectButton = $("connect");
  const accessHint = $("access-hint");
  const DEFAULT_HINT = accessHint.textContent;
  const CONNECT_LABEL = connectButton.textContent;

  const ACCESS_ERRORS = {
    empty: "Wklej token dostępu.",
    invalid: "Token dostępu jest nieprawidłowy albo wygasł.",
    failed: "Nie udało się sprawdzić tokenu. Spróbuj za chwilę.",
    offline: "Brak połączenia z serwerem.",
  };

  const ERRORS = {
    401: "Token jest nieprawidłowy albo wygasł. Wklej go ponownie.",
    422: "Pytanie jest puste albo za długie.",
    429: "Limit zapytań został osiągnięty. Spróbuj za chwilę.",
    503: "Agent jest chwilowo niedostępny. Spróbuj za chwilę.",
  };

  const LINK_PATTERN = /(https?:\/\/[^\s<>"')\]]+|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})/g;
  const TRAILING_PUNCTUATION = /[.,;:!?]+$/;

  function linkElement(match) {
    const anchor = document.createElement("a");
    const isEmail = !match.startsWith("http");
    anchor.href = isEmail ? `mailto:${match}` : match;
    anchor.textContent = match;
    if (!isEmail) {
      anchor.target = "_blank";
      anchor.rel = "noopener noreferrer nofollow";
    }
    return anchor;
  }

  // Zamienia adresy www i e-mail na linki bez użycia innerHTML (tekst modelu nigdy nie jest HTML-em).
  function renderWithLinks(container, text) {
    let last = 0;
    for (const found of text.matchAll(LINK_PATTERN)) {
      const match = found[0].replace(TRAILING_PUNCTUATION, "");
      container.append(text.slice(last, found.index), linkElement(match));
      last = found.index + match.length;
    }
    container.append(text.slice(last));
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function label(text, number) {
    const node = element("p", "turn__label mono");
    if (number) node.append(element("span", "num", number), " ");
    node.append(text);
    return node;
  }

  // Jeden wpis protokołu: ponumerowane pytanie, a pod nim odpowiedź agenta (na start: „przegląda profil”).
  function addTurn(question) {
    const number = String(log.children.length + 1).padStart(2, "0");
    const turn = element("li", "turn");
    const you = element("div", "turn__you");
    you.append(label("Ty", `[${number}]`), element("p", "turn__q", question));
    const answer = element("div", "turn__a");
    const body = element("p", "turn__body");
    body.append(element("span", "pending", "Agent przegląda profil kandydata…"));
    answer.append(label("Agent · odpowiedź"), body);
    turn.append(you, answer);
    log.append(turn);
    turn.scrollIntoView({ behavior: "smooth", block: "start" });
    return body;
  }

  function fillAnswer(body, text) {
    body.replaceChildren();
    renderWithLinks(body, text);
  }

  function setBusy(busy) {
    state.busy = busy;
    sendButton.disabled = busy;
    input.disabled = busy;
    if (busy) statusLine.textContent = "";
  }

  function fitInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, MAX_INPUT_PX)}px`;
    const length = input.value.length;
    counter.textContent = `${length} / ${MAX_CHARS}`;
    counter.classList.toggle("counter--warn", length >= WARN_CHARS);
  }

  function restoreQuestion(question) {
    input.value = question;
    fitInput();
  }

  function lockOut(message) {
    state.token = "";
    state.busy = false;
    chat.hidden = true;
    accessForm.hidden = false;
    tokenInput.value = "";
    tokenInput.focus();
    statusLine.textContent = "";
    sendButton.disabled = false;
    input.disabled = false;
    setAccessHint(message, true);
  }

  function setAccessHint(message, isError) {
    accessHint.textContent = message;
    accessHint.classList.toggle("hint--error", isError);
    tokenInput.setAttribute("aria-invalid", String(isError));
  }

  function setConnecting(connecting) {
    connectButton.disabled = connecting;
    tokenInput.disabled = connecting;
    connectButton.textContent = connecting ? "Sprawdzam…" : CONNECT_LABEL;
  }

  // Token nie zawiera znaku =, więc wklejona cała linia „mkm=TOKEN” albo „Bearer TOKEN” daje sam token.
  function normalizeToken(raw) {
    const value = raw.trim().replace(/^bearer\s+/i, "");
    return value.slice(value.lastIndexOf("=") + 1).replace(/^["']+|["']+$/g, "").trim();
  }

  // Sprawdza token na serwerze przed otwarciem czatu. Zwraca klucz błędu albo null.
  async function verifyToken(token) {
    try {
      const response = await fetch("/v1/auth/check", { headers: { Authorization: `Bearer ${token}` } });
      if (response.status === 401) return "invalid";
      return response.ok ? null : "failed";
    } catch {
      return "offline";
    }
  }

  async function ask(question) {
    if (state.busy || !question) return;
    suggestions.hidden = true;
    input.value = "";
    fitInput();
    const answerBody = addTurn(question);
    setBusy(true);
    try {
      const response = await fetch("/v1/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${state.token}` },
        body: JSON.stringify({ message: question, history: state.history.slice(-MAX_HISTORY) }),
      });
      if (response.status === 401) {
        log.lastElementChild?.remove();
        lockOut(ERRORS[401]);
        return;
      }
      if (!response.ok) {
        log.lastElementChild?.remove();
        setBusy(false);
        statusLine.textContent = ERRORS[response.status] || "Coś poszło nie tak. Spróbuj ponownie.";
        restoreQuestion(question);
        return;
      }
      const data = await response.json();
      fillAnswer(answerBody, data.answer);
      state.history = [
        ...state.history,
        { role: "user", content: question },
        { role: "assistant", content: data.answer },
      ].slice(-MAX_HISTORY);
      setBusy(false);
    } catch {
      log.lastElementChild?.remove();
      setBusy(false);
      statusLine.textContent = "Brak połączenia z serwerem.";
      restoreQuestion(question);
    }
    if (!log.children.length) suggestions.hidden = false;
    if (state.token) input.focus();
  }

  accessForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (connectButton.disabled) return;
    const token = normalizeToken(tokenInput.value);
    if (!token) {
      setAccessHint(ACCESS_ERRORS.empty, true);
      tokenInput.focus();
      return;
    }
    setConnecting(true);
    const error = await verifyToken(token);
    setConnecting(false);
    if (error) {
      setAccessHint(ACCESS_ERRORS[error], true);
      tokenInput.focus();
      tokenInput.select();
      return;
    }
    setAccessHint(DEFAULT_HINT, false);
    state.token = token;
    accessForm.hidden = true;
    chat.hidden = false;
    input.focus();
  });

  tokenInput.addEventListener("input", () => {
    if (accessHint.classList.contains("hint--error")) setAccessHint(DEFAULT_HINT, false);
  });

  input.addEventListener("input", fitInput);

  askForm.addEventListener("submit", (event) => {
    event.preventDefault();
    ask(input.value.trim());
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      askForm.requestSubmit();
    }
  });

  suggestions.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-q]");
    if (button) ask(button.dataset.q);
  });
})();
