"""Three-tier AI routing with automatic failover.

Tier 1  Gemini      (``GEMINI_API_KEY``)
Tier 2  OpenRouter  (``OPENROUTER_API_KEY``)
Tier 3  deterministic fallback supplied by the caller (never fails)

With no keys configured, or with ``RELAYGUARD_AI_MODE=offline``, the router runs
in ``simulated_copilot`` mode: only the deterministic tier is used, so the whole
engine works out of the box with no paid API and no network access.

Only the standard library is used for HTTP (``urllib.request``). API keys are
sent in headers, never in URLs, and are scrubbed from every logged error.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Protocol, TypeVar

log = logging.getLogger("relayguard.ai_router")

T = TypeVar("T")

OFFLINE_ENV = "RELAYGUARD_AI_MODE"
DETERMINISTIC_TIER = "deterministic"
MODE_LIVE = "live"
MODE_SIMULATED = "simulated_copilot"

# (url, headers, JSON payload, timeout seconds) -> decoded JSON response
Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class AIProviderError(RuntimeError):
    """A provider could not produce a usable answer."""


def redact(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove known secrets and anything shaped like a bearer token or API key."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._\-]+", "Bearer ***", text)
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9_\-]{16,}", "***", text)


def http_post_json(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    """POST JSON with urllib and return the decoded JSON body."""
    if not url.lower().startswith(("https://", "http://")):
        raise AIProviderError("only http(s) URLs are allowed")
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace") if exc.fp else ""
        raise AIProviderError(f"HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise AIProviderError(f"network error: {exc}") from None
    try:
        decoded = json.loads(body)
    except ValueError as exc:
        raise AIProviderError(f"non-JSON response: {exc}") from None
    if not isinstance(decoded, dict):
        raise AIProviderError("unexpected response shape")
    return decoded


def extract_json(text: str) -> Any:
    """Parse the first JSON object in a model answer, tolerating code fences."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except ValueError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in model output")
    return json.loads(cleaned[start : end + 1])


class AIProvider(Protocol):
    name: str

    def available(self) -> bool: ...

    def complete(self, system: str, user: str) -> str:
        """Return the raw text answer (expected to be JSON)."""


class GeminiProvider:
    """Tier 1: Google Gemini ``generateContent``."""

    name = "gemini"
    ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        transport: Transport | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        ).strip()
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self.transport = transport or http_post_json
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
            },
        }
        data = self.transport(
            self.ENDPOINT.format(model=self.model),
            {"x-goog-api-key": self.api_key},
            payload,
            self.timeout,
        )
        try:
            return str(data["candidates"][0]["content"]["parts"][0]["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(f"unexpected Gemini response: {exc!r}") from None


class OpenRouterProvider:
    """Tier 2: OpenRouter chat completions."""

    name = "openrouter"
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        transport: Transport | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        ).strip()
        self.model = model or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        self.transport = transport or http_post_json
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.api_key)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = self.transport(
            self.ENDPOINT,
            {"Authorization": f"Bearer {self.api_key}", "X-Title": "RelayGuard Engine"},
            payload,
            self.timeout,
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(f"unexpected OpenRouter response: {exc!r}") from None


@dataclass
class Attempt:
    tier: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"tier": self.tier, "ok": self.ok, "detail": self.detail}


@dataclass
class RouterResult(Generic[T]):
    value: T
    tier: str
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def failed_over(self) -> bool:
        return any(not attempt.ok and attempt.detail != "not configured" for attempt in self.attempts)


class AIRouter:
    """Try each provider in order, validating its answer, then fall back."""

    def __init__(
        self,
        providers: Sequence[AIProvider] | None = None,
        failure_cooldown_sec: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.providers: list[AIProvider] = list(providers or [])
        self.failure_cooldown_sec = failure_cooldown_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._cooldown_until: dict[str, float] = {}

    @classmethod
    def from_env(cls, transport: Transport | None = None) -> AIRouter:
        if os.environ.get(OFFLINE_ENV, "").strip().lower() in ("offline", "demo", "simulated"):
            return cls([])
        return cls(
            [
                GeminiProvider(transport=transport),
                OpenRouterProvider(transport=transport),
            ]
        )

    @property
    def mode(self) -> str:
        return MODE_LIVE if any(p.available() for p in self.providers) else MODE_SIMULATED

    @property
    def tiers(self) -> list[str]:
        return [*(p.name for p in self.providers if p.available()), DETERMINISTIC_TIER]

    def _in_cooldown(self, name: str) -> bool:
        with self._lock:
            return self._clock() < self._cooldown_until.get(name, 0.0)

    def _trip(self, name: str) -> None:
        with self._lock:
            self._cooldown_until[name] = self._clock() + self.failure_cooldown_sec

    def run(
        self,
        system: str,
        user: str,
        parse: Callable[[str], T],
        fallback: Callable[[], T],
    ) -> RouterResult[T]:
        """Return the first provider answer that ``parse`` accepts, else ``fallback()``.

        ``parse`` must raise on anything unusable (bad JSON, wrong labels, out of
        range numbers); that counts as a provider failure and triggers failover.
        """
        attempts: list[Attempt] = []
        for provider in self.providers:
            if not provider.available():
                attempts.append(Attempt(provider.name, False, "not configured"))
                continue
            if self._in_cooldown(provider.name):
                attempts.append(Attempt(provider.name, False, "cooling down after failure"))
                continue
            secrets = [getattr(provider, "api_key", "")]
            try:
                value = parse(provider.complete(system, user))
            except Exception as exc:  # any failure must fall through to the next tier
                detail = redact(f"{type(exc).__name__}: {exc}", secrets)[:300]
                log.warning("AI tier %s failed: %s", provider.name, detail)
                self._trip(provider.name)
                attempts.append(Attempt(provider.name, False, detail))
                continue
            attempts.append(Attempt(provider.name, True))
            return RouterResult(value, provider.name, attempts)
        attempts.append(Attempt(DETERMINISTIC_TIER, True))
        return RouterResult(fallback(), DETERMINISTIC_TIER, attempts)
