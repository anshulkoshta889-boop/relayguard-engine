"""Optional Telegram ChatOps: hot-lead handoff and remote control.

Starts only when both ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` are set.
Uses nothing but ``urllib.request`` (long polling, no webhook, no extra
dependency).

Commands: ``/status /inboxes /waterfall /pause [worker] /resume [worker]
/council [run] /approve <reply_id> [1|2] /reject <reply_id> [reason] /pending
/help``.

Security model
--------------
* Only messages from the configured chat id are obeyed; everything else is
  ignored. In a group chat, every member of that group can issue commands, so
  use a private chat (or a group you fully trust).
* Updates that piled up while the engine was offline are discarded on startup,
  so a stale ``/approve`` can never fire after a restart.
* Replies are sent as plain text (no Markdown), so prospect-written content
  cannot break or spoof message formatting.
* The bot token is scrubbed from every logged error.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from relayguard.ai_router import redact
from relayguard.reply_copilot import ReplyError

log = logging.getLogger("relayguard.chatops")

TELEGRAM_API = "https://api.telegram.org"
MAX_MESSAGE_CHARS = 3900
REPLY_ID_RE = re.compile(r"^[0-9a-f]{6,32}$")
TOKEN_ENV = "TELEGRAM_BOT_TOKEN"
CHAT_ENV = "TELEGRAM_CHAT_ID"

HELP_TEXT = (
    "RelayGuard ChatOps\n"
    "/status - engine health and guardrails\n"
    "/inboxes - inbox pool health\n"
    "/waterfall - enrichment hit rates\n"
    "/pause [worker] - pause one worker, or all sends if omitted\n"
    "/resume [worker] - resume one worker, or everything if omitted\n"
    "/council [run] - angle weights, or run the AI council now\n"
    "/pending - replies waiting for approval\n"
    "/approve <reply_id> [1|2] - approve a draft (default option 1)\n"
    "/reject <reply_id> [reason] - reject a reply's drafts"
)

# (url, JSON payload, timeout seconds) -> decoded Telegram response
Transport = Callable[[str, dict[str, Any], float], dict[str, Any]]


class ChatOpsError(RuntimeError):
    """A Telegram API call failed (the message never contains the token)."""


def telegram_post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:200].decode("utf-8", "replace") if exc.fp else ""
        raise ChatOpsError(f"HTTP {exc.code}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatOpsError(f"network error: {exc}") from None
    try:
        data = json.loads(body)
    except ValueError:
        raise ChatOpsError("non-JSON response from Telegram") from None
    if not isinstance(data, dict) or not data.get("ok"):
        description = data.get("description", "unknown error") if isinstance(data, dict) else "bad shape"
        raise ChatOpsError(f"Telegram API error: {description}")
    return data


class TelegramClient:
    def __init__(self, token: str, transport: Transport | None = None) -> None:
        self.token = token
        self.transport = transport or telegram_post

    def _call(self, method: str, payload: dict[str, Any], timeout: float = 15.0) -> Any:
        url = f"{TELEGRAM_API}/bot{self.token}/{method}"
        try:
            data = self.transport(url, payload, timeout)
        except ChatOpsError as exc:
            raise ChatOpsError(redact(str(exc), [self.token])) from None
        except Exception as exc:
            raise ChatOpsError(redact(f"{type(exc).__name__}: {exc}", [self.token])) from None
        return data.get("result")

    def send_message(self, chat_id: str, text: str) -> None:
        self._call(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": text[:MAX_MESSAGE_CHARS],
                "disable_web_page_preview": True,
            },
        )

    def get_updates(self, offset: int | None, poll_timeout: int) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {"timeout": poll_timeout, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        result = self._call("getUpdates", payload, timeout=poll_timeout + 10.0)
        return [item for item in (result or []) if isinstance(item, dict)]


# ------------------------------------------------------------------ parsing


@dataclass(frozen=True)
class Command:
    name: str
    args: tuple[str, ...]


def parse_command(text: str) -> Command | None:
    """``/Status@MyBot  a b`` -> ``Command('status', ('a', 'b'))``; ``None`` if not a command."""
    match = re.match(r"^\s*/([A-Za-z_]+)(?:@\w+)?(?:\s+(.*))?$", text, re.S)
    if not match:
        return None
    return Command(match.group(1).lower(), tuple((match.group(2) or "").split()))


# --------------------------------------------------------------- formatting


def _error_text(exc: Exception) -> str:
    detail = getattr(exc, "detail", None)  # FastAPI HTTPException
    return str(detail if detail is not None else exc)[:300]


def _snippet(text: str, limit: int) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def format_hot_lead(detail: Mapping[str, Any]) -> str:
    """Telegram message for a new reply that needs a human decision."""
    reply, approval = detail["reply"], detail["approval"]
    hot = reply["classification"] == "INTERESTED"
    lines = [
        ("HOT LEAD" if hot else "Objection needs a decision")
        + f" ({reply['classification']}, {reply['confidence']:.0%} via {reply['classifier_tier']})",
        f"From: {reply['from_name'] or reply['from_email']} <{reply['from_email']}>",
        f"Angle: {reply['angle_tag']}",
        "",
        f"“{_snippet(reply['body'], 300)}”",
        "",
    ]
    for draft in approval["drafts"]:
        lines.append(f"Option {draft['option']} - {draft['label']}:")
        lines.append(_snippet(draft["body"], 350))
        lines.append("")
    rid = reply["reply_id"]
    lines += [f"/approve {rid} 1", f"/approve {rid} 2", f"/reject {rid}"]
    return "\n".join(lines)


def format_status(engine: Any) -> str:
    health = engine.health()
    guard = engine.guardrails()
    breakers = guard["active_breakers"]
    lines = [
        f"Engine: {health['status'].upper()} (uptime {health['uptime_sec']:.0f}s)",
        f"DB ok: {health['db_ok']} ({health['journal_mode']})",
        f"Workers alive: {health['active_workers']}   Healthy inboxes: {health['healthy_inboxes']}",
        f"Sends last 60s: {guard['sends_last_60s']}   Domains in cooldown: {guard['domains_in_cooldown']}",
        f"DNC domains: {guard['dnc_domain_count']}   Paused workers: {', '.join(guard['paused_workers']) or 'none'}",
        f"Breakers: {', '.join(breakers) if breakers else 'none'}",
    ]
    copilot = getattr(engine, "copilot", None)
    if copilot is not None:
        lines.append(f"AI mode: {copilot.mode}   Replies awaiting approval: {len(copilot.pending())}")
    return "\n".join(lines)


def format_inboxes(inboxes: list[dict[str, Any]]) -> str:
    icons = {"HEALTHY": "OK", "WARMING": "WARM", "ISOLATED_DNS": "DNS-ISOLATED", "TRIPPED_REPUTATION": "TRIPPED"}
    lines = ["Inbox pool:"]
    for node in inboxes:
        lines.append(
            f"[{icons.get(node['status'], node['status'])}] {node['inbox_id']} "
            f"health {node['health_score']:.0f}, sent {node['daily_sent']}/{node['daily_warmup_cap']}, "
            f"bounce {node['bounce_rate_pct']:.2f}%, spam {node['spam_complaint_pct']:.2f}%"
        )
    return "\n".join(lines)


def format_waterfall(stats: Mapping[str, Any]) -> str:
    return "\n".join(
        [
            f"Waterfall enrichment ({stats['total']} leads)",
            f"Tier A hits: {stats['tier_a_hits']} ({stats['tier_a_rate_pct']}%)",
            f"Tier B hits: {stats['tier_b_hits']} ({stats['tier_b_rate_pct']}%)",
            f"SMTP pattern hits: {stats['smtp_hits']} ({stats['smtp_rate_pct']}%)",
            f"Catch-all fallbacks: {stats['catch_all_fallbacks']} ({stats['catch_all_fallbacks_rate_pct']}%)",
            f"Rejected unverified: {stats['rejected_unverified']} ({stats['rejected_unverified_rate_pct']}%)",
            f"Provider errors: {stats['provider_errors']}",
        ]
    )


def format_council(status: Mapping[str, Any]) -> str:
    weights = status["weights"]
    lines = [
        f"AI council ({status['ai_mode']}, tiers: {' > '.join(status['tiers'])})",
        f"Weights v{status['version']} (bounds {status['bounds']['min']}x-{status['bounds']['max']}x):",
    ]
    lines += [f"  {angle}: {weight}x" for angle, weight in sorted(weights.items())] or ["  (none yet)"]
    run = status.get("latest_run")
    if run:
        lines.append(f"Last run {run['run_id']} via {run['tier']}: {_snippet(run['rationale'], 200)}")
    return "\n".join(lines)


# --------------------------------------------------------------- controller


class ChatOpsController:
    """Maps parsed commands onto the engine. Pure text in, text out."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def handle(self, text: str) -> str | None:
        command = parse_command(text)
        if command is None:
            return None
        handler = getattr(self, f"cmd_{command.name}", None)
        if handler is None:
            return f"Unknown command /{command.name}.\n\n{HELP_TEXT}"
        try:
            return str(handler(command.args))
        except ReplyError as exc:
            return f"Could not do that: {exc}"
        except Exception as exc:  # the controller must never crash the bot loop
            log.exception("chatops command /%s failed", command.name)
            return f"Command failed: {_error_text(exc)}"

    def cmd_start(self, args: tuple[str, ...]) -> str:
        return HELP_TEXT

    cmd_help = cmd_start

    def cmd_status(self, args: tuple[str, ...]) -> str:
        return format_status(self.engine)

    def cmd_inboxes(self, args: tuple[str, ...]) -> str:
        return format_inboxes(self.engine.inboxes())

    def cmd_waterfall(self, args: tuple[str, ...]) -> str:
        return format_waterfall(self.engine.enricher.stats())

    def cmd_pause(self, args: tuple[str, ...]) -> str:
        worker = args[0].lower() if args else None
        self.engine.pause(worker)
        return f"Paused {worker}." if worker else "Global pause ON: all sends are blocked."

    def cmd_resume(self, args: tuple[str, ...]) -> str:
        worker = args[0].lower() if args else None
        self.engine.resume(worker, None)
        return f"Resumed {worker}." if worker else "Global pause OFF: everything resumed."

    def cmd_council(self, args: tuple[str, ...]) -> str:
        if args and args[0].lower() == "run":
            run = self.engine.council.run(trigger="chatops")
            moved = ", ".join(f"{a}={w}x" for a, w in sorted(run["applied"].items())) or "no angles yet"
            return f"Council run {run['run_id']} ({run['tier']}, {run['status']}): {moved}\n{_snippet(run['rationale'], 300)}"
        return format_council(self.engine.council.status())

    def cmd_pending(self, args: tuple[str, ...]) -> str:
        pending = self.engine.copilot.pending(10)
        if not pending:
            return "No replies are waiting for approval."
        lines = [f"{len(pending)} reply(ies) awaiting approval:"]
        for item in pending:
            lines.append(f"{item['reply_id']}  {item['classification']}  {item['from_email']}")
        return "\n".join(lines)

    @staticmethod
    def _reply_id(args: tuple[str, ...]) -> str | None:
        return args[0].lower() if args and REPLY_ID_RE.match(args[0].lower()) else None

    def cmd_approve(self, args: tuple[str, ...]) -> str:
        reply_id = self._reply_id(args)
        if reply_id is None:
            return "Usage: /approve <reply_id> [1|2]"
        option = 1
        if len(args) > 1:
            if args[1] not in ("1", "2"):
                return "Option must be 1 or 2. Usage: /approve <reply_id> [1|2]"
            option = int(args[1])
        result = self.engine.copilot.approve(reply_id, option=option, decided_by="telegram")
        return (
            f"Approved option {result['selected_option']} for {reply_id}.\n"
            f"CRM webhook: {result['webhook_status']}\n\n{_snippet(result['final_body'], 600)}"
        )

    def cmd_reject(self, args: tuple[str, ...]) -> str:
        reply_id = self._reply_id(args)
        if reply_id is None:
            return "Usage: /reject <reply_id> [reason]"
        self.engine.copilot.reject(reply_id, " ".join(args[1:]) or None, decided_by="telegram")
        return f"Rejected {reply_id}."


# ---------------------------------------------------------------------- bot


class ChatOpsBot:
    def __init__(
        self,
        engine: Any,
        token: str,
        chat_id: str,
        transport: Transport | None = None,
        poll_timeout: int = 10,
    ) -> None:
        self.client = TelegramClient(token, transport)
        self.chat_id = str(chat_id).strip()
        self.controller = ChatOpsController(engine)
        self.poll_timeout = poll_timeout
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset: int | None = None
        self.handled_count = 0
        self.ignored_count = 0

    @classmethod
    def from_env(
        cls,
        engine: Any,
        transport: Transport | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> ChatOpsBot | None:
        env = os.environ if environ is None else environ
        token, chat_id = env.get(TOKEN_ENV, "").strip(), env.get(CHAT_ENV, "").strip()
        if not token or not chat_id:
            return None
        return cls(engine, token, chat_id, transport)

    def notify_hot_lead(self, detail: dict[str, Any]) -> None:
        """Listener for ``ReplyCopilot``: push new approvals to the operator."""
        self.client.send_message(self.chat_id, format_hot_lead(detail))

    def process_update(self, update: Mapping[str, Any]) -> str | None:
        message = update.get("message")
        if not isinstance(message, dict):
            return None
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        if str(chat.get("id", "")) != self.chat_id:
            self.ignored_count += 1
            log.warning("ignored a message from an unauthorized chat")
            return None
        text = message.get("text")
        if not isinstance(text, str):
            return None
        answer = self.controller.handle(text)
        if answer is not None:
            self.handled_count += 1
            self.client.send_message(self.chat_id, answer)
        return answer

    def drop_backlog(self) -> None:
        """Skip anything sent while the engine was offline."""
        updates = self.client.get_updates(-1, 0)
        if updates:
            self._offset = int(updates[-1]["update_id"]) + 1

    def poll_once(self) -> int:
        updates = self.client.get_updates(self._offset, self.poll_timeout)
        for update in updates:
            self._offset = int(update["update_id"]) + 1  # advance first: no poison loops
            try:
                self.process_update(update)
            except Exception as exc:
                log.warning("chatops update failed: %s", redact(str(exc), [self.client.token]))
        return len(updates)

    def run(self) -> None:
        try:
            self.drop_backlog()
        except ChatOpsError as exc:
            log.warning("could not drop Telegram backlog: %s", exc)
        failures = 0
        while not self.stop_event.is_set():
            try:
                self.poll_once()
                failures = 0
            except Exception as exc:
                failures += 1
                log.warning("telegram poll failed: %s", redact(str(exc), [self.client.token]))
                self.stop_event.wait(min(60.0, 2.0**failures))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.stop_event.clear()
        self._thread = threading.Thread(target=self.run, name="relayguard-chatops", daemon=True)
        self._thread.start()
        log.info("Telegram ChatOps started")

    def stop(self, timeout: float = 3.0) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
