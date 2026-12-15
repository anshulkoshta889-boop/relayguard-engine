"""FastAPI REST and WebSocket control plane.

The control endpoints are unauthenticated: keep the server bound to localhost.
"""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from relayguard import __version__
from relayguard.ai_council import WEIGHTS_NAME, AICouncil, WeightsStore
from relayguard.ai_router import AIRouter
from relayguard.chatops import ChatOpsBot
from relayguard.compliance_guard import (
    ComplianceFirewall,
    active_breakers,
    pause_file,
)
from relayguard.models import (
    BuyingSignalEvent,
    EnrichmentSource,
    InboxStatus,
    SmtpStatus,
    TriggerType,
    utc_now,
)
from relayguard.reply_copilot import (
    ApprovalStateError,
    InvalidReplyError,
    ReplyCopilot,
    ReplyNotFoundError,
)
from relayguard.storage import DEFAULT_DB_NAME, ConfigManager, Ledger
from relayguard.waterfall import WaterfallEnricher, pattern_email
from relayguard.workers import DEFAULT_COUNCIL_INTERVAL_SEC, WorkerSupervisor

CONFIG_NAME = "relayguard_config.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_FILE = STATIC_DIR / "index.html"
DNS_RECORDS = ("spf", "dkim", "dmarc")
TRUTHY = ("1", "true", "yes", "on")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in TRUTHY


def _env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


class ControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker: str | None = Field(default=None, description="Omit for a global action.")
    repair_inbox_id: str | None = Field(
        default=None, description="Resume only: restore SPF/DKIM/DMARC on an inbox."
    )


class InjectEventRequest(BaseModel):
    """A custom lead. The defaults pass every gate, so change what you want to test."""

    model_config = ConfigDict(extra="forbid")

    company_name: str = "Injected Test Co"
    domain: str = "injected-test.example"
    contact_name: str = "Jordan Hayes"
    contact_email: str | None = None
    role_title: str = "VP of Sales"
    trigger_type: TriggerType = TriggerType.FUNDING_ROUND
    trigger_detail: str = "Manually injected event"
    signal_age_hours: float = 2.0
    intent_score: float = 92.0
    enrichment_source: EnrichmentSource = EnrichmentSource.PROVIDER_A
    smtp_status: SmtpStatus = SmtpStatus.VALID
    angle_tag: str = "manual"
    run_waterfall: bool = Field(
        default=False, description="Replace email and verification with a waterfall run."
    )


class ReplyIngestRequest(BaseModel):
    """A prospect reply, as a mail webhook or an operator would submit it."""

    model_config = ConfigDict(extra="forbid")

    from_email: str = Field(min_length=3, max_length=320)
    body: str = Field(min_length=1, max_length=20000)
    from_name: str = Field(default="", max_length=200)
    subject: str = Field(default="", max_length=300)
    event_id: str | None = Field(
        default=None, max_length=64, description="Optional: the send this answers."
    )
    process: bool = Field(
        default=True,
        description="Classify immediately. False stores it for the reply_copilot worker.",
    )


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option: int = Field(default=1, ge=1, le=2, description="Which of the 2 drafts to approve.")
    edited_body: str | None = Field(
        default=None, max_length=5000, description="Optional human edit of the chosen draft."
    )
    decided_by: str = Field(default="api", min_length=1, max_length=64)


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=300)
    decided_by: str = Field(default="api", min_length=1, max_length=64)


class CouncilRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dry_run: bool = Field(default=False, description="Propose and validate, but do not write weights.")


class Engine:
    """Wires the layers together for one application lifetime."""

    def __init__(
        self,
        db_path: Path,
        config_path: Path,
        runtime_dir: Path,
        ai_router: AIRouter | None = None,
    ) -> None:
        self.runtime_dir = runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(db_path)
        self.config_manager = ConfigManager(config_path)
        self.firewall = ComplianceFirewall(self.ledger, self.config_manager, runtime_dir)
        self.enricher = WaterfallEnricher()
        self.router = ai_router if ai_router is not None else AIRouter.from_env()
        self.weights = WeightsStore(runtime_dir / WEIGHTS_NAME)
        self.copilot = ReplyCopilot(self.ledger, self.config_manager, self.router)
        self.council = AICouncil(self.ledger, self.weights, self.router, self.config_manager)
        self.supervisor = WorkerSupervisor(
            self.ledger,
            self.config_manager,
            self.firewall,
            self.enricher,
            runtime_dir,
            copilot=self.copilot,
            council=self.council,
            simulate_replies=_env_flag("RELAYGUARD_SIMULATE_REPLIES"),
            council_interval_sec=_env_float(
                "RELAYGUARD_COUNCIL_INTERVAL_SEC", DEFAULT_COUNCIL_INTERVAL_SEC
            ),
        )
        self.chatops: ChatOpsBot | None = None
        self.started_at = time.monotonic()

    def start_chatops(self) -> bool:
        """Start the Telegram bot if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""
        bot = ChatOpsBot.from_env(self)
        if bot is None:
            return False
        self.copilot.add_listener(bot.notify_hot_lead)
        bot.start()
        self.chatops = bot
        return True

    def stop_chatops(self) -> None:
        if self.chatops is not None:
            self.chatops.stop()
            self.chatops = None

    def health(self) -> dict[str, Any]:
        db_ok = self.ledger.is_ok()
        inboxes = self.ledger.refresh_inbox_health(self.config_manager.get())
        healthy = sum(
            n.status in (InboxStatus.HEALTHY, InboxStatus.WARMING) for n in inboxes
        )
        active = self.supervisor.active_count()
        degraded = not db_ok or healthy == 0 or (
            self.supervisor.running and active < len(self.supervisor.workers)
        )
        return {
            "status": "degraded" if degraded else "ok",
            "uptime_sec": round(time.monotonic() - self.started_at, 3),
            "db_ok": db_ok,
            "journal_mode": self.ledger.journal_mode,
            "active_workers": active,
            "healthy_inboxes": healthy,
        }

    def workers(self) -> list[dict[str, Any]]:
        return [beat.model_dump(mode="json") for beat in self.supervisor.heartbeats()]

    def inboxes(self) -> list[dict[str, Any]]:
        nodes = self.ledger.refresh_inbox_health(self.config_manager.get())
        return [node.model_dump(mode="json") for node in nodes]

    def guardrails(self) -> dict[str, Any]:
        config = self.config_manager.get()
        counts = self.ledger.decision_counts()
        breakers = active_breakers(self.firewall.snapshot())
        paused = [
            w.name
            for w in self.supervisor.workers
            if pause_file(self.runtime_dir, w.name).exists()
        ]
        return {
            "active_breakers": breakers,
            "paused_workers": paused,
            "dnc_domain_count": len(config.dnc_domains),
            "dnc_blocks": counts.get("DNC_DOMAIN_BLOCKED", 0),
            "domains_in_cooldown": self.ledger.cooldown_count(config.domain_cooldown_days),
            "sends_last_60s": self.firewall.sends_in_window(),
            "decision_counts": counts,
            "config": config.model_dump(mode="json"),
            "config_error": self.config_manager.last_error,
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "timestamp": utc_now().isoformat(),
            "workers": self.workers(),
            "inboxes": self.inboxes(),
            "waterfall": self.enricher.stats(),
            "decisions": self.ledger.recent_decisions(20),
        }

    def _known_worker(self, name: str) -> str:
        if name not in {w.name for w in self.supervisor.workers}:
            raise HTTPException(404, f"unknown worker '{name}'")
        return name

    def pause(self, worker: str | None) -> None:
        if worker is None:
            self.config_manager.update(global_pause=True)
        else:
            path = pause_file(self.runtime_dir, self._known_worker(worker))
            path.write_text("paused via API\n", encoding="utf-8")

    def resume(self, worker: str | None, repair_inbox_id: str | None) -> None:
        if repair_inbox_id is not None:
            if not self.ledger.update_inbox(
                repair_inbox_id, spf_ok=True, dkim_ok=True, dmarc_ok=True
            ):
                raise HTTPException(404, f"unknown inbox '{repair_inbox_id}'")
        if worker is not None:
            pause_file(self.runtime_dir, self._known_worker(worker)).unlink(missing_ok=True)
        elif repair_inbox_id is None:
            self.config_manager.update(global_pause=False)
            for item in self.supervisor.workers:
                pause_file(self.runtime_dir, item.name).unlink(missing_ok=True)
        self.ledger.refresh_inbox_health(self.config_manager.get())

    # ------------------------------------------------------- milestone 2

    def ingest_reply(self, request: ReplyIngestRequest) -> dict[str, Any]:
        try:
            detail = self.copilot.ingest(
                request.from_email,
                request.body,
                from_name=request.from_name,
                subject=request.subject,
                event_id=request.event_id,
                process=request.process,
            )
        except InvalidReplyError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**detail, "ai_mode": self.router.mode}

    def get_reply(self, reply_id: str) -> dict[str, Any]:
        try:
            return self.copilot.detail(reply_id)
        except ReplyNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    def approve_reply(self, reply_id: str, request: ApproveRequest | None) -> dict[str, Any]:
        request = request or ApproveRequest()
        try:
            return self.copilot.approve(
                reply_id, request.option, request.edited_body, request.decided_by
            )
        except ReplyNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ApprovalStateError as exc:
            raise HTTPException(409, str(exc)) from exc
        except InvalidReplyError as exc:
            raise HTTPException(422, str(exc)) from exc

    def reject_reply(self, reply_id: str, request: RejectRequest | None) -> dict[str, Any]:
        request = request or RejectRequest()
        try:
            return self.copilot.reject(reply_id, request.reason, request.decided_by)
        except ReplyNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ApprovalStateError as exc:
            raise HTTPException(409, str(exc)) from exc

    def inject(self, request: InjectEventRequest) -> dict[str, Any]:
        data = request.model_dump(exclude={"run_waterfall"})
        try:
            event = BuyingSignalEvent(source_worker="api_inject", **data)
        except ValidationError as exc:
            raise HTTPException(
                422, exc.errors(include_url=False, include_context=False, include_input=False)
            ) from exc
        if request.run_waterfall:
            event = self.enricher.enrich(event)
        elif (
            event.contact_email is None
            and event.enrichment_source is not EnrichmentSource.UNVERIFIED
        ):
            event.contact_email = pattern_email(event.contact_name, event.domain)
        verdict = self.supervisor.dispatcher.route(event)
        return {
            "event": event.model_dump(mode="json"),
            "verdict": verdict.model_dump(mode="json"),
        }


def create_app(
    db_path: str | os.PathLike[str] | None = None,
    config_path: str | os.PathLike[str] | None = None,
    runtime_dir: str | os.PathLike[str] | None = None,
    start_workers: bool = True,
    telemetry_interval: float = 1.0,
    ai_router: AIRouter | None = None,
    enable_chatops: bool | None = None,
) -> FastAPI:
    """Application factory. Nothing touches disk until startup."""
    root = Path(runtime_dir or os.environ.get("RELAYGUARD_HOME") or ".")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = Engine(
            Path(db_path or root / DEFAULT_DB_NAME),
            Path(config_path or root / CONFIG_NAME),
            root,
            ai_router=ai_router,
        )
        app.state.engine = engine
        if start_workers:
            engine.supervisor.start()
        if start_workers if enable_chatops is None else enable_chatops:
            engine.start_chatops()
        try:
            yield
        finally:
            await run_in_threadpool(engine.stop_chatops)
            await run_in_threadpool(engine.supervisor.stop)
            engine.ledger.close()

    app = FastAPI(
        title="RelayGuard Engine",
        description="Signal-to-meeting and outbound infrastructure engine (synthetic data).",
        version=__version__,
        lifespan=lifespan,
    )

    def engine_of(request: Request) -> Engine:
        return request.app.state.engine

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def mission_control() -> HTMLResponse:
        """Serve the single-file Mission Control dashboard (no build step)."""
        try:
            page = INDEX_FILE.read_text(encoding="utf-8")
        except OSError as exc:
            raise HTTPException(500, "Mission Control UI is missing from this install") from exc
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        return engine_of(request).health()

    @app.get("/api/v1/workers")
    def workers(request: Request) -> list[dict[str, Any]]:
        return engine_of(request).workers()

    @app.get("/api/v1/inboxes")
    def inboxes(request: Request) -> list[dict[str, Any]]:
        return engine_of(request).inboxes()

    @app.get("/api/v1/waterfall/stats")
    def waterfall_stats(request: Request) -> dict[str, float | int]:
        return engine_of(request).enricher.stats()

    @app.get("/api/v1/guardrails/status")
    def guardrails(request: Request) -> dict[str, Any]:
        return engine_of(request).guardrails()

    @app.get("/api/v1/audit")
    def audit(
        request: Request, limit: int = Query(default=50, ge=1, le=500)
    ) -> list[dict[str, Any]]:
        return engine_of(request).ledger.recent_decisions(limit)

    @app.post("/api/v1/control/pause")
    def pause(request: Request, body: ControlRequest | None = None) -> dict[str, Any]:
        engine = engine_of(request)
        engine.pause(body.worker if body else None)
        return engine.guardrails()

    @app.post("/api/v1/control/resume")
    def resume(request: Request, body: ControlRequest | None = None) -> dict[str, Any]:
        engine = engine_of(request)
        engine.resume(
            body.worker if body else None, body.repair_inbox_id if body else None
        )
        return engine.guardrails()

    @app.post("/api/v1/control/break-dns/{inbox_id}")
    def break_dns(
        request: Request, inbox_id: str, record: str = Query(default="dmarc")
    ) -> dict[str, Any]:
        engine = engine_of(request)
        if record not in DNS_RECORDS:
            raise HTTPException(422, f"record must be one of {list(DNS_RECORDS)}")
        if not engine.ledger.update_inbox(inbox_id, **{f"{record}_ok": False}):
            raise HTTPException(404, f"unknown inbox '{inbox_id}'")
        return {"broken_record": record, "inboxes": engine.inboxes()}

    @app.post("/api/v1/events/inject")
    def inject(request: Request, body: InjectEventRequest) -> dict[str, Any]:
        return engine_of(request).inject(body)

    # ------------------------------------------------------- milestone 2

    @app.post("/api/v1/replies/ingest")
    def ingest_reply(request: Request, body: ReplyIngestRequest) -> dict[str, Any]:
        return engine_of(request).ingest_reply(body)

    @app.get("/api/v1/replies/pending")
    def pending_replies(
        request: Request, limit: int = Query(default=50, ge=1, le=500)
    ) -> list[dict[str, Any]]:
        return engine_of(request).copilot.pending(limit)

    @app.get("/api/v1/replies")
    def list_replies(
        request: Request, limit: int = Query(default=50, ge=1, le=500)
    ) -> list[dict[str, Any]]:
        return engine_of(request).ledger.list_replies(limit)

    @app.get("/api/v1/replies/{reply_id}")
    def get_reply(request: Request, reply_id: str) -> dict[str, Any]:
        return engine_of(request).get_reply(reply_id)

    @app.post("/api/v1/replies/{reply_id}/approve")
    def approve_reply(
        request: Request, reply_id: str, body: ApproveRequest | None = None
    ) -> dict[str, Any]:
        return engine_of(request).approve_reply(reply_id, body)

    @app.post("/api/v1/replies/{reply_id}/reject")
    def reject_reply(
        request: Request, reply_id: str, body: RejectRequest | None = None
    ) -> dict[str, Any]:
        return engine_of(request).reject_reply(reply_id, body)

    @app.post("/api/v1/council/run")
    def run_council(request: Request, body: CouncilRunRequest | None = None) -> dict[str, Any]:
        engine = engine_of(request)
        return engine.council.run(trigger="api", dry_run=bool(body and body.dry_run))

    @app.get("/api/v1/council/weights")
    def council_weights(request: Request) -> dict[str, Any]:
        return engine_of(request).council.status()

    @app.websocket("/ws/telemetry")
    async def telemetry(websocket: WebSocket) -> None:
        await websocket.accept()
        engine: Engine = websocket.app.state.engine
        receiver = asyncio.create_task(websocket.receive())
        try:
            while True:
                await websocket.send_json(await run_in_threadpool(engine.telemetry))
                done, _ = await asyncio.wait({receiver}, timeout=telemetry_interval)
                if done:
                    if receiver.result()["type"] == "websocket.disconnect":
                        break
                    receiver = asyncio.create_task(websocket.receive())
        except (WebSocketDisconnect, RuntimeError):
            pass  # client went away mid-send
        finally:
            receiver.cancel()

    return app

