"""Multi-worker GTM swarm and self-healing supervisor."""

from __future__ import annotations

import logging
import os
import queue
import random
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from relayguard.ai_council import AICouncil
from relayguard.compliance_guard import ComplianceFirewall, pause_file
from relayguard.models import (
    BuyingSignalEvent,
    ComplianceVerdict,
    InboxStatus,
    SmtpStatus,
    TriggerType,
    WorkerHeartbeat,
    WorkerStatus,
    utc_now,
)
from relayguard.reply_copilot import ReplyCopilot, ReplySimulator
from relayguard.storage import ConfigManager, Ledger
from relayguard.waterfall import WaterfallEnricher

log = logging.getLogger("relayguard.workers")

QUEUE_SIZE = 200
HEARTBEAT_INTERVAL_SEC = 1.0
STALE_HEARTBEAT_SEC = 10.0
REQUEUE_INTERVAL_SEC = 30.0
DEFAULT_COUNCIL_INTERVAL_SEC = 300.0
SIMULATED_REPLY_PROBABILITY = 0.15


class BaseWorker(ABC):
    """A supervised thread with exception isolation and exponential backoff."""

    name: str = "worker"
    honours_global_pause: bool = True

    def __init__(
        self,
        ledger: Ledger,
        config_manager: ConfigManager,
        runtime_dir: str | Path = ".",
        stop_event: threading.Event | None = None,
        interval: float = 1.0,
        backoff_base: float = 1.0,
        backoff_cap: float = 16.0,
    ) -> None:
        self.ledger = ledger
        self.config_manager = config_manager
        self.runtime_dir = Path(runtime_dir)
        self.stop_event = stop_event or threading.Event()
        self.interval = interval
        self.backoff_base = backoff_base
        self.backoff_cap = backoff_cap
        self.processed_count = 0
        self.error_count = 0
        self.consecutive_errors = 0
        self.restart_count = 0
        self.status = WorkerStatus.STOPPED
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._last_beat = utc_now()
        self._last_beat_mono = time.monotonic()
        self._last_persist = 0.0

    @abstractmethod
    def tick(self) -> bool:
        """Do one unit of work. Return ``True`` if something was processed."""

    def backoff_delay(self, failures: int) -> float:
        """1s, 2s, 4s, 8s, 16s, 16s ..."""
        return min(self.backoff_cap, self.backoff_base * 2 ** min(failures - 1, 30))

    def is_paused(self) -> bool:
        if pause_file(self.runtime_dir, self.name).exists():
            return True
        return self.honours_global_pause and self.config_manager.get().global_pause

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def seconds_since_heartbeat(self) -> float:
        return time.monotonic() - self._last_beat_mono

    def start(self) -> None:
        if self.is_alive():
            return
        self._started_at = time.monotonic()
        self.status = WorkerStatus.RUNNING
        self.beat(force=True)
        self._thread = threading.Thread(
            target=self.run, name=f"relayguard-{self.name}", daemon=True
        )
        self._thread.start()

    def join(self, timeout: float = 5.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def heartbeat(self) -> WorkerHeartbeat:
        uptime = 0.0 if self._started_at is None else time.monotonic() - self._started_at
        return WorkerHeartbeat(
            worker_name=self.name,
            status=self.status,
            pid=os.getpid(),
            uptime_sec=round(uptime, 3),
            processed_count=self.processed_count,
            error_count=self.error_count,
            last_heartbeat_utc=self._last_beat,
        )

    def beat(self, force: bool = False) -> None:
        self._last_beat = utc_now()
        self._last_beat_mono = now = time.monotonic()
        if force or now - self._last_persist >= HEARTBEAT_INTERVAL_SEC:
            self._last_persist = now
            try:
                self.ledger.record_heartbeat(self.heartbeat())
            except Exception:  # health logging must never kill a worker
                log.exception("%s: heartbeat write failed", self.name)

    def run_once(self) -> float:
        """Run one supervised iteration and return how long to wait next."""
        try:
            if self.is_paused():
                self.status = WorkerStatus.PAUSED
                self.beat()
                return min(self.interval, 0.5)
            did_work = self.tick()
        except Exception:
            self.error_count += 1
            self.consecutive_errors += 1
            self.status = WorkerStatus.DEGRADED
            delay = self.backoff_delay(self.consecutive_errors)
            log.exception("%s crashed; retrying in %.2fs", self.name, delay)
            self.beat(force=True)
            return delay
        self.consecutive_errors = 0
        self.status = WorkerStatus.RUNNING
        if did_work:
            self.processed_count += 1
        self.beat()
        return self.interval

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                delay = self.run_once()
                # Sleep in slices so long backoffs still report a heartbeat.
                deadline = time.monotonic() + delay
                while (remaining := deadline - time.monotonic()) > 0:
                    if self.stop_event.wait(min(remaining, 1.0)):
                        return
                    self.beat()
        finally:
            self.status = WorkerStatus.STOPPED
            self.beat(force=True)


class QueueWorker(BaseWorker):
    """A worker fed by a queue. Failed items are retried before being dropped."""

    max_attempts = 3

    def __init__(self, inbound: queue.Queue[BuyingSignalEvent], **kwargs: Any) -> None:
        kwargs.setdefault("interval", 0.05)
        super().__init__(**kwargs)
        self.inbound = inbound
        self.dropped_count = 0
        self._retry: BuyingSignalEvent | None = None
        self._attempts = 0

    @abstractmethod
    def process(self, event: BuyingSignalEvent) -> None:
        """Handle one event."""

    def tick(self) -> bool:
        event = self._retry
        if event is None:
            try:
                event = self.inbound.get(timeout=0.1)
            except queue.Empty:
                return False
        try:
            self.process(event)
        except Exception:
            self._attempts += 1
            if self._attempts < self.max_attempts:
                self._retry = event
            else:
                self._retry, self._attempts = None, 0
                self.dropped_count += 1
            raise
        self._retry, self._attempts = None, 0
        return True

    def offer(self, target: queue.Queue[BuyingSignalEvent], event: BuyingSignalEvent) -> bool:
        """Put with back-pressure that still honours shutdown."""
        while not self.stop_event.is_set():
            try:
                target.put(event, timeout=0.2)
                return True
            except queue.Full:
                self.beat()
        return False


FIRST_NAMES = (
    "Avery", "Blake", "Casey", "Devon", "Emery", "Harper", "Jordan", "Kai",
    "Logan", "Morgan", "Parker", "Quinn", "Reese", "Rowan", "Sage", "Taylor",
)
LAST_NAMES = (
    "Abbott", "Brooks", "Carver", "Dalton", "Ellis", "Foster", "Greer", "Hayes",
    "Iverson", "Keller", "Lowry", "Mercer", "Nolan", "Price", "Sutton", "Vance",
)
COMPANY_HEADS = (
    "Northwind", "Lumen", "Quartz", "Harbor", "Cinder", "Vector", "Juniper",
    "Atlas", "Beacon", "Copper", "Drift", "Ember", "Fathom", "Granite", "Helix",
    "Ionic", "Keystone", "Lattice", "Meridian", "Nimbus", "Orchard", "Pinnacle",
    "Ridge", "Summit", "Tidal", "Umber", "Vantage", "Willow", "Yonder", "Zephyr",
)
COMPANY_TAILS = (
    "Analytics", "Cloud", "Labs", "Systems", "Works", "Data", "Logic", "Flow",
    "Stack", "Metrics", "Ops", "Signal", "Forge", "Grid", "Pilot", "Loop",
    "Base", "Scale", "Path", "Hub",
)
ROLES = (
    "VP of Sales", "Head of Growth", "CTO", "Founder", "Director of RevOps",
    "GTM Engineer", "Chief Marketing Officer",
)
TRIGGERS: dict[TriggerType, tuple[str, tuple[str, ...]]] = {
    TriggerType.JOB_POSTING: (
        "hiring-surge",
        ("Opened 4 SDR roles this week", "Posted a first RevOps lead role"),
    ),
    TriggerType.TECH_STACK_CHANGE: (
        "stack-migration",
        ("Added a new CRM to the website stack", "Swapped marketing automation tools"),
    ),
    TriggerType.LEADERSHIP_HIRE: (
        "new-leader",
        ("Appointed a new CRO", "Hired a VP of Marketing"),
    ),
    TriggerType.FUNDING_ROUND: (
        "post-raise",
        ("Announced a $12M Series A", "Closed a $30M Series B"),
    ),
}
TRIGGER_WEIGHT = {
    TriggerType.FUNDING_ROUND: 14.0,
    TriggerType.LEADERSHIP_HIRE: 11.0,
    TriggerType.JOB_POSTING: 7.0,
    TriggerType.TECH_STACK_CHANGE: 5.0,
}


def compute_intent_score(
    trigger: TriggerType, signal_age_hours: float, fit: float
) -> float:
    """Blend account fit (0-100), trigger strength and recency decay."""
    decay = min(signal_age_hours / 72.0, 1.0) * 20.0
    score = 0.8 * fit + TRIGGER_WEIGHT.get(trigger, 0.0) + 10.0 - decay
    return round(max(0.0, min(100.0, score)), 1)


class SignalGenerator:
    """Synthetic buying events. Domains use the reserved ``.example`` TLD."""

    def __init__(
        self,
        seed: int | None = None,
        angle_weight: Callable[[str], float] | None = None,
    ) -> None:
        self.rng = random.Random(seed)
        # Optional closed loop: the AI Council's weights bias which angle is generated.
        self.angle_weight = angle_weight

    def _pick_trigger(self) -> TriggerType:
        triggers = list(TRIGGERS)
        if self.angle_weight is None:
            return self.rng.choice(triggers)
        weights = [max(0.0, float(self.angle_weight(TRIGGERS[t][0]))) for t in triggers]
        if not any(weights):
            return self.rng.choice(triggers)
        return self.rng.choices(triggers, weights=weights)[0]

    def next_event(self) -> BuyingSignalEvent:
        rng = self.rng
        head, tail = rng.choice(COMPANY_HEADS), rng.choice(COMPANY_TAILS)
        trigger = self._pick_trigger()
        angle, details = TRIGGERS[trigger]
        age = round(min(rng.expovariate(1 / 18.0), 96.0), 1)
        return BuyingSignalEvent(
            source_worker="signal_radar",
            company_name=f"{head} {tail}",
            domain=f"{head}-{tail}.example".lower(),
            contact_name=f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}",
            role_title=rng.choice(ROLES),
            trigger_type=trigger,
            trigger_detail=rng.choice(details),
            signal_age_hours=age,
            intent_score=compute_intent_score(trigger, age, rng.uniform(55, 100)),
            angle_tag=angle,
        )


class SignalRadarWorker(BaseWorker):
    name = "signal_radar"

    def __init__(
        self,
        outbound: queue.Queue[BuyingSignalEvent],
        generator: SignalGenerator | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("interval", 1.5)
        super().__init__(**kwargs)
        self.outbound = outbound
        self.generator = generator or SignalGenerator()

    def tick(self) -> bool:
        try:
            self.outbound.put_nowait(self.generator.next_event())
        except queue.Full:
            return False
        return True


class WaterfallEnricherWorker(QueueWorker):
    name = "waterfall_enricher"

    def __init__(
        self,
        inbound: queue.Queue[BuyingSignalEvent],
        outbound: queue.Queue[BuyingSignalEvent],
        enricher: WaterfallEnricher,
        **kwargs: Any,
    ) -> None:
        super().__init__(inbound, **kwargs)
        self.outbound = outbound
        self.enricher = enricher

    def process(self, event: BuyingSignalEvent) -> None:
        # Unverified leads are forwarded too, so their rejection is audited.
        self.offer(self.outbound, self.enricher.enrich(event))


class DispatchRouterWorker(QueueWorker):
    name = "dispatch_router"

    def __init__(
        self,
        inbound: queue.Queue[BuyingSignalEvent],
        firewall: ComplianceFirewall,
        rng: random.Random | None = None,
        bounce_probability: float = 0.008,
        catch_all_bounce_probability: float = 0.08,
        complaint_probability: float = 0.0005,
        **kwargs: Any,
    ) -> None:
        super().__init__(inbound, **kwargs)
        self.firewall = firewall
        self.rng = rng or random.Random()
        self.bounce_probability = bounce_probability
        self.catch_all_bounce_probability = catch_all_bounce_probability
        self.complaint_probability = complaint_probability

    def route(self, event: BuyingSignalEvent) -> ComplianceVerdict:
        verdict = self.firewall.dispatch(event, self.name)
        if verdict.approved and verdict.assigned_inbox:
            bounce_odds = (
                self.catch_all_bounce_probability
                if event.smtp_status is SmtpStatus.CATCH_ALL
                else self.bounce_probability
            )
            bounced = self.rng.random() < bounce_odds
            complained = self.rng.random() < self.complaint_probability
            self.ledger.record_delivery_outcome(
                verdict.assigned_inbox, bounced=bounced, complained=complained
            )
            self.ledger.mark_outreach_outcome(event.id, bounced, complained)
            self.ledger.refresh_inbox_health(self.config_manager.get())
        return verdict

    def process(self, event: BuyingSignalEvent) -> None:
        self.route(event)


class DnsReputationWatchdogWorker(BaseWorker):
    """Audits inbox DNS/reputation and worker liveness.

    It keeps running during a global pause because it only makes things safer.
    """

    name = "dns_watchdog"
    honours_global_pause = False

    def __init__(self, supervisor: WorkerSupervisor | None = None, **kwargs: Any) -> None:
        kwargs.setdefault("interval", 2.0)
        super().__init__(**kwargs)
        self.supervisor = supervisor
        self.isolated: set[str] = set()
        self.stale_workers: list[str] = []

    def tick(self) -> bool:
        nodes = self.ledger.refresh_inbox_health(self.config_manager.get())
        isolated = {
            n.inbox_id
            for n in nodes
            if n.status in (InboxStatus.ISOLATED_DNS, InboxStatus.TRIPPED_REPUTATION)
        }
        for inbox_id in sorted(isolated - self.isolated):
            log.warning("watchdog isolated inbox %s", inbox_id)
        for inbox_id in sorted(self.isolated - isolated):
            log.info("watchdog restored inbox %s", inbox_id)
        self.isolated = isolated
        if self.supervisor is not None:
            self.supervisor.ensure_alive()
            self.stale_workers = [
                w.name
                for w in self.supervisor.workers
                if w.seconds_since_heartbeat() > STALE_HEARTBEAT_SEC
            ]
        return True


class ReplyCopilotWorker(BaseWorker):
    """Classifies stored replies and applies their side effects.

    Replies normally arrive through ``POST /api/v1/replies/ingest`` and are
    processed inline; this worker is the safety net that picks up anything left
    ``RECEIVED`` and recovers replies whose processor died mid-flight. It keeps
    running during a global pause because opt-outs must still be honoured.
    """

    name = "reply_copilot"
    honours_global_pause = False

    def __init__(
        self,
        copilot: ReplyCopilot,
        simulator: ReplySimulator | None = None,
        simulate_probability: float = 0.0,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("interval", 0.5)
        super().__init__(**kwargs)
        self.copilot = copilot
        self.simulator = simulator
        self.simulate_probability = simulate_probability
        self._last_requeue = 0.0

    def tick(self) -> bool:
        now = time.monotonic()
        if now - self._last_requeue >= REQUEUE_INTERVAL_SEC:
            self._last_requeue = now
            self.copilot.ledger.requeue_stale_replies()
        reply_id = self.copilot.ledger.next_received_reply_id()
        if reply_id is not None:
            self.copilot.process_reply(reply_id)
            return True
        return self._simulate_reply()

    def _simulate_reply(self) -> bool:
        """Demo mode: a prospect occasionally answers one of our synthetic sends."""
        if self.simulator is None or self.simulate_probability <= 0:
            return False
        if self.simulator.rng.random() >= self.simulate_probability:
            return False
        candidates = self.copilot.ledger.unreplied_outreach(5)
        if not candidates:
            return False
        pick = self.simulator.rng.choice(candidates)
        self.copilot.ingest(process=False, **self.simulator.next_reply(pick))
        return True


class CouncilWorker(BaseWorker):
    """Runs the AI Council on a schedule when new campaign data exists."""

    name = "ai_council"

    def __init__(
        self,
        council: AICouncil,
        run_interval_sec: float = DEFAULT_COUNCIL_INTERVAL_SEC,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("interval", 5.0)
        super().__init__(**kwargs)
        self.council = council
        self.run_interval_sec = run_interval_sec
        self._last_run = time.monotonic()

    def tick(self) -> bool:
        if time.monotonic() - self._last_run < self.run_interval_sec:
            return False
        self._last_run = time.monotonic()
        return self.council.run(trigger="scheduled", force=False)["status"] != "SKIPPED"


class WorkerSupervisor:
    """Owns the queues and the workers: the four Milestone 1 workers, plus the
    reply co-pilot and AI council workers when those services are supplied."""

    def __init__(
        self,
        ledger: Ledger,
        config_manager: ConfigManager,
        firewall: ComplianceFirewall,
        enricher: WaterfallEnricher,
        runtime_dir: str | Path = ".",
        copilot: ReplyCopilot | None = None,
        council: AICouncil | None = None,
        simulate_replies: bool = False,
        council_interval_sec: float = DEFAULT_COUNCIL_INTERVAL_SEC,
    ) -> None:
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self.running = False
        self.enrichment_queue: queue.Queue[BuyingSignalEvent] = queue.Queue(QUEUE_SIZE)
        self.dispatch_queue: queue.Queue[BuyingSignalEvent] = queue.Queue(QUEUE_SIZE)
        common: dict[str, Any] = {
            "ledger": ledger,
            "config_manager": config_manager,
            "runtime_dir": runtime_dir,
            "stop_event": self.stop_event,
        }
        self.radar = SignalRadarWorker(self.enrichment_queue, **common)
        self.enricher_worker = WaterfallEnricherWorker(
            self.enrichment_queue, self.dispatch_queue, enricher, **common
        )
        self.dispatcher = DispatchRouterWorker(self.dispatch_queue, firewall, **common)
        self.watchdog = DnsReputationWatchdogWorker(self, **common)
        self.workers: list[BaseWorker] = [
            self.radar, self.enricher_worker, self.dispatcher, self.watchdog,
        ]
        self.copilot_worker: ReplyCopilotWorker | None = None
        self.council_worker: CouncilWorker | None = None
        if copilot is not None:
            self.copilot_worker = ReplyCopilotWorker(
                copilot,
                simulator=ReplySimulator() if simulate_replies else None,
                simulate_probability=SIMULATED_REPLY_PROBABILITY if simulate_replies else 0.0,
                **common,
            )
            self.workers.append(self.copilot_worker)
        if council is not None:
            self.council_worker = CouncilWorker(
                council, run_interval_sec=council_interval_sec, **common
            )
            self.radar.generator.angle_weight = council.weights.get_weight
            self.workers.append(self.council_worker)

    def start(self) -> None:
        with self._lock:
            self.stop_event.clear()
            self.running = True
            for worker in self.workers:
                worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            self.running = False
            self.stop_event.set()
        deadline = time.monotonic() + timeout
        for worker in self.workers:
            worker.join(max(0.0, deadline - time.monotonic()))

    def ensure_alive(self) -> list[str]:
        """Restart any worker whose thread has died. Returns their names."""
        restarted: list[str] = []
        with self._lock:
            if not self.running or self.stop_event.is_set():
                return restarted
            for worker in self.workers:
                if not worker.is_alive():
                    worker.restart_count += 1
                    worker.start()
                    restarted.append(worker.name)
        return restarted

    def heartbeats(self) -> list[WorkerHeartbeat]:
        return [worker.heartbeat() for worker in self.workers]

    def active_count(self) -> int:
        return sum(worker.is_alive() for worker in self.workers)
