"""Deterministic deliverability, DNS and legal firewall.

``evaluate_rules`` is a pure function of an event and a snapshot of the world.
``ComplianceFirewall`` gathers that snapshot and makes check-and-reserve atomic.

Gate order (the first failure decides ``reason_code``):
pause -> signal age -> intent -> verification -> DNC -> role trap -> cooldown
-> inbox pool -> velocity.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from relayguard.models import (
    BuyingSignalEvent,
    ComplianceVerdict,
    EnrichmentSource,
    InboxNode,
    InboxStatus,
    ReasonCode,
    SmtpStatus,
    SystemConfig,
    normalize_domain,
)
from relayguard.storage import ConfigManager, Ledger, compute_inbox_health

VELOCITY_WINDOW_SEC = 60.0
DISPATCH_WORKER = "dispatch_router"


def pause_file(runtime_dir: Path, worker_name: str) -> Path:
    return runtime_dir / f"PAUSE_{worker_name.upper()}.txt"


def is_role_address(email: str, prefixes: Sequence[str]) -> bool:
    """Match ``info@``, ``info+x@``, ``sales-team@``, ``no-reply@`` and similar,
    without catching names such as ``infante@``."""
    local = email.split("@", 1)[0].lower()
    collapsed = re.sub(r"[._-]", "", local)
    return any(
        collapsed == prefix or re.match(rf"{re.escape(prefix)}([._+\-]|\d)", local)
        for prefix in prefixes
    )


def is_dnc_domain(domain: str, dnc_domains: Sequence[str]) -> bool:
    domain = normalize_domain(domain)
    return any(domain == d or domain.endswith("." + d) for d in dnc_domains)


def lead_domains(event: BuyingSignalEvent) -> set[str]:
    domains = {event.domain}
    if event.contact_email:
        domains.add(normalize_domain(event.contact_email.split("@", 1)[1]))
    return domains


def eligible_inboxes(
    inboxes: Sequence[InboxNode], config: SystemConfig
) -> list[InboxNode]:
    """Inboxes that may send now, best first. Health is recomputed from the raw
    flags so a failure takes effect before the watchdog's next pass."""
    ranked: list[tuple[float, str, InboxNode]] = []
    for node in inboxes:
        score, status = compute_inbox_health(node, config)
        if status in (InboxStatus.ISOLATED_DNS, InboxStatus.TRIPPED_REPUTATION):
            continue
        if node.daily_sent >= node.daily_warmup_cap:
            continue
        # Health first, with a utilisation penalty so traffic rotates.
        routing_score = score - 20.0 * node.daily_sent / node.daily_warmup_cap
        ranked.append((-routing_score, node.inbox_id, node))
    return [node for _, _, node in sorted(ranked, key=lambda item: item[:2])]


@dataclass(frozen=True)
class FirewallSnapshot:
    config: SystemConfig
    inboxes: Sequence[InboxNode]
    domain_in_cooldown: bool = False
    worker_paused: bool = False
    sends_in_window: int = 0


def active_breakers(snapshot: FirewallSnapshot) -> list[str]:
    config = snapshot.config
    breakers: list[str] = []
    if config.global_pause:
        breakers.append("GLOBAL_PAUSE")
    if snapshot.worker_paused:
        breakers.append("WORKER_PAUSE_FILE")
    for node in snapshot.inboxes:
        _, status = compute_inbox_health(node, config)
        if status is InboxStatus.ISOLATED_DNS:
            breakers.append(f"DNS_ISOLATED:{node.inbox_id}")
        elif status is InboxStatus.TRIPPED_REPUTATION:
            breakers.append(f"REPUTATION_TRIPPED:{node.inbox_id}")
    if not eligible_inboxes(snapshot.inboxes, config):
        breakers.append("INBOX_POOL_EXHAUSTED")
    if snapshot.sends_in_window >= config.max_sends_per_min:
        breakers.append("VELOCITY_LIMIT")
    return breakers


def evaluate_rules(
    event: BuyingSignalEvent, snapshot: FirewallSnapshot
) -> ComplianceVerdict:
    """Pure rule engine: same inputs, same verdict, no I/O."""
    config = snapshot.config
    breakers = active_breakers(snapshot)

    def block(reason: ReasonCode) -> ComplianceVerdict:
        return ComplianceVerdict(
            approved=False, reason_code=reason.value, active_breakers=breakers
        )

    if config.global_pause:
        return block(ReasonCode.GLOBAL_PAUSE_ACTIVE)
    if snapshot.worker_paused:
        return block(ReasonCode.WORKER_PAUSED)
    if event.signal_age_hours > config.max_signal_age_hours:
        return block(ReasonCode.STALE_SIGNAL_EXPIRED)
    if event.intent_score < config.min_intent_score:
        return block(ReasonCode.LOW_INTENT_SCORE)
    if (
        not event.contact_email
        or event.enrichment_source is EnrichmentSource.UNVERIFIED
        or event.smtp_status is SmtpStatus.INVALID
    ):
        return block(ReasonCode.ENRICHMENT_UNVERIFIED)
    if event.smtp_status is SmtpStatus.CATCH_ALL and not config.allow_catch_all:
        return block(ReasonCode.CATCH_ALL_BLOCKED)
    if any(is_dnc_domain(d, config.dnc_domains) for d in lead_domains(event)):
        return block(ReasonCode.DNC_DOMAIN_BLOCKED)
    if is_role_address(event.contact_email, config.blocked_role_prefixes):
        return block(ReasonCode.ROLE_TRAP_BLOCKED)
    if snapshot.domain_in_cooldown:
        return block(ReasonCode.DOMAIN_COOLDOWN_ACTIVE)
    candidates = eligible_inboxes(snapshot.inboxes, config)
    if not candidates:
        return block(ReasonCode.INBOX_POOL_EXHAUSTED)
    if snapshot.sends_in_window >= config.max_sends_per_min:
        return block(ReasonCode.VELOCITY_LIMIT_EXCEEDED)
    return ComplianceVerdict(
        approved=True,
        reason_code=ReasonCode.APPROVED.value,
        assigned_inbox=candidates[0].inbox_id,
        active_breakers=breakers,
    )


class ComplianceFirewall:
    def __init__(
        self,
        ledger: Ledger,
        config_manager: ConfigManager,
        runtime_dir: str | Path = ".",
    ) -> None:
        self.ledger = ledger
        self.config_manager = config_manager
        self.runtime_dir = Path(runtime_dir)
        self._lock = threading.RLock()
        # Rebuild the velocity window so a restart cannot bypass the limiter.
        self._window: deque[float] = deque(
            ledger.approved_timestamps_since(ledger.clock() - VELOCITY_WINDOW_SEC)
        )

    def sends_in_window(self) -> int:
        with self._lock:
            cutoff = self.ledger.clock() - VELOCITY_WINDOW_SEC
            while self._window and self._window[0] <= cutoff:
                self._window.popleft()
            return len(self._window)

    def snapshot(
        self,
        event: BuyingSignalEvent | None = None,
        worker_name: str = DISPATCH_WORKER,
    ) -> FirewallSnapshot:
        config = self.config_manager.get()
        in_cooldown = event is not None and any(
            self.ledger.is_domain_in_cooldown(domain, config.domain_cooldown_days)
            for domain in lead_domains(event)
        )
        return FirewallSnapshot(
            config=config,
            inboxes=self.ledger.list_inboxes(),
            domain_in_cooldown=in_cooldown,
            worker_paused=pause_file(self.runtime_dir, worker_name).exists(),
            sends_in_window=self.sends_in_window(),
        )

    def evaluate(
        self, event: BuyingSignalEvent, worker_name: str = DISPATCH_WORKER
    ) -> ComplianceVerdict:
        """Read-only check: nothing is reserved or logged."""
        started = time.perf_counter()
        with self._lock:
            verdict = evaluate_rules(event, self.snapshot(event, worker_name))
        verdict.checked_in_ms = (time.perf_counter() - started) * 1000
        return verdict

    def dispatch(
        self, event: BuyingSignalEvent, worker_name: str = DISPATCH_WORKER
    ) -> ComplianceVerdict:
        """Evaluate, audit and reserve capacity as one atomic step."""
        with self._lock:
            verdict = self.evaluate(event, worker_name)
            self.ledger.record_decision(event, verdict)
            if verdict.approved:
                self._window.append(self.ledger.clock())
        return verdict
