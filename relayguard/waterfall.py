"""Three-tier waterfall enrichment with a simulated SMTP verifier.

No network calls are made. Every provider answer is derived from a SHA-256 hash
of the lead, so the same input always produces the same output.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from typing import Protocol

from relayguard.models import BuyingSignalEvent, EnrichmentSource, SmtpStatus

log = logging.getLogger("relayguard.waterfall")


@dataclass(frozen=True)
class ProviderResult:
    email: str
    status: SmtpStatus


class EnrichmentProvider(Protocol):
    def lookup(self, contact_name: str, domain: str) -> ProviderResult | None:
        """Return a result, or ``None`` when the provider has no record."""


def _bucket(*parts: str) -> int:
    """Stable 0-99 bucket (unlike ``hash()``, identical across processes)."""
    digest = hashlib.sha256("|".join(parts).lower().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 100


def _name_tokens(contact_name: str) -> list[str]:
    ascii_name = (
        unicodedata.normalize("NFKD", contact_name)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    return [t for t in (re.sub(r"[^a-z0-9]", "", p) for p in ascii_name.split()) if t]


def pattern_email(contact_name: str, domain: str) -> str | None:
    """Deterministic ``first@domain.com`` pattern."""
    tokens = _name_tokens(contact_name)
    return f"{tokens[0]}@{domain.lower()}" if tokens else None


class SimulatedDatabaseProvider:
    """A B2B contact database with configurable hit and catch-all rates."""

    def __init__(self, name: str, valid_pct: int, catch_all_pct: int) -> None:
        self.name = name
        self.valid_pct = valid_pct
        self.catch_all_pct = catch_all_pct

    def lookup(self, contact_name: str, domain: str) -> ProviderResult | None:
        tokens = _name_tokens(contact_name)
        if not tokens:
            return None
        bucket = _bucket(self.name, contact_name, domain)
        email = f"{'.'.join(tokens)}@{domain.lower()}"
        if bucket < self.valid_pct:
            return ProviderResult(email, SmtpStatus.VALID)
        if bucket < self.valid_pct + self.catch_all_pct:
            return ProviderResult(email, SmtpStatus.CATCH_ALL)
        return None


class SimulatedSmtpProbe:
    """Stands in for an SMTP RCPT TO handshake plus a random-address probe."""

    def __init__(self, valid_pct: int = 40, catch_all_pct: int = 30) -> None:
        self.valid_pct = valid_pct
        self.catch_all_pct = catch_all_pct

    def probe(self, email: str) -> SmtpStatus:
        domain = email.split("@", 1)[1]
        # Catch-all is a property of the whole domain, so it is decided first.
        if _bucket("catch-all", domain) < self.catch_all_pct:
            return SmtpStatus.CATCH_ALL
        if _bucket("mailbox", email) < self.valid_pct:
            return SmtpStatus.VALID
        return SmtpStatus.INVALID


class SmtpPatternProvider:
    def __init__(self, probe: SimulatedSmtpProbe | None = None) -> None:
        self.probe = probe or SimulatedSmtpProbe()

    def lookup(self, contact_name: str, domain: str) -> ProviderResult | None:
        email = pattern_email(contact_name, domain)
        if email is None:
            return None
        status = self.probe.probe(email)
        if status is SmtpStatus.INVALID:
            return None
        return ProviderResult(email, status)


class WaterfallEnricher:
    """Runs Tier A -> Tier B -> SMTP pattern and tracks per-tier hit rates."""

    def __init__(
        self,
        provider_a: EnrichmentProvider | None = None,
        provider_b: EnrichmentProvider | None = None,
        smtp: EnrichmentProvider | None = None,
    ) -> None:
        self.tiers: tuple[tuple[EnrichmentSource, EnrichmentProvider], ...] = (
            (
                EnrichmentSource.PROVIDER_A,
                provider_a or SimulatedDatabaseProvider("provider_a", 55, 10),
            ),
            (
                EnrichmentSource.PROVIDER_B,
                provider_b or SimulatedDatabaseProvider("provider_b", 50, 10),
            ),
            (EnrichmentSource.SMTP_PATTERN, smtp or SmtpPatternProvider()),
        )
        self._lock = threading.Lock()
        self._counters = {
            "total": 0,
            "tier_a_hits": 0,
            "tier_b_hits": 0,
            "smtp_hits": 0,
            "catch_all_fallbacks": 0,
            "rejected_unverified": 0,
            "provider_errors": 0,
        }

    def _count(self, key: str) -> None:
        with self._lock:
            self._counters[key] += 1

    def enrich(self, event: BuyingSignalEvent) -> BuyingSignalEvent:
        """Return an enriched copy. The first VALID answer wins; otherwise the
        first CATCH_ALL answer is kept so the firewall can judge it."""
        started = time.perf_counter()
        chosen: tuple[EnrichmentSource, ProviderResult] | None = None
        for source, provider in self.tiers:
            try:
                result = provider.lookup(event.contact_name, event.domain)
            except Exception:  # a failing vendor must not stop the cascade
                log.exception("provider %s failed", source.value)
                self._count("provider_errors")
                continue
            if result is None or result.status is SmtpStatus.INVALID:
                continue
            if result.status is SmtpStatus.VALID:
                chosen = (source, result)
                break
            chosen = chosen or (source, result)

        data = event.model_dump()
        if chosen is None:
            data.update(
                contact_email=None,
                enrichment_source=EnrichmentSource.UNVERIFIED,
                smtp_status=SmtpStatus.INVALID,
            )
            outcome = "rejected_unverified"
        else:
            source, result = chosen
            data.update(
                contact_email=result.email,
                enrichment_source=source,
                smtp_status=result.status,
            )
            if result.status is SmtpStatus.CATCH_ALL:
                outcome = "catch_all_fallbacks"
            else:
                outcome = {
                    EnrichmentSource.PROVIDER_A: "tier_a_hits",
                    EnrichmentSource.PROVIDER_B: "tier_b_hits",
                    EnrichmentSource.SMTP_PATTERN: "smtp_hits",
                }[source]
        data["latency_ms"] = (time.perf_counter() - started) * 1000
        with self._lock:
            self._counters["total"] += 1
            self._counters[outcome] += 1
        return BuyingSignalEvent.model_validate(data)

    def stats(self) -> dict[str, float | int]:
        with self._lock:
            snapshot: dict[str, float | int] = dict(self._counters)
        total = snapshot["total"]
        for key in (
            "tier_a_hits", "tier_b_hits", "smtp_hits",
            "catch_all_fallbacks", "rejected_unverified",
        ):
            rate_key = key.removesuffix("_hits") + "_rate_pct"
            snapshot[rate_key] = round(100 * snapshot[key] / total, 2) if total else 0.0
        return snapshot
