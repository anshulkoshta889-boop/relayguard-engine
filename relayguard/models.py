"""Pydantic v2 schemas and enumerations shared by every layer."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_domain(value: str) -> str:
    """Canonical form used for DNC and cooldown comparisons."""
    domain = value.strip().lower().rstrip(".")
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


class TriggerType(str, Enum):
    JOB_POSTING = "JOB_POSTING"
    TECH_STACK_CHANGE = "TECH_STACK_CHANGE"
    LEADERSHIP_HIRE = "LEADERSHIP_HIRE"
    FUNDING_ROUND = "FUNDING_ROUND"
    NONE = "NONE"


class EnrichmentSource(str, Enum):
    PROVIDER_A = "PROVIDER_A"
    PROVIDER_B = "PROVIDER_B"
    SMTP_PATTERN = "SMTP_PATTERN"
    UNVERIFIED = "UNVERIFIED"


class SmtpStatus(str, Enum):
    VALID = "VALID"
    CATCH_ALL = "CATCH_ALL"
    INVALID = "INVALID"


class InboxStatus(str, Enum):
    HEALTHY = "HEALTHY"
    WARMING = "WARMING"
    ISOLATED_DNS = "ISOLATED_DNS"
    TRIPPED_REPUTATION = "TRIPPED_REPUTATION"


class WorkerStatus(str, Enum):
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"


class ReasonCode(str, Enum):
    APPROVED = "APPROVED"
    GLOBAL_PAUSE_ACTIVE = "GLOBAL_PAUSE_ACTIVE"
    WORKER_PAUSED = "WORKER_PAUSED"
    STALE_SIGNAL_EXPIRED = "STALE_SIGNAL_EXPIRED"
    LOW_INTENT_SCORE = "LOW_INTENT_SCORE"
    ENRICHMENT_UNVERIFIED = "ENRICHMENT_UNVERIFIED"
    CATCH_ALL_BLOCKED = "CATCH_ALL_BLOCKED"
    DNC_DOMAIN_BLOCKED = "DNC_DOMAIN_BLOCKED"
    ROLE_TRAP_BLOCKED = "ROLE_TRAP_BLOCKED"
    DOMAIN_COOLDOWN_ACTIVE = "DOMAIN_COOLDOWN_ACTIVE"
    INBOX_POOL_EXHAUSTED = "INBOX_POOL_EXHAUSTED"
    VELOCITY_LIMIT_EXCEEDED = "VELOCITY_LIMIT_EXCEEDED"


class BuyingSignalEvent(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1, max_length=64)
    source_worker: str = Field(default="signal_radar", max_length=64)
    company_name: str = Field(min_length=1, max_length=200)
    domain: str = Field(min_length=3, max_length=253)
    contact_name: str = Field(min_length=1, max_length=200)
    contact_email: str | None = Field(default=None, max_length=320)
    role_title: str = Field(default="", max_length=200)
    trigger_type: TriggerType = TriggerType.NONE
    trigger_detail: str = Field(default="", max_length=500)
    signal_age_hours: float = Field(ge=0, allow_inf_nan=False)
    intent_score: float = Field(ge=0, le=100, allow_inf_nan=False)
    enrichment_source: EnrichmentSource = EnrichmentSource.UNVERIFIED
    smtp_status: SmtpStatus = SmtpStatus.INVALID
    angle_tag: str = Field(default="", max_length=100)
    latency_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    timestamp: datetime = Field(default_factory=utc_now)

    @field_validator("domain")
    @classmethod
    def _clean_domain(cls, value: str) -> str:
        domain = normalize_domain(value)
        if "." not in domain or "@" in domain or any(c.isspace() for c in domain):
            raise ValueError("domain must look like 'company.tld'")
        return domain

    @field_validator("contact_email")
    @classmethod
    def _clean_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        email = value.strip().lower()
        local, separator, domain = email.partition("@")
        if not separator or not local or "." not in domain or "@" in domain:
            raise ValueError("contact_email must look like 'name@company.tld'")
        return f"{local}@{normalize_domain(domain)}"


class InboxNode(BaseModel):
    inbox_id: str
    sending_domain: str
    daily_sent: int = Field(default=0, ge=0)
    daily_warmup_cap: int = Field(ge=0)
    bounce_rate_pct: float = Field(default=0.0, ge=0, le=100)
    spam_complaint_pct: float = Field(default=0.0, ge=0, le=100)
    spf_ok: bool = True
    dkim_ok: bool = True
    dmarc_ok: bool = True
    blacklisted: bool = False
    health_score: float = Field(default=100.0, ge=0, le=100)
    status: InboxStatus = InboxStatus.HEALTHY


class ComplianceVerdict(BaseModel):
    approved: bool
    reason_code: str
    assigned_inbox: str | None = None
    active_breakers: list[str] = Field(default_factory=list)
    checked_in_ms: float = 0.0


class WorkerHeartbeat(BaseModel):
    worker_name: str
    status: WorkerStatus
    pid: int
    uptime_sec: float
    processed_count: int
    error_count: int
    last_heartbeat_utc: datetime


class SystemConfig(BaseModel):
    """Hot-reloadable runtime configuration."""

    model_config = ConfigDict(extra="forbid")

    min_intent_score: float = Field(default=72.0, ge=0, le=100)
    max_signal_age_hours: float = Field(default=48.0, gt=0)
    max_bounce_rate_pct: float = Field(default=2.0, ge=0, le=100)
    max_spam_complaint_pct: float = Field(default=0.3, ge=0, le=100)
    allow_catch_all: bool = False
    domain_cooldown_days: int = Field(default=90, ge=0)
    max_sends_per_min: int = Field(default=20, ge=0)
    blocked_role_prefixes: list[str] = Field(
        default_factory=lambda: [
            "info", "admin", "support", "abuse", "noreply", "sales",
        ]
    )
    dnc_domains: list[str] = Field(
        default_factory=lambda: ["competitor.io", "blocked-corp.com"]
    )
    global_pause: bool = False

    @field_validator("blocked_role_prefixes")
    @classmethod
    def _lower_prefixes(cls, value: list[str]) -> list[str]:
        return [item.strip().lower() for item in value if item.strip()]

    @field_validator("dnc_domains")
    @classmethod
    def _normalize_dnc(cls, value: list[str]) -> list[str]:
        return [normalize_domain(item) for item in value if item.strip()]
