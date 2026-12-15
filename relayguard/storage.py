"""Thread-safe SQLite (WAL) ledger and hot-reloadable configuration store."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from relayguard.models import (
    BuyingSignalEvent,
    ComplianceVerdict,
    InboxNode,
    InboxStatus,
    SystemConfig,
    WorkerHeartbeat,
    normalize_domain,
)

log = logging.getLogger("relayguard.storage")

Clock = Callable[[], float]

DEFAULT_DB_NAME = "relayguard_ledger.db"
HEARTBEAT_HISTORY_LIMIT = 2000
WARMING_CAP_THRESHOLD = 20

# Milestone 2 ------------------------------------------------------------------
SEQUENCE_OFFSETS_DAYS: tuple[int, ...] = (3, 7, 14)  # follow-up cadence per approved lead
REPLY_MAX_ATTEMPTS = 3
REPLY_STALE_CLAIM_SEC = 120.0
UNTAGGED_ANGLE = "untagged"
UNATTRIBUTED_ANGLE = "unattributed"
POSITIVE_CLASSES = ("INTERESTED", "REFERRAL")
HUMAN_REPLY_CLASSES = ("INTERESTED", "OBJECTION", "REFERRAL", "UNSUBSCRIBE")

# (inbox_id, daily cap, historical sends, historical bounces, historical complaints)
SEED_INBOXES: tuple[tuple[str, int, int, int, int], ...] = (
    ("outreach@get-relay.io", 15, 1000, 7, 0),
    ("alex@try-relay.io", 20, 1000, 8, 0),
    ("team@meet-relay.com", 25, 1000, 6, 1),
    ("growth@use-relay.co", 20, 1000, 9, 0),
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_decisions (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    created_ts REAL NOT NULL,
    source_worker TEXT NOT NULL,
    company_name TEXT NOT NULL,
    domain TEXT NOT NULL,
    contact_email TEXT,
    trigger_type TEXT NOT NULL,
    intent_score REAL NOT NULL,
    signal_age_hours REAL NOT NULL,
    enrichment_source TEXT NOT NULL,
    smtp_status TEXT NOT NULL,
    approved INTEGER NOT NULL,
    reason_code TEXT NOT NULL,
    assigned_inbox TEXT,
    latency_ms REAL NOT NULL,
    checked_in_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_decisions (approved, created_ts);

CREATE TABLE IF NOT EXISTS inbox_pool (
    inbox_id TEXT PRIMARY KEY,
    sending_domain TEXT NOT NULL,
    daily_sent INTEGER NOT NULL DEFAULT 0,
    daily_warmup_cap INTEGER NOT NULL,
    counter_date TEXT NOT NULL,
    history_sends INTEGER NOT NULL DEFAULT 0,
    history_bounces INTEGER NOT NULL DEFAULT 0,
    history_complaints INTEGER NOT NULL DEFAULT 0,
    bounce_rate_pct REAL NOT NULL DEFAULT 0,
    spam_complaint_pct REAL NOT NULL DEFAULT 0,
    spf_ok INTEGER NOT NULL DEFAULT 1,
    dkim_ok INTEGER NOT NULL DEFAULT 1,
    dmarc_ok INTEGER NOT NULL DEFAULT 1,
    blacklisted INTEGER NOT NULL DEFAULT 0,
    health_score REAL NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'HEALTHY'
);

CREATE TABLE IF NOT EXISTS domain_history (
    domain TEXT PRIMARY KEY,
    last_contacted_ts REAL NOT NULL,
    inbox_id TEXT NOT NULL,
    event_id TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS worker_health (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    worker_name TEXT NOT NULL,
    status TEXT NOT NULL,
    pid INTEGER NOT NULL,
    uptime_sec REAL NOT NULL,
    processed_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    last_heartbeat_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS outreach_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    created_ts REAL NOT NULL,
    angle_tag TEXT NOT NULL,
    company_name TEXT NOT NULL,
    contact_name TEXT NOT NULL,
    contact_email TEXT,
    domain TEXT NOT NULL,
    role_title TEXT NOT NULL DEFAULT '',
    trigger_type TEXT NOT NULL,
    trigger_detail TEXT NOT NULL DEFAULT '',
    intent_score REAL NOT NULL,
    approved INTEGER NOT NULL,
    reason_code TEXT NOT NULL,
    assigned_inbox TEXT,
    bounced INTEGER NOT NULL DEFAULT 0,
    complained INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_outreach_event ON outreach_log (event_id, approved);
CREATE INDEX IF NOT EXISTS idx_outreach_email ON outreach_log (contact_email, approved);
CREATE INDEX IF NOT EXISTS idx_outreach_angle ON outreach_log (angle_tag, approved);

CREATE TABLE IF NOT EXISTS sequence_steps (
    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL,
    contact_email TEXT NOT NULL,
    domain TEXT NOT NULL,
    step_number INTEGER NOT NULL,
    scheduled_ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    cancel_reason TEXT,
    cancelled_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_steps_contact ON sequence_steps (contact_email, status);
CREATE INDEX IF NOT EXISTS idx_steps_event ON sequence_steps (event_id, status);

CREATE TABLE IF NOT EXISTS replies (
    reply_id TEXT PRIMARY KEY,
    received_ts REAL NOT NULL,
    event_id TEXT,
    angle_tag TEXT NOT NULL DEFAULT 'unattributed',
    from_email TEXT NOT NULL,
    from_name TEXT NOT NULL DEFAULT '',
    from_domain TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'RECEIVED',
    attempts INTEGER NOT NULL DEFAULT 0,
    claimed_ts REAL,
    classification TEXT,
    confidence REAL,
    classifier_tier TEXT,
    rationale TEXT,
    referred_name TEXT,
    referred_email TEXT,
    actions TEXT NOT NULL DEFAULT '[]',
    processed_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_replies_status ON replies (status, received_ts);
CREATE INDEX IF NOT EXISTS idx_replies_angle ON replies (angle_tag, classification);

CREATE TABLE IF NOT EXISTS pending_approvals (
    reply_id TEXT PRIMARY KEY REFERENCES replies (reply_id),
    created_ts REAL NOT NULL,
    classification TEXT NOT NULL,
    draft_tier TEXT NOT NULL DEFAULT 'deterministic',
    drafts TEXT NOT NULL,
    crm_payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    selected_option INTEGER,
    final_body TEXT,
    decided_by TEXT,
    decided_ts REAL,
    decision_note TEXT,
    webhook_status TEXT,
    webhook_detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_approvals_status ON pending_approvals (status, created_ts);

CREATE TABLE IF NOT EXISTS council_runs (
    run_id TEXT PRIMARY KEY,
    created_ts REAL NOT NULL,
    trigger TEXT NOT NULL,
    tier TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    metrics TEXT NOT NULL,
    proposed TEXT NOT NULL,
    applied TEXT NOT NULL,
    clamped TEXT NOT NULL,
    rejected TEXT NOT NULL,
    rationale TEXT NOT NULL,
    attempts TEXT NOT NULL DEFAULT '[]'
);
"""


class ConfigManager:
    """Loads ``SystemConfig`` from JSON and reloads it when the file changes.

    An invalid edit never takes the engine down: the last good configuration
    stays active and the problem is reported through ``last_error``.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._lock = threading.RLock()
        self._config = SystemConfig()
        self._signature: tuple[int, int] | None = None
        self.last_error: str | None = None
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write(self._config)
        self.get()

    def _stat_signature(self) -> tuple[int, int] | None:
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def get(self) -> SystemConfig:
        with self._lock:
            signature = self._stat_signature()
            if signature is not None and signature != self._signature:
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
                    self._config = SystemConfig.model_validate(raw)
                    self.last_error = None
                except (OSError, ValueError) as exc:
                    self.last_error = f"config reload rejected: {exc}"
                    log.warning(self.last_error)
                self._signature = signature
            return self._config

    def update(self, **changes: Any) -> SystemConfig:
        with self._lock:
            merged = {**self.get().model_dump(), **changes}
            self._config = SystemConfig.model_validate(merged)
            self._write(self._config)
            self._signature = self._stat_signature()
            return self._config

    def _write(self, config: SystemConfig) -> None:
        temp = self.path.with_name(self.path.name + ".tmp")
        temp.write_text(config.model_dump_json(indent=2), encoding="utf-8")
        os.replace(temp, self.path)


def compute_inbox_health(node: InboxNode, config: SystemConfig) -> tuple[float, InboxStatus]:
    """Derive health score and status from DNS flags and reputation metrics."""

    def ratio(value: float, limit: float) -> float:
        if limit <= 0:
            return 1.0 if value > 0 else 0.0
        return min(value / limit, 1.0)

    missing_dns = [node.spf_ok, node.dkim_ok, node.dmarc_ok].count(False)
    score = 100.0
    score -= 20.0 * ratio(node.bounce_rate_pct, config.max_bounce_rate_pct)
    score -= 20.0 * ratio(node.spam_complaint_pct, config.max_spam_complaint_pct)
    score -= 25.0 * missing_dns
    score -= 50.0 if node.blacklisted else 0.0

    if missing_dns:
        status = InboxStatus.ISOLATED_DNS
    elif (
        node.blacklisted
        or node.bounce_rate_pct > config.max_bounce_rate_pct
        or node.spam_complaint_pct > config.max_spam_complaint_pct
    ):
        status = InboxStatus.TRIPPED_REPUTATION
    elif node.daily_warmup_cap < WARMING_CAP_THRESHOLD:
        status = InboxStatus.WARMING
    else:
        status = InboxStatus.HEALTHY

    if status in (InboxStatus.ISOLATED_DNS, InboxStatus.TRIPPED_REPUTATION):
        score = min(score, 40.0)
    return round(max(0.0, min(100.0, score)), 2), status


class Ledger:
    """A single SQLite connection guarded by a re-entrant lock."""

    def __init__(
        self,
        db_path: str | os.PathLike[str] = DEFAULT_DB_NAME,
        clock: Clock = time.time,
        seed: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None, timeout=10.0
        )
        self._conn.row_factory = sqlite3.Row
        self.journal_mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.executescript(SCHEMA)
        if seed:
            self.seed_inboxes()

    @staticmethod
    def remove_files(db_path: str | os.PathLike[str]) -> None:
        for suffix in ("", "-wal", "-shm"):
            Path(f"{db_path}{suffix}").unlink(missing_ok=True)

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _query(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def is_ok(self) -> bool:
        if self._closed:
            return False
        try:
            return self._query("SELECT 1")[0][0] == 1
        except sqlite3.Error:
            return False

    def _today(self) -> str:
        return datetime.fromtimestamp(self.clock(), tz=timezone.utc).date().isoformat()

    # ----------------------------------------------------------------- inboxes

    def seed_inboxes(self) -> None:
        config = SystemConfig()
        with self._tx() as conn:
            if conn.execute("SELECT COUNT(*) FROM inbox_pool").fetchone()[0]:
                return
            for inbox_id, cap, sends, bounces, complaints in SEED_INBOXES:
                node = InboxNode(
                    inbox_id=inbox_id,
                    sending_domain=inbox_id.split("@", 1)[1],
                    daily_warmup_cap=cap,
                    bounce_rate_pct=100.0 * bounces / sends,
                    spam_complaint_pct=100.0 * complaints / sends,
                )
                score, status = compute_inbox_health(node, config)
                conn.execute(
                    "INSERT INTO inbox_pool (inbox_id, sending_domain, daily_warmup_cap,"
                    " counter_date, history_sends, history_bounces, history_complaints,"
                    " bounce_rate_pct, spam_complaint_pct, health_score, status)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        inbox_id, node.sending_domain, cap, self._today(), sends,
                        bounces, complaints, node.bounce_rate_pct,
                        node.spam_complaint_pct, score, status.value,
                    ),
                )

    def list_inboxes(self) -> list[InboxNode]:
        today = self._today()
        with self._lock:
            rows = self._query("SELECT * FROM inbox_pool ORDER BY inbox_id")
            if any(row["counter_date"] != today for row in rows):
                with self._tx() as conn:
                    conn.execute(
                        "UPDATE inbox_pool SET daily_sent=0, counter_date=?"
                        " WHERE counter_date<>?",
                        (today, today),
                    )
                rows = self._query("SELECT * FROM inbox_pool ORDER BY inbox_id")
        return [
            InboxNode(**{name: row[name] for name in InboxNode.model_fields})
            for row in rows
        ]

    def get_inbox(self, inbox_id: str) -> InboxNode | None:
        return next((n for n in self.list_inboxes() if n.inbox_id == inbox_id), None)

    def update_inbox(self, inbox_id: str, **changes: Any) -> bool:
        allowed = {
            "daily_sent", "daily_warmup_cap", "spf_ok", "dkim_ok", "dmarc_ok",
            "blacklisted", "health_score", "status",
        }
        unknown = set(changes) - allowed
        if unknown:
            raise ValueError(f"unsupported inbox fields: {sorted(unknown)}")
        if not changes:
            return False
        assignments = ", ".join(f"{name}=?" for name in changes)
        values = [v.value if isinstance(v, InboxStatus) else v for v in changes.values()]
        with self._tx() as conn:
            cursor = conn.execute(
                f"UPDATE inbox_pool SET {assignments} WHERE inbox_id=?",
                (*values, inbox_id),
            )
            return cursor.rowcount == 1

    def set_reputation(
        self, inbox_id: str, bounce_rate_pct: float, spam_complaint_pct: float
    ) -> bool:
        """Overwrite reputation metrics (chaos testing and demos)."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT history_sends FROM inbox_pool WHERE inbox_id=?", (inbox_id,)
            ).fetchone()
            if row is None:
                return False
            sends = max(row["history_sends"], 1000)
            conn.execute(
                "UPDATE inbox_pool SET history_sends=?, history_bounces=?,"
                " history_complaints=?, bounce_rate_pct=?, spam_complaint_pct=?"
                " WHERE inbox_id=?",
                (
                    sends, round(sends * bounce_rate_pct / 100),
                    round(sends * spam_complaint_pct / 100),
                    bounce_rate_pct, spam_complaint_pct, inbox_id,
                ),
            )
            return True

    def record_delivery_outcome(
        self, inbox_id: str, bounced: bool = False, complained: bool = False
    ) -> None:
        """Fold the simulated result of one already-reserved send into the metrics."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE inbox_pool SET history_sends=history_sends+1,"
                " history_bounces=history_bounces+?,"
                " history_complaints=history_complaints+? WHERE inbox_id=?",
                (int(bounced), int(complained), inbox_id),
            )
            conn.execute(
                "UPDATE inbox_pool SET"
                " bounce_rate_pct=100.0*history_bounces/history_sends,"
                " spam_complaint_pct=100.0*history_complaints/history_sends"
                " WHERE inbox_id=?",
                (inbox_id,),
            )

    def refresh_inbox_health(self, config: SystemConfig) -> list[InboxNode]:
        """Recompute and persist score/status for every inbox."""
        with self._lock:
            nodes = self.list_inboxes()
            for node in nodes:
                score, status = compute_inbox_health(node, config)
                if score != node.health_score or status != node.status:
                    self.update_inbox(node.inbox_id, health_score=score, status=status)
                    node.health_score, node.status = score, status
            return nodes

    # --------------------------------------------------------------- decisions

    def record_decision(
        self, event: BuyingSignalEvent, verdict: ComplianceVerdict
    ) -> None:
        """Atomically audit a verdict and, if approved, reserve the send."""
        now = self.clock()
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO audit_decisions (event_id, created_ts, source_worker,"
                " company_name, domain, contact_email, trigger_type, intent_score,"
                " signal_age_hours, enrichment_source, smtp_status, approved,"
                " reason_code, assigned_inbox, latency_ms, checked_in_ms)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    event.id, now, event.source_worker, event.company_name,
                    event.domain, event.contact_email, event.trigger_type.value,
                    event.intent_score, event.signal_age_hours,
                    event.enrichment_source.value, event.smtp_status.value,
                    int(verdict.approved), verdict.reason_code,
                    verdict.assigned_inbox, event.latency_ms, verdict.checked_in_ms,
                ),
            )
            self._log_outreach(conn, event, verdict, now)
            if not (verdict.approved and verdict.assigned_inbox):
                return
            conn.execute(
                "UPDATE inbox_pool SET daily_sent=daily_sent+1 WHERE inbox_id=?",
                (verdict.assigned_inbox,),
            )
            domains = {event.domain}
            if event.contact_email:
                domains.add(normalize_domain(event.contact_email.split("@", 1)[1]))
            for domain in domains:
                conn.execute(
                    "INSERT INTO domain_history VALUES (?,?,?,?)"
                    " ON CONFLICT(domain) DO UPDATE SET"
                    " last_contacted_ts=excluded.last_contacted_ts,"
                    " inbox_id=excluded.inbox_id, event_id=excluded.event_id",
                    (domain, now, verdict.assigned_inbox, event.id),
                )
            self._schedule_sequence(conn, event, now)

    def recent_decisions(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM audit_decisions ORDER BY seq DESC LIMIT ?", (max(0, limit),)
        )
        results = []
        for row in rows:
            item = dict(row)
            item["approved"] = bool(item["approved"])
            item["timestamp"] = datetime.fromtimestamp(
                item.pop("created_ts"), tz=timezone.utc
            ).isoformat()
            results.append(item)
        return results

    def decision_counts(self) -> dict[str, int]:
        rows = self._query(
            "SELECT reason_code, COUNT(*) AS n FROM audit_decisions GROUP BY reason_code"
        )
        return {row["reason_code"]: row["n"] for row in rows}

    def approved_timestamps_since(self, since_ts: float) -> list[float]:
        rows = self._query(
            "SELECT created_ts FROM audit_decisions WHERE approved=1 AND created_ts>?"
            " ORDER BY created_ts",
            (since_ts,),
        )
        return [row["created_ts"] for row in rows]

    # ---------------------------------------------------------------- cooldown

    def is_domain_in_cooldown(self, domain: str, cooldown_days: int) -> bool:
        cutoff = self.clock() - cooldown_days * 86400
        return bool(
            self._query(
                "SELECT 1 FROM domain_history WHERE domain=? AND last_contacted_ts>?",
                (normalize_domain(domain), cutoff),
            )
        )

    def cooldown_count(self, cooldown_days: int) -> int:
        cutoff = self.clock() - cooldown_days * 86400
        return self._query(
            "SELECT COUNT(*) FROM domain_history WHERE last_contacted_ts>?", (cutoff,)
        )[0][0]

    # ----------------------------------------------------------- worker health

    def record_heartbeat(self, beat: WorkerHeartbeat) -> None:
        with self._tx() as conn:
            cursor = conn.execute(
                "INSERT INTO worker_health (worker_name, status, pid, uptime_sec,"
                " processed_count, error_count, last_heartbeat_utc)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    beat.worker_name, beat.status.value, beat.pid, beat.uptime_sec,
                    beat.processed_count, beat.error_count,
                    beat.last_heartbeat_utc.isoformat(),
                ),
            )
            conn.execute(
                "DELETE FROM worker_health WHERE seq<=?",
                ((cursor.lastrowid or 0) - HEARTBEAT_HISTORY_LIMIT,),
            )

    def heartbeat_history(
        self, worker_name: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM worker_health WHERE worker_name=? ORDER BY seq DESC LIMIT ?",
            (worker_name, limit),
        )
        return [dict(row) for row in rows]

    # ============================================================ MILESTONE 2
    # Outreach attribution, follow-up sequences, replies, approvals, council.

    @staticmethod
    def _log_outreach(
        conn: sqlite3.Connection,
        event: BuyingSignalEvent,
        verdict: ComplianceVerdict,
        now: float,
    ) -> None:
        """Remember every decision with its angle so replies can be attributed."""
        conn.execute(
            "INSERT INTO outreach_log (event_id, created_ts, angle_tag, company_name,"
            " contact_name, contact_email, domain, role_title, trigger_type,"
            " trigger_detail, intent_score, approved, reason_code, assigned_inbox)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                event.id, now, event.angle_tag.strip() or UNTAGGED_ANGLE,
                event.company_name, event.contact_name, event.contact_email,
                event.domain, event.role_title, event.trigger_type.value,
                event.trigger_detail, event.intent_score, int(verdict.approved),
                verdict.reason_code, verdict.assigned_inbox,
            ),
        )

    @staticmethod
    def _schedule_sequence(
        conn: sqlite3.Connection, event: BuyingSignalEvent, now: float
    ) -> None:
        """Queue the follow-up steps that any reply will cancel."""
        if not event.contact_email:
            return
        for number, days in enumerate(SEQUENCE_OFFSETS_DAYS, start=1):
            conn.execute(
                "INSERT INTO sequence_steps (event_id, contact_email, domain,"
                " step_number, scheduled_ts) VALUES (?,?,?,?,?)",
                (event.id, event.contact_email, event.domain, number, now + days * 86400),
            )

    def mark_outreach_outcome(
        self, event_id: str, bounced: bool = False, complained: bool = False
    ) -> None:
        """Attach the simulated delivery outcome to the latest approved send."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE outreach_log SET bounced=?, complained=? WHERE seq=("
                " SELECT MAX(seq) FROM outreach_log WHERE event_id=? AND approved=1)",
                (int(bounced), int(complained), event_id),
            )

    def outreach_for_event(self, event_id: str) -> dict[str, Any] | None:
        rows = self._query(
            "SELECT * FROM outreach_log WHERE event_id=? AND approved=1"
            " ORDER BY seq DESC LIMIT 1",
            (event_id,),
        )
        return dict(rows[0]) if rows else None

    def outreach_for_contact(self, email: str, domain: str = "") -> dict[str, Any] | None:
        """Latest approved send to this address, else to this company domain."""
        email = email.strip().lower()
        rows = self._query(
            "SELECT * FROM outreach_log WHERE contact_email=? AND approved=1"
            " ORDER BY seq DESC LIMIT 1",
            (email,),
        )
        if not rows and domain:
            rows = self._query(
                "SELECT * FROM outreach_log WHERE domain=? AND approved=1"
                " ORDER BY seq DESC LIMIT 1",
                (normalize_domain(domain),),
            )
        return dict(rows[0]) if rows else None

    def unreplied_outreach(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM outreach_log o WHERE o.approved=1 AND o.contact_email IS NOT NULL"
            " AND NOT EXISTS (SELECT 1 FROM replies r WHERE r.event_id=o.event_id)"
            " ORDER BY o.seq DESC LIMIT ?",
            (max(0, limit),),
        )
        return [dict(row) for row in rows]

    # -------------------------------------------------------------- sequences

    def sequence_steps(
        self, contact_email: str | None = None, event_id: str | None = None
    ) -> list[dict[str, Any]]:
        clauses, params = [], []
        if contact_email is not None:
            clauses.append("contact_email=?")
            params.append(contact_email.strip().lower())
        if event_id is not None:
            clauses.append("event_id=?")
            params.append(event_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._query(
            f"SELECT * FROM sequence_steps{where} ORDER BY step_id", tuple(params)
        )
        return [dict(row) for row in rows]

    def pending_step_count(self) -> int:
        return self._query(
            "SELECT COUNT(*) FROM sequence_steps WHERE status='PENDING'"
        )[0][0]

    @staticmethod
    def _cancel_steps(
        conn: sqlite3.Connection,
        now: float,
        reason: str,
        emails: list[str],
        event_id: str | None,
        domains: list[str],
    ) -> int:
        clauses, params = [], []
        if emails:
            clauses.append(f"contact_email IN ({','.join('?' * len(emails))})")
            params.extend(emails)
        if event_id:
            clauses.append("event_id=?")
            params.append(event_id)
        if domains:
            clauses.append(f"domain IN ({','.join('?' * len(domains))})")
            params.extend(domains)
        if not clauses:
            return 0
        cursor = conn.execute(
            "UPDATE sequence_steps SET status='CANCELLED', cancel_reason=?, cancelled_ts=?"
            f" WHERE status='PENDING' AND ({' OR '.join(clauses)})",
            (reason, now, *params),
        )
        return cursor.rowcount

    # ----------------------------------------------------------------- replies

    @staticmethod
    def _reply_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["actions"] = json.loads(item.get("actions") or "[]")
        return item

    def add_reply(
        self,
        from_email: str,
        body: str,
        from_name: str = "",
        subject: str = "",
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a raw reply (status RECEIVED) and attribute it to a send."""
        email = from_email.strip().lower()
        domain = normalize_domain(email.split("@", 1)[1])
        outreach = self.outreach_for_event(event_id) if event_id else None
        if outreach is None:
            outreach = self.outreach_for_contact(email, domain)
        reply_id = uuid.uuid4().hex[:12]
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO replies (reply_id, received_ts, event_id, angle_tag,"
                " from_email, from_name, from_domain, subject, body)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    reply_id, self.clock(),
                    outreach["event_id"] if outreach else event_id,
                    outreach["angle_tag"] if outreach else UNATTRIBUTED_ANGLE,
                    email, from_name.strip(), domain, subject.strip(), body,
                ),
            )
        reply = self.get_reply(reply_id)
        assert reply is not None
        return reply

    def get_reply(self, reply_id: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM replies WHERE reply_id=?", (reply_id,))
        return self._reply_dict(rows[0]) if rows else None

    def list_replies(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            rows = self._query(
                "SELECT * FROM replies ORDER BY received_ts DESC, rowid DESC LIMIT ?",
                (max(0, limit),),
            )
        else:
            rows = self._query(
                "SELECT * FROM replies WHERE status=?"
                " ORDER BY received_ts DESC, rowid DESC LIMIT ?",
                (status, max(0, limit)),
            )
        return [self._reply_dict(row) for row in rows]

    def next_received_reply_id(self) -> str | None:
        rows = self._query(
            "SELECT reply_id FROM replies WHERE status='RECEIVED'"
            " ORDER BY received_ts, rowid LIMIT 1"
        )
        return rows[0]["reply_id"] if rows else None

    def claim_reply(self, reply_id: str) -> bool:
        """Atomically move RECEIVED -> PROCESSING so only one caller wins."""
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE replies SET status='PROCESSING', claimed_ts=?, attempts=attempts+1"
                " WHERE reply_id=? AND status='RECEIVED'",
                (self.clock(), reply_id),
            )
            return cursor.rowcount == 1

    def requeue_stale_replies(
        self,
        stale_after_sec: float = REPLY_STALE_CLAIM_SEC,
        max_attempts: int = REPLY_MAX_ATTEMPTS,
    ) -> int:
        """Recover replies whose processor died mid-flight; give up after N tries."""
        cutoff = self.clock() - stale_after_sec
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE replies SET status=CASE WHEN attempts>=? THEN 'FAILED'"
                " ELSE 'RECEIVED' END WHERE status='PROCESSING' AND claimed_ts<?",
                (max_attempts, cutoff),
            )
            return cursor.rowcount

    def release_reply(self, reply_id: str) -> None:
        """Hand a claimed reply back after a processing error."""
        with self._tx() as conn:
            conn.execute(
                "UPDATE replies SET status=CASE WHEN attempts>=? THEN 'FAILED'"
                " ELSE 'RECEIVED' END WHERE reply_id=? AND status='PROCESSING'",
                (REPLY_MAX_ATTEMPTS, reply_id),
            )

    def finalize_reply(
        self,
        reply_id: str,
        *,
        classification: str,
        confidence: float,
        tier: str,
        rationale: str,
        actions: list[str],
        referred_name: str | None = None,
        referred_email: str | None = None,
        approval: dict[str, Any] | None = None,
        cancel_domains: list[str] | None = None,
    ) -> int:
        """One transaction: store the verdict, cancel the sequence, queue approval.

        Returns the number of follow-up steps that were cancelled.
        """
        now = self.clock()
        with self._tx() as conn:
            row = conn.execute(
                "SELECT * FROM replies WHERE reply_id=?", (reply_id,)
            ).fetchone()
            if row is None or row["status"] != "PROCESSING":
                raise ValueError(f"reply {reply_id} is not being processed")
            lead = (
                conn.execute(
                    "SELECT contact_email FROM outreach_log WHERE event_id=?"
                    " AND approved=1 ORDER BY seq DESC LIMIT 1",
                    (row["event_id"],),
                ).fetchone()
                if row["event_id"]
                else None
            )
            emails = [row["from_email"]]
            if lead and lead["contact_email"]:
                emails.append(lead["contact_email"])
            cancelled = self._cancel_steps(
                conn, now, f"REPLY_{classification}", emails, row["event_id"],
                list(cancel_domains or []),
            )
            all_actions = [*actions, f"sequence_steps_cancelled:{cancelled}"]
            conn.execute(
                "UPDATE replies SET status='PROCESSED', classification=?, confidence=?,"
                " classifier_tier=?, rationale=?, referred_name=?, referred_email=?,"
                " actions=?, processed_ts=? WHERE reply_id=?",
                (
                    classification, confidence, tier, rationale, referred_name,
                    referred_email, json.dumps(all_actions), now, reply_id,
                ),
            )
            if approval is not None:
                conn.execute(
                    "INSERT INTO pending_approvals (reply_id, created_ts, classification,"
                    " draft_tier, drafts, crm_payload) VALUES (?,?,?,?,?,?)",
                    (
                        reply_id, now, classification, approval["draft_tier"],
                        json.dumps(approval["drafts"]), json.dumps(approval["crm_payload"]),
                    ),
                )
        return cancelled

    # --------------------------------------------------------------- approvals

    @staticmethod
    def _approval_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["drafts"] = json.loads(item["drafts"])
        item["crm_payload"] = json.loads(item["crm_payload"])
        return item

    def get_approval(self, reply_id: str) -> dict[str, Any] | None:
        rows = self._query("SELECT * FROM pending_approvals WHERE reply_id=?", (reply_id,))
        return self._approval_dict(rows[0]) if rows else None

    def list_pending_approvals(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT a.*, r.from_email, r.from_name, r.subject, r.body, r.angle_tag,"
            " r.confidence, r.classifier_tier FROM pending_approvals a"
            " JOIN replies r ON r.reply_id=a.reply_id WHERE a.status='PENDING'"
            " ORDER BY a.created_ts, a.rowid LIMIT ?",
            (max(0, limit),),
        )
        return [self._approval_dict(row) for row in rows]

    def decide_approval(
        self,
        reply_id: str,
        status: str,
        selected_option: int | None,
        final_body: str | None,
        decided_by: str,
        note: str | None = None,
    ) -> bool:
        """PENDING -> APPROVED/REJECTED exactly once. False if already decided."""
        if status not in ("APPROVED", "REJECTED"):
            raise ValueError("status must be APPROVED or REJECTED")
        with self._tx() as conn:
            cursor = conn.execute(
                "UPDATE pending_approvals SET status=?, selected_option=?, final_body=?,"
                " decided_by=?, decided_ts=?, decision_note=?"
                " WHERE reply_id=? AND status='PENDING'",
                (status, selected_option, final_body, decided_by, self.clock(), note, reply_id),
            )
            return cursor.rowcount == 1

    def set_webhook_result(self, reply_id: str, status: str, detail: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "UPDATE pending_approvals SET webhook_status=?, webhook_detail=?"
                " WHERE reply_id=?",
                (status, detail[:500], reply_id),
            )

    def approval_counts(self) -> dict[str, int]:
        rows = self._query(
            "SELECT status, COUNT(*) AS n FROM pending_approvals GROUP BY status"
        )
        return {row["status"]: row["n"] for row in rows}

    # ----------------------------------------------------------------- council

    def angle_metrics(self) -> list[dict[str, Any]]:
        """Per-angle funnel: leads, sends, bounces, replies and intent conversion."""
        sends = self._query(
            "SELECT angle_tag, COUNT(*) AS leads, SUM(approved) AS sent,"
            " AVG(intent_score) AS avg_intent_all,"
            " AVG(CASE WHEN approved=1 THEN intent_score END) AS avg_intent_sent,"
            " SUM(CASE WHEN approved=1 THEN bounced ELSE 0 END) AS bounces,"
            " SUM(CASE WHEN approved=1 THEN complained ELSE 0 END) AS complaints"
            " FROM outreach_log GROUP BY angle_tag ORDER BY angle_tag"
        )
        counts: dict[str, dict[str, int]] = {}
        for row in self._query(
            "SELECT angle_tag, classification, COUNT(*) AS n FROM replies"
            " WHERE status='PROCESSED' AND classification IS NOT NULL"
            " GROUP BY angle_tag, classification"
        ):
            counts.setdefault(row["angle_tag"], {})[row["classification"]] = row["n"]
        positive_intent = {
            row["angle_tag"]: row["avg_intent"]
            for row in self._query(
                "SELECT r.angle_tag AS angle_tag, AVG(o.intent_score) AS avg_intent"
                " FROM replies r JOIN outreach_log o ON o.event_id=r.event_id"
                " AND o.approved=1 WHERE r.status='PROCESSED'"
                f" AND r.classification IN ({','.join('?' * len(POSITIVE_CLASSES))})"
                " GROUP BY r.angle_tag",
                POSITIVE_CLASSES,
            )
        }
        metrics: list[dict[str, Any]] = []
        for row in sends:
            angle = row["angle_tag"]
            by_class = counts.get(angle, {})
            sent = int(row["sent"] or 0)
            human = sum(by_class.get(name, 0) for name in HUMAN_REPLY_CLASSES)
            positive = sum(by_class.get(name, 0) for name in POSITIVE_CLASSES)
            avg_sent = float(row["avg_intent_sent"] or 0.0)
            avg_pos = positive_intent.get(angle)
            metrics.append(
                {
                    "angle_tag": angle,
                    "leads": int(row["leads"]),
                    "sent": sent,
                    "approval_rate": round(sent / row["leads"], 4) if row["leads"] else 0.0,
                    "avg_intent_sent": round(avg_sent, 2),
                    "bounces": int(row["bounces"] or 0),
                    "bounce_rate": round(int(row["bounces"] or 0) / sent, 4) if sent else 0.0,
                    "complaints": int(row["complaints"] or 0),
                    "replies": human,
                    "reply_rate": round(human / sent, 4) if sent else 0.0,
                    "positive_replies": positive,
                    "positive_rate": round(positive / sent, 4) if sent else 0.0,
                    "unsubscribes": by_class.get("UNSUBSCRIBE", 0),
                    "avg_intent_positive": round(avg_pos, 2) if avg_pos is not None else None,
                    "intent_lift": (
                        round(avg_pos / avg_sent, 3) if avg_pos is not None and avg_sent else None
                    ),
                }
            )
        return metrics

    def activity_since(self, since_ts: float) -> int:
        """Outreach rows plus replies created after ``since_ts``."""
        return self._query(
            "SELECT (SELECT COUNT(*) FROM outreach_log WHERE created_ts>?)"
            " + (SELECT COUNT(*) FROM replies WHERE received_ts>?)",
            (since_ts, since_ts),
        )[0][0]

    def record_council_run(self, run: dict[str, Any]) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO council_runs (run_id, created_ts, trigger, tier, mode, status,"
                " metrics, proposed, applied, clamped, rejected, rationale, attempts)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run["run_id"], run["created_ts"], run["trigger"], run["tier"],
                    run["mode"], run["status"], json.dumps(run["metrics"]),
                    json.dumps(run["proposed"]), json.dumps(run["applied"]),
                    json.dumps(run["clamped"]), json.dumps(run["rejected"]),
                    run["rationale"], json.dumps(run["attempts"]),
                ),
            )

    @staticmethod
    def _council_dict(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        for key in ("metrics", "proposed", "applied", "clamped", "rejected", "attempts"):
            item[key] = json.loads(item[key])
        return item

    def council_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM council_runs ORDER BY created_ts DESC, rowid DESC LIMIT ?",
            (max(0, limit),),
        )
        return [self._council_dict(row) for row in rows]

    def last_council_run(
        self, statuses: tuple[str, ...] = ("APPLIED", "DRY_RUN")
    ) -> dict[str, Any] | None:
        rows = self._query(
            "SELECT * FROM council_runs WHERE status IN"
            f" ({','.join('?' * len(statuses))}) ORDER BY created_ts DESC, rowid DESC LIMIT 1",
            statuses,
        )
        return self._council_dict(rows[0]) if rows else None
