"""Milestone 1 test suite. Every test uses its own temporary directory."""

from __future__ import annotations

import json
import random
import statistics
import threading
import time

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from relayguard.api import create_app
from relayguard.compliance_guard import (
    ComplianceFirewall,
    FirewallSnapshot,
    evaluate_rules,
    is_dnc_domain,
    is_role_address,
    pause_file,
)
from relayguard.models import (
    BuyingSignalEvent,
    EnrichmentSource,
    InboxStatus,
    SmtpStatus,
    SystemConfig,
    TriggerType,
    WorkerStatus,
)
from relayguard.storage import ConfigManager, Ledger
from relayguard.waterfall import ProviderResult, WaterfallEnricher, pattern_email
from relayguard.workers import (
    BaseWorker,
    DispatchRouterWorker,
    DnsReputationWatchdogWorker,
    QueueWorker,
    SignalGenerator,
    WorkerSupervisor,
    compute_intent_score,
)

INBOXES = [
    "alex@try-relay.io",
    "growth@use-relay.co",
    "outreach@get-relay.io",
    "team@meet-relay.com",
]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def ledger(tmp_path, clock):
    db = Ledger(tmp_path / "ledger.db", clock=clock)
    yield db
    db.close()


@pytest.fixture
def config(tmp_path):
    return ConfigManager(tmp_path / "config.json")


@pytest.fixture
def firewall(ledger, config, tmp_path):
    return ComplianceFirewall(ledger, config, tmp_path)


@pytest.fixture
def client(tmp_path):
    app = create_app(runtime_dir=tmp_path, start_workers=False, telemetry_interval=0.05)
    with TestClient(app) as test_client:
        yield test_client


def make_event(**overrides) -> BuyingSignalEvent:
    data = {
        "company_name": "Acme Synthetic",
        "domain": "acme.example",
        "contact_name": "Jordan Hayes",
        "contact_email": "jordan@acme.example",
        "trigger_type": TriggerType.FUNDING_ROUND,
        "signal_age_hours": 4.0,
        "intent_score": 90.0,
        "enrichment_source": EnrichmentSource.PROVIDER_A,
        "smtp_status": SmtpStatus.VALID,
    }
    data.update(overrides)
    return BuyingSignalEvent(**data)


def lead(index: int) -> BuyingSignalEvent:
    return make_event(domain=f"co{index}.example", contact_email=f"jo@co{index}.example")


class Scripted:
    """Provider double with a fixed answer."""

    def __init__(self, status=None, error=False):
        self.status, self.error, self.calls = status, error, 0

    def lookup(self, contact_name, domain):
        self.calls += 1
        if self.error:
            raise RuntimeError("vendor outage")
        if self.status is None:
            return None
        return ProviderResult(f"jordan@{domain}", self.status)


# ------------------------------------------------------------------ models/config


def test_default_config_matches_specification():
    cfg = SystemConfig()
    assert (cfg.min_intent_score, cfg.max_signal_age_hours) == (72.0, 48.0)
    assert (cfg.max_bounce_rate_pct, cfg.max_spam_complaint_pct) == (2.0, 0.3)
    assert (cfg.domain_cooldown_days, cfg.max_sends_per_min) == (90, 20)
    assert cfg.allow_catch_all is False and cfg.global_pause is False
    assert cfg.dnc_domains == ["competitor.io", "blocked-corp.com"]
    assert cfg.blocked_role_prefixes == ["info", "admin", "support", "abuse", "noreply", "sales"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("intent_score", 101),
        ("intent_score", -1),
        ("intent_score", float("nan")),
        ("signal_age_hours", -0.1),
        ("signal_age_hours", float("inf")),
        ("domain", "no-tld"),
        ("contact_email", "not-an-email"),
    ],
)
def test_event_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        make_event(**{field: value})


def test_event_normalizes_domain_and_email():
    event = make_event(domain=" WWW.Acme.Example. ", contact_email="Jo@ACME.Example")
    assert event.domain == "acme.example"
    assert event.contact_email == "jo@acme.example"


def test_config_hot_reload(config):
    data = json.loads(config.path.read_text())
    data["min_intent_score"] = 95.5
    config.path.write_text(json.dumps(data, indent=4))
    assert config.get().min_intent_score == 95.5


@pytest.mark.parametrize("bad", ["{not json", '{"min_intent_score": 500}', '{"typo_key": 1}'])
def test_config_keeps_last_good_on_bad_edit(config, bad):
    config.update(min_intent_score=80.0)
    config.path.write_text(bad)
    assert config.get().min_intent_score == 80.0
    assert config.last_error


# ----------------------------------------------------------------------- storage


def test_ledger_uses_wal(ledger):
    assert ledger.journal_mode == "wal"
    assert ledger.is_ok()


def test_ledger_seeds_four_inboxes_once(tmp_path):
    for _ in range(2):
        db = Ledger(tmp_path / "seed.db")
        nodes = db.list_inboxes()
        db.close()
    assert [n.inbox_id for n in nodes] == INBOXES
    assert sorted(n.daily_warmup_cap for n in nodes) == [15, 20, 20, 25]
    assert all(n.spf_ok and n.dkim_ok and n.dmarc_ok for n in nodes)


def test_daily_counter_resets_next_day(ledger, clock):
    ledger.update_inbox(INBOXES[0], daily_sent=20)
    clock.now += 86_400
    assert ledger.get_inbox(INBOXES[0]).daily_sent == 0


def test_update_inbox_rejects_unknown_field(ledger):
    with pytest.raises(ValueError):
        ledger.update_inbox(INBOXES[0], sending_domain="evil.example")


def test_concurrent_dispatch_respects_caps_and_velocity(firewall, ledger):
    results = []

    def send(start):
        for i in range(start, start + 10):
            results.append(firewall.dispatch(lead(i)))

    threads = [threading.Thread(target=send, args=(n * 10,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(v.approved for v in results) == 20
    assert sum(n.daily_sent for n in ledger.list_inboxes()) == 20


# ------------------------------------------------------------ age / intent gates


@pytest.mark.parametrize("age,reason", [(47.9, "APPROVED"), (48.0, "APPROVED"),
                                        (48.1, "STALE_SIGNAL_EXPIRED"), (72, "STALE_SIGNAL_EXPIRED")])
def test_signal_age_gate(firewall, age, reason):
    assert firewall.evaluate(make_event(signal_age_hours=age)).reason_code == reason


@pytest.mark.parametrize("score,reason", [(100, "APPROVED"), (72.0, "APPROVED"),
                                          (71.9, "LOW_INTENT_SCORE"), (0, "LOW_INTENT_SCORE")])
def test_intent_gate(firewall, score, reason):
    assert firewall.evaluate(make_event(intent_score=score)).reason_code == reason


# --------------------------------------------------------- verification / legal


@pytest.mark.parametrize(
    "overrides",
    [
        {"smtp_status": SmtpStatus.INVALID},
        {"enrichment_source": EnrichmentSource.UNVERIFIED},
        {"contact_email": None},
    ],
)
def test_unverified_is_blocked(firewall, overrides):
    assert firewall.evaluate(make_event(**overrides)).reason_code == "ENRICHMENT_UNVERIFIED"


def test_catch_all_blocked_by_default(firewall):
    verdict = firewall.evaluate(make_event(smtp_status=SmtpStatus.CATCH_ALL))
    assert verdict.reason_code == "CATCH_ALL_BLOCKED"


def test_catch_all_allowed_when_configured(firewall, config):
    config.update(allow_catch_all=True)
    assert firewall.evaluate(make_event(smtp_status=SmtpStatus.CATCH_ALL)).approved


@pytest.mark.parametrize("domain", ["competitor.io", "blocked-corp.com", "eu.competitor.io"])
def test_dnc_domains_blocked(firewall, domain):
    event = make_event(domain=domain, contact_email=f"jo@{domain}")
    assert firewall.evaluate(event).reason_code == "DNC_DOMAIN_BLOCKED"


def test_dnc_checks_email_domain_too(firewall):
    event = make_event(contact_email="jo@competitor.io")
    assert firewall.evaluate(event).reason_code == "DNC_DOMAIN_BLOCKED"


def test_dnc_does_not_match_lookalike_suffix():
    assert not is_dnc_domain("notcompetitor.io", ["competitor.io"])


@pytest.mark.parametrize(
    "local",
    ["info", "admin", "support", "abuse", "noreply", "sales",
     "no-reply", "sales-team", "info+promo", "support2", "INFO"],
)
def test_role_traps_blocked(firewall, local):
    event = make_event(contact_email=f"{local}@acme.example")
    assert firewall.evaluate(event).reason_code == "ROLE_TRAP_BLOCKED"


@pytest.mark.parametrize("local", ["infante", "salesh", "adminah", "jordan.info"])
def test_real_names_are_not_role_traps(local):
    assert not is_role_address(f"{local}@acme.example", SystemConfig().blocked_role_prefixes)


# ---------------------------------------------------------------------- cooldown


def test_domain_cooldown_blocks_second_send(firewall):
    assert firewall.dispatch(make_event()).approved
    second = make_event(contact_email="casey@acme.example")
    assert firewall.dispatch(second).reason_code == "DOMAIN_COOLDOWN_ACTIVE"


def test_domain_cooldown_expires_after_90_days(firewall, clock):
    assert firewall.dispatch(make_event()).approved
    clock.now += 89 * 86_400
    assert firewall.evaluate(make_event()).reason_code == "DOMAIN_COOLDOWN_ACTIVE"
    clock.now += 2 * 86_400
    assert firewall.evaluate(make_event()).approved


def test_blocked_lead_does_not_start_cooldown(firewall, ledger):
    firewall.dispatch(make_event(intent_score=10))
    assert ledger.cooldown_count(90) == 0
    assert firewall.dispatch(make_event()).approved


def test_cooldown_survives_restart(ledger, config, tmp_path):
    ComplianceFirewall(ledger, config, tmp_path).dispatch(make_event())
    restarted = ComplianceFirewall(ledger, config, tmp_path)
    assert restarted.evaluate(make_event()).reason_code == "DOMAIN_COOLDOWN_ACTIVE"
    assert restarted.sends_in_window() == 1


# ------------------------------------------------------- DNS, reputation, routing


@pytest.mark.parametrize("record", ["spf_ok", "dkim_ok", "dmarc_ok"])
def test_missing_dns_record_isolates_inbox(firewall, ledger, config, record):
    ledger.update_inbox(INBOXES[0], **{record: False})
    nodes = ledger.refresh_inbox_health(config.get())
    assert nodes[0].status is InboxStatus.ISOLATED_DNS
    verdict = firewall.evaluate(make_event())
    assert verdict.assigned_inbox != INBOXES[0]
    assert f"DNS_ISOLATED:{INBOXES[0]}" in verdict.active_breakers


@pytest.mark.parametrize(
    "bounce,spam,tripped",
    [(2.0, 0.0, False), (2.1, 0.0, True), (0.0, 0.3, False), (0.0, 0.31, True)],
)
def test_reputation_circuit_breakers(ledger, config, bounce, spam, tripped):
    ledger.set_reputation(INBOXES[0], bounce, spam)
    node = ledger.refresh_inbox_health(config.get())[0]
    assert (node.status is InboxStatus.TRIPPED_REPUTATION) is tripped


def test_blacklisted_inbox_is_tripped(ledger, config):
    ledger.update_inbox(INBOXES[0], blacklisted=True)
    node = ledger.refresh_inbox_health(config.get())[0]
    assert node.status is InboxStatus.TRIPPED_REPUTATION
    assert node.health_score <= 40


def test_delivery_outcomes_move_rates(ledger):
    for _ in range(20):
        ledger.record_delivery_outcome(INBOXES[0], bounced=True)
    assert ledger.get_inbox(INBOXES[0]).bounce_rate_pct > 2.0


def test_failover_to_only_healthy_inbox(firewall, ledger):
    for inbox_id in INBOXES[:3]:
        ledger.update_inbox(inbox_id, dmarc_ok=False)
    assert firewall.dispatch(make_event()).assigned_inbox == INBOXES[3]


def test_traffic_rotates_across_inboxes(firewall):
    used = {firewall.dispatch(lead(i)).assigned_inbox for i in range(20)}
    assert used == set(INBOXES)


def test_capped_inbox_is_skipped(firewall, ledger):
    for node in ledger.list_inboxes()[:3]:
        ledger.update_inbox(node.inbox_id, daily_sent=node.daily_warmup_cap)
    assert firewall.evaluate(make_event()).assigned_inbox == INBOXES[3]


def test_pool_exhausted(firewall, ledger):
    for node in ledger.list_inboxes():
        ledger.update_inbox(node.inbox_id, daily_sent=node.daily_warmup_cap)
    verdict = firewall.evaluate(make_event())
    assert verdict.reason_code == "INBOX_POOL_EXHAUSTED"
    assert verdict.assigned_inbox is None


def test_velocity_limiter_slides(firewall, clock):
    assert all(firewall.dispatch(lead(i)).approved for i in range(20))
    assert firewall.dispatch(lead(20)).reason_code == "VELOCITY_LIMIT_EXCEEDED"
    clock.now += 60.1
    assert firewall.dispatch(lead(21)).approved


# ------------------------------------------------------------- pause and latency


def test_global_pause_blocks_first(firewall, config):
    config.update(global_pause=True)
    verdict = firewall.evaluate(make_event(intent_score=0))
    assert verdict.reason_code == "GLOBAL_PAUSE_ACTIVE"
    assert "GLOBAL_PAUSE" in verdict.active_breakers


def test_pause_file_blocks_dispatch(firewall, tmp_path):
    pause_file(tmp_path, "dispatch_router").write_text("x")
    assert firewall.evaluate(make_event()).reason_code == "WORKER_PAUSED"


def test_pure_rules_run_under_one_millisecond(ledger):
    snapshot = FirewallSnapshot(config=SystemConfig(), inboxes=ledger.list_inboxes())
    event = make_event()
    timings = []
    for _ in range(200):
        started = time.perf_counter()
        evaluate_rules(event, snapshot)
        timings.append(time.perf_counter() - started)
    assert statistics.median(timings) < 0.001


def test_full_firewall_check_is_fast(firewall):
    timings = [firewall.evaluate(make_event()).checked_in_ms for _ in range(100)]
    assert statistics.median(timings) < 5.0


def test_rules_are_deterministic(ledger):
    snapshot = FirewallSnapshot(config=SystemConfig(), inboxes=ledger.list_inboxes())
    first = evaluate_rules(make_event(), snapshot)
    assert all(evaluate_rules(make_event(), snapshot) == first for _ in range(20))


# --------------------------------------------------------------------- waterfall


def run_waterfall(a, b, smtp):
    enricher = WaterfallEnricher(a, b, smtp)
    return enricher, enricher.enrich(make_event(contact_email=None))


def test_tier_a_hit_short_circuits():
    b = Scripted(SmtpStatus.VALID)
    enricher, event = run_waterfall(Scripted(SmtpStatus.VALID), b, Scripted())
    assert event.enrichment_source is EnrichmentSource.PROVIDER_A
    assert b.calls == 0 and enricher.stats()["tier_a_hits"] == 1


@pytest.mark.parametrize("first", [None, SmtpStatus.CATCH_ALL])
def test_tier_b_covers_miss_or_catch_all(first):
    enricher, event = run_waterfall(Scripted(first), Scripted(SmtpStatus.VALID), Scripted())
    assert event.enrichment_source is EnrichmentSource.PROVIDER_B
    assert enricher.stats()["tier_b_hits"] == 1


def test_smtp_tier_is_last_resort():
    enricher, event = run_waterfall(Scripted(), Scripted(), Scripted(SmtpStatus.VALID))
    assert event.enrichment_source is EnrichmentSource.SMTP_PATTERN
    assert enricher.stats()["smtp_hits"] == 1


def test_all_miss_is_unverified(firewall):
    enricher, event = run_waterfall(Scripted(), Scripted(), Scripted())
    assert event.enrichment_source is EnrichmentSource.UNVERIFIED
    assert event.contact_email is None
    assert enricher.stats()["rejected_unverified"] == 1
    assert firewall.evaluate(event).reason_code == "ENRICHMENT_UNVERIFIED"


def test_catch_all_only_is_kept_then_blocked(firewall):
    enricher, event = run_waterfall(Scripted(SmtpStatus.CATCH_ALL), Scripted(), Scripted())
    assert event.smtp_status is SmtpStatus.CATCH_ALL
    assert enricher.stats()["catch_all_fallbacks"] == 1
    assert firewall.evaluate(event).reason_code == "CATCH_ALL_BLOCKED"


def test_provider_outage_falls_through():
    enricher, event = run_waterfall(Scripted(error=True), Scripted(SmtpStatus.VALID), Scripted())
    assert event.enrichment_source is EnrichmentSource.PROVIDER_B
    assert enricher.stats()["provider_errors"] == 1


def test_simulated_waterfall_is_deterministic_and_balanced():
    generator = SignalGenerator(seed=7)
    events = [generator.next_event() for _ in range(300)]
    first, second = WaterfallEnricher(), WaterfallEnricher()
    assert [first.enrich(e).contact_email for e in events] == [
        second.enrich(e).contact_email for e in events
    ]
    stats = first.stats()
    parts = ("tier_a_hits", "tier_b_hits", "smtp_hits", "catch_all_fallbacks", "rejected_unverified")
    assert sum(stats[p] for p in parts) == stats["total"] == 300
    assert all(stats[p] > 0 for p in parts)


@pytest.mark.parametrize(
    "name,expected",
    [("Jordan Hayes", "jordan@acme.example"), ("Zoë O'Brien", "zoe@acme.example"), ("!!!", None)],
)
def test_email_pattern(name, expected):
    assert pattern_email(name, "acme.example") == expected


# ----------------------------------------------------------------------- workers


class Flaky(BaseWorker):
    name = "flaky"

    def __init__(self, failures, **kwargs):
        super().__init__(**kwargs)
        self.failures, self.recovered = failures, threading.Event()

    def tick(self):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("boom")
        self.recovered.set()
        return True


def test_backoff_doubles_and_caps(ledger, config, tmp_path):
    worker = Flaky(0, ledger=ledger, config_manager=config, runtime_dir=tmp_path)
    assert [worker.backoff_delay(n) for n in range(1, 8)] == [1, 2, 4, 8, 16, 16, 16]


def test_worker_recovers_from_crashes(ledger, config, tmp_path):
    worker = Flaky(3, ledger=ledger, config_manager=config, runtime_dir=tmp_path,
                   interval=0.01, backoff_base=0.01)
    worker.start()
    assert worker.recovered.wait(5)
    worker.stop_event.set()
    worker.join()
    assert worker.error_count == 3 and worker.consecutive_errors == 0
    assert not worker.is_alive() and worker.status is WorkerStatus.STOPPED
    assert ledger.heartbeat_history("flaky")


def test_shutdown_interrupts_long_backoff(ledger, config, tmp_path):
    worker = Flaky(99, ledger=ledger, config_manager=config, runtime_dir=tmp_path,
                   backoff_base=16)
    worker.start()
    time.sleep(0.1)
    started = time.monotonic()
    worker.stop_event.set()
    worker.join()
    assert not worker.is_alive() and time.monotonic() - started < 2


def test_failed_item_is_retried_then_dropped(ledger, config, tmp_path):
    import queue

    class Broken(QueueWorker):
        def process(self, event):
            raise RuntimeError("bad item")

    inbound = queue.Queue()
    inbound.put(make_event())
    worker = Broken(inbound, ledger=ledger, config_manager=config, runtime_dir=tmp_path)
    for _ in range(3):
        worker.run_once()
    assert worker.error_count == 3 and worker.dropped_count == 1


def make_supervisor(ledger, config, firewall, tmp_path):
    return WorkerSupervisor(ledger, config, firewall, WaterfallEnricher(), tmp_path)


def test_supervisor_starts_four_and_stops_cleanly(ledger, config, firewall, tmp_path):
    supervisor = make_supervisor(ledger, config, firewall, tmp_path)
    supervisor.start()
    assert supervisor.active_count() == 4
    supervisor.stop()
    assert supervisor.active_count() == 0
    assert supervisor.ensure_alive() == []


def test_supervisor_restarts_dead_thread(ledger, config, firewall, tmp_path):
    supervisor = make_supervisor(ledger, config, firewall, tmp_path)
    supervisor.running = True
    restarted = supervisor.ensure_alive()
    supervisor.stop()
    assert len(restarted) == 4 and all(w.restart_count == 1 for w in supervisor.workers)


def test_pipeline_end_to_end(ledger, config, firewall, tmp_path):
    supervisor = make_supervisor(ledger, config, firewall, tmp_path)
    supervisor.radar.generator = SignalGenerator(seed=1)
    for _ in range(25):
        assert supervisor.radar.tick()
    for _ in range(25):
        supervisor.enricher_worker.tick()
    for _ in range(25):
        supervisor.dispatcher.tick()
    assert len(ledger.recent_decisions(100)) == 25
    assert any(d["approved"] for d in ledger.recent_decisions(100))


def test_paused_worker_does_not_consume(ledger, config, firewall, tmp_path):
    supervisor = make_supervisor(ledger, config, firewall, tmp_path)
    supervisor.dispatch_queue.put(make_event())
    config.update(global_pause=True)
    supervisor.dispatcher.run_once()
    assert supervisor.dispatcher.status is WorkerStatus.PAUSED
    assert supervisor.dispatch_queue.qsize() == 1
    supervisor.watchdog.run_once()
    assert supervisor.watchdog.status is WorkerStatus.RUNNING


def test_watchdog_isolates_and_restores(ledger, config, tmp_path):
    watchdog = DnsReputationWatchdogWorker(
        ledger=ledger, config_manager=config, runtime_dir=tmp_path
    )
    ledger.update_inbox(INBOXES[1], spf_ok=False)
    watchdog.tick()
    assert watchdog.isolated == {INBOXES[1]}
    ledger.update_inbox(INBOXES[1], spf_ok=True)
    watchdog.tick()
    assert watchdog.isolated == set()


def test_dispatcher_records_simulated_bounce(ledger, config, firewall, tmp_path):
    import queue

    worker = DispatchRouterWorker(
        queue.Queue(), firewall, rng=random.Random(0), bounce_probability=1.0,
        complaint_probability=0.0, ledger=ledger, config_manager=config, runtime_dir=tmp_path,
    )
    before = {n.inbox_id: n.bounce_rate_pct for n in ledger.list_inboxes()}
    inbox = worker.route(make_event()).assigned_inbox
    assert ledger.get_inbox(inbox).daily_sent == 1
    assert ledger.get_inbox(inbox).bounce_rate_pct > before[inbox]


def test_intent_score_decays_with_age():
    fresh = compute_intent_score(TriggerType.FUNDING_ROUND, 1, 70)
    old = compute_intent_score(TriggerType.FUNDING_ROUND, 60, 70)
    assert 0 <= old < fresh <= 100


def test_generator_only_uses_reserved_domains():
    generator = SignalGenerator(seed=3)
    assert all(generator.next_event().domain.endswith(".example") for _ in range(100))


# --------------------------------------------------------------------------- API


def inject(client, **body):
    response = client.post("/api/v1/events/inject", json=body)
    assert response.status_code == 200, response.text
    return response.json()["verdict"]


def test_health_endpoint(client):
    body = client.get("/health").json()
    assert body["db_ok"] is True and body["healthy_inboxes"] == 4
    assert body["journal_mode"] == "wal" and body["status"] == "ok"


def test_lifespan_starts_and_stops_workers(tmp_path):
    app = create_app(runtime_dir=tmp_path)
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["active_workers"] == 6
        supervisor = app.state.engine.supervisor
    assert supervisor.active_count() == 0


@pytest.mark.parametrize("path", ["/api/v1/workers", "/api/v1/inboxes"])
def test_list_endpoints_return_four_items(client, path):
    assert len(client.get(path).json()) == (6 if 'workers' in path else 4)


def test_waterfall_stats_endpoint(client):
    inject(client, run_waterfall=True)
    body = client.get("/api/v1/waterfall/stats").json()
    assert body["total"] == 1 and "tier_a_rate_pct" in body


@pytest.mark.parametrize(
    "body,reason",
    [
        ({"signal_age_hours": 72}, "STALE_SIGNAL_EXPIRED"),
        ({"intent_score": 20}, "LOW_INTENT_SCORE"),
        ({"smtp_status": "CATCH_ALL"}, "CATCH_ALL_BLOCKED"),
        ({"domain": "competitor.io", "contact_email": "info@competitor.io"}, "DNC_DOMAIN_BLOCKED"),
        ({"contact_email": "info@injected-test.example"}, "ROLE_TRAP_BLOCKED"),
        ({"enrichment_source": "UNVERIFIED"}, "ENRICHMENT_UNVERIFIED"),
    ],
)
def test_injected_traps_are_blocked_and_audited(client, body, reason):
    assert inject(client, **body)["reason_code"] == reason
    row = client.get("/api/v1/audit?limit=1").json()[0]
    assert row["reason_code"] == reason and row["approved"] is False
    assert {"trigger_type", "enrichment_source", "assigned_inbox", "latency_ms"} <= row.keys()


def test_inject_approved_then_cooldown(client):
    first = inject(client)
    assert first["approved"] and first["assigned_inbox"] in INBOXES
    assert inject(client)["reason_code"] == "DOMAIN_COOLDOWN_ACTIVE"
    assert client.get("/api/v1/guardrails/status").json()["domains_in_cooldown"] == 1


@pytest.mark.parametrize("body", [{"intent_score": 500}, {"domain": "bad"}, {"unknown": 1}])
def test_inject_validation_errors(client, body):
    assert client.post("/api/v1/events/inject", json=body).status_code == 422


@pytest.mark.parametrize("query", ["limit=0", "limit=9999", "limit=abc"])
def test_audit_limit_is_validated(client, query):
    assert client.get(f"/api/v1/audit?{query}").status_code == 422


def test_chaos_break_dns_reroutes_and_repairs(client):
    victim = inject(client, domain="one.example")["assigned_inbox"]
    response = client.post(f"/api/v1/control/break-dns/{victim}")
    broken = {n["inbox_id"]: n for n in response.json()["inboxes"]}[victim]
    assert broken["status"] == "ISOLATED_DNS" and broken["dmarc_ok"] is False
    for i in range(8):
        assert inject(client, domain=f"after{i}.example")["assigned_inbox"] != victim
    client.post("/api/v1/control/resume", json={"repair_inbox_id": victim})
    assert client.get("/health").json()["healthy_inboxes"] == 4


@pytest.mark.parametrize("url,code", [
    ("/api/v1/control/break-dns/nobody@nowhere.example", 404),
    ("/api/v1/control/break-dns/alex@try-relay.io?record=mx", 422),
])
def test_break_dns_errors(client, url, code):
    assert client.post(url).status_code == code


def test_global_pause_and_resume(client):
    status = client.post("/api/v1/control/pause").json()
    assert "GLOBAL_PAUSE" in status["active_breakers"]
    assert inject(client)["reason_code"] == "GLOBAL_PAUSE_ACTIVE"
    client.post("/api/v1/control/resume")
    assert inject(client)["approved"]


def test_worker_pause_creates_and_removes_file(client, tmp_path):
    client.post("/api/v1/control/pause", json={"worker": "dispatch_router"})
    assert (tmp_path / "PAUSE_DISPATCH_ROUTER.txt").exists()
    assert inject(client)["reason_code"] == "WORKER_PAUSED"
    client.post("/api/v1/control/resume", json={"worker": "dispatch_router"})
    assert not (tmp_path / "PAUSE_DISPATCH_ROUTER.txt").exists()


def test_pause_unknown_worker_is_rejected(client):
    response = client.post("/api/v1/control/pause", json={"worker": "../../etc"})
    assert response.status_code == 404


def test_websocket_telemetry_streams(client):
    with client.websocket_connect("/ws/telemetry") as socket:
        first, second = socket.receive_json(), socket.receive_json()
    assert {"workers", "inboxes", "waterfall", "decisions", "timestamp"} <= first.keys()
    assert second["timestamp"] > first["timestamp"]


def test_swagger_docs_available(client):
    assert client.get("/docs").status_code == 200
