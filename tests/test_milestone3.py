"""Milestone 3: Mission Control UI, Docker packaging, and M1/M2 regression checks."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from relayguard.api import INDEX_FILE, create_app

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE = ROOT / "docker-compose.yml"
ENV_EXAMPLE = ROOT / ".env.example"
ENV_KEYS = (
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)

# Every route template the dashboard talks to (the break-dns path is built in JS).
UI_ENDPOINTS = [
    "/ws/telemetry",
    "/health",
    "/api/v1/workers",
    "/api/v1/inboxes",
    "/api/v1/waterfall/stats",
    "/api/v1/guardrails/status",
    "/api/v1/audit",
    "/api/v1/control/pause",
    "/api/v1/control/resume",
    "/api/v1/control/break-dns/",
    "/api/v1/events/inject",
    "/api/v1/replies/ingest",
    "/api/v1/replies/pending",
    "/api/v1/replies/",
    "/api/v1/council/run",
    "/api/v1/council/weights",
]
APP_ROUTE_TEMPLATES = [
    "/ws/telemetry",
    "/health",
    "/api/v1/workers",
    "/api/v1/inboxes",
    "/api/v1/waterfall/stats",
    "/api/v1/guardrails/status",
    "/api/v1/audit",
    "/api/v1/control/pause",
    "/api/v1/control/resume",
    "/api/v1/control/break-dns/{inbox_id}",
    "/api/v1/events/inject",
    "/api/v1/replies/ingest",
    "/api/v1/replies/pending",
    "/api/v1/replies/{reply_id}",
    "/api/v1/replies/{reply_id}/approve",
    "/api/v1/replies/{reply_id}/reject",
    "/api/v1/council/run",
    "/api/v1/council/weights",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests off the network and away from the developer's real keys."""
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("RELAYGUARD_SIMULATE_REPLIES", raising=False)


@pytest.fixture
def html() -> str:
    return _read(INDEX_FILE)


@pytest.fixture
def static_client(tmp_path: Path) -> TestClient:
    """No lifespan: serves GET / without starting the engine."""
    return TestClient(create_app(runtime_dir=tmp_path, start_workers=False))


@pytest.fixture
def live_client(tmp_path: Path):
    app = create_app(
        db_path=tmp_path / "m3.db",
        config_path=tmp_path / "m3_config.json",
        runtime_dir=tmp_path,
        start_workers=False,
        telemetry_interval=0.05,
        enable_chatops=False,
    )
    with TestClient(app) as client:
        yield client


# ----------------------------------------------------------------- GET /


def test_root_serves_html_200(static_client: TestClient) -> None:
    response = static_client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")


def test_root_is_mission_control(static_client: TestClient) -> None:
    body = static_client.get("/").text
    assert "<!DOCTYPE html>" in body
    assert "RelayGuard" in body
    assert "Mission Control" in body


def test_root_matches_static_file(static_client: TestClient) -> None:
    assert INDEX_FILE.is_file()
    assert static_client.get("/").content == INDEX_FILE.read_text(encoding='utf-8').encode('utf-8')


def test_root_is_not_cached_stale(static_client: TestClient) -> None:
    assert static_client.get("/").headers["cache-control"] == "no-cache"


def test_root_hidden_from_openapi_but_docs_remain(static_client: TestClient) -> None:
    schema = static_client.get("/openapi.json").json()
    assert "/" not in schema["paths"]
    assert "/health" in schema["paths"]
    assert static_client.get("/docs").status_code == 200


def test_root_rejects_post(static_client: TestClient) -> None:
    assert static_client.post("/").status_code == 405


# ------------------------------------------------------ UI content checks


def test_html_is_zero_build(html: str) -> None:
    assert "cdn.tailwindcss.com" in html
    assert "node_modules" not in html
    assert 'type="module"' not in html
    assert not re.search(r'<script[^>]+src="(?!https://cdn\.tailwindcss\.com)', html)


@pytest.mark.parametrize("endpoint", UI_ENDPOINTS)
def test_html_references_endpoint(html: str, endpoint: str) -> None:
    assert endpoint in html


@pytest.mark.parametrize("template", APP_ROUTE_TEMPLATES)
def test_ui_endpoints_exist_in_app(static_client: TestClient, template: str) -> None:
    paths = {getattr(route, "path", None) for route in static_client.app.routes}
    assert template in paths


def test_html_connection_states(html: str) -> None:
    assert "LIVE" in html
    assert "RECONNECTING" in html
    assert "new WebSocket(" in html


@pytest.mark.parametrize(
    "marker",
    [
        "info@competitor.io",
        "Inject Spam-Trap / DNC Lead",
        "Inject High-Intent Funding Lead",
        "Simulate Hot Prospect Reply",
        "Break DMARC on Inbox #1",
        "Run AI Council Angle Audit",
        "Global Pause",
        "Approve Option",
        "DNC_DOMAIN_BLOCKED",
        "ROLE_TRAP_BLOCKED",
    ],
)
def test_html_demo_controls(html: str, marker: str) -> None:
    assert marker in html


@pytest.mark.parametrize(
    "element_id",
    [
        "kpi-pool-value",
        "kpi-wf-value",
        "kpi-fw-value",
        "kpi-ai-value",
        "inbox-grid",
        "reply-list",
        "worker-list",
        "council-list",
        "audit-body",
        "live-pill",
    ],
)
def test_html_kpis_and_panels(html: str, element_id: str) -> None:
    assert f'id="{element_id}"' in html


def test_html_firewall_states(html: str) -> None:
    for state in ("ACTIVE", "CIRCUIT TRIPPED", "GLOBAL PAUSE"):
        assert state in html


def test_html_never_injects_data_as_markup(html: str) -> None:
    """Prospect replies are attacker-controlled text: render with textContent only."""
    assert "innerHTML" not in html
    assert "insertAdjacentHTML" not in html
    assert "document.write" not in html
    assert "eval(" not in html


# ------------------------------------------------------------ packaging


def test_dockerfile_base_and_port() -> None:
    text = _read(DOCKERFILE)
    assert re.search(r"^FROM python:3\.11-slim", text, re.M)
    assert re.search(r"^EXPOSE 8000\b", text, re.M)
    assert "COPY" in text and "relayguard/" in text and "run.py" in text
    assert re.search(r"^CMD \[.*run\.py", text, re.M)


def test_dockerfile_runs_as_non_root() -> None:
    users = re.findall(r"^USER\s+(\S+)", _read(DOCKERFILE), re.M)
    assert users, "Dockerfile must set a USER"
    assert users[-1] not in {"root", "0"}


def test_dockerfile_healthcheck_hits_health() -> None:
    match = re.search(r"^HEALTHCHECK .*$", _read(DOCKERFILE), re.M)
    assert match is not None
    assert "/health" in match.group(0)


def test_dockerfile_state_lives_on_volume() -> None:
    text = _read(DOCKERFILE)
    assert "RELAYGUARD_HOME=/app/relayguard_data" in text
    assert "RELAYGUARD_HOST=0.0.0.0" in text


def test_compose_ports_volume_and_env_file() -> None:
    text = _read(COMPOSE)
    assert re.search(r"[\"']?(?:127\.0\.0\.1:)?8000:8000[\"']?", text)
    assert "./relayguard_data:/app/relayguard_data" in text
    assert ".env" in text
    assert "healthcheck" in text


def test_compose_is_valid_yaml() -> None:
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(_read(COMPOSE))
    service = data["services"]["relayguard"]
    assert service["build"] == "."
    assert "ports" in service and "volumes" in service


def test_env_example_lists_optional_keys_without_secrets() -> None:
    lines = [
        line.strip()
        for line in _read(ENV_EXAMPLE).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    values = dict(line.split("=", 1) for line in lines)
    for key in ENV_KEYS:
        assert key in values
        assert values[key] == "", f"{key} must ship empty"


def test_run_py_honours_home_and_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def load():
        spec = importlib.util.spec_from_file_location("relayguard_run_under_test", ROOT / "run.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.delenv("RELAYGUARD_HOME", raising=False)
    monkeypatch.delenv("RELAYGUARD_HOST", raising=False)
    default = load()
    assert default.HOST == "127.0.0.1"
    assert default.ROOT == ROOT

    monkeypatch.setenv("RELAYGUARD_HOME", str(tmp_path))
    monkeypatch.setenv("RELAYGUARD_HOST", "0.0.0.0")
    configured = load()
    assert configured.HOST == "0.0.0.0"
    assert configured.ROOT == tmp_path


def test_readme_documents_quickstart_and_api() -> None:
    text = _read(ROOT / "README.md")
    assert "```mermaid" in text
    assert "docker compose up" in text
    assert "python run.py" in text
    for path in ("/ws/telemetry", "/api/v1/events/inject", "/api/v1/council/run"):
        assert path in text


# ------------------------------------------- Milestone 1 + 2 still intact


def test_m1_health_and_lists(live_client: TestClient) -> None:
    health = live_client.get("/health").json()
    assert health["status"] in {"ok", "degraded"}
    assert health["db_ok"] is True
    assert isinstance(live_client.get("/api/v1/workers").json(), list)
    assert isinstance(live_client.get("/api/v1/inboxes").json(), list)
    assert isinstance(live_client.get("/api/v1/waterfall/stats").json(), dict)
    assert isinstance(live_client.get("/api/v1/audit?limit=5").json(), list)


def test_m1_guardrails_and_global_pause_roundtrip(live_client: TestClient) -> None:
    status = live_client.get("/api/v1/guardrails/status").json()
    assert "active_breakers" in status and "config" in status
    paused = live_client.post("/api/v1/control/pause", json={})
    assert paused.status_code == 200
    assert paused.json()["config"]["global_pause"] is True
    resumed = live_client.post("/api/v1/control/resume", json={})
    assert resumed.status_code == 200
    assert resumed.json()["config"]["global_pause"] is False


def test_m1_break_dns_validation(live_client: TestClient) -> None:
    assert live_client.post("/api/v1/control/break-dns/nobody@x.example?record=bogus").status_code == 422
    assert live_client.post("/api/v1/control/break-dns/nobody@x.example?record=dmarc").status_code == 404


def test_m1_inject_returns_event_and_verdict(live_client: TestClient) -> None:
    response = live_client.post("/api/v1/events/inject", json={})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"event", "verdict"}
    assert "approved" in body["verdict"]


def test_m1_inject_rejects_unknown_fields(live_client: TestClient) -> None:
    assert live_client.post("/api/v1/events/inject", json={"nope": 1}).status_code == 422


def test_m2_reply_endpoints(live_client: TestClient) -> None:
    assert isinstance(live_client.get("/api/v1/replies/pending").json(), list)
    assert isinstance(live_client.get("/api/v1/replies").json(), list)
    assert live_client.get("/api/v1/replies/does-not-exist").status_code == 404
    assert live_client.post("/api/v1/replies/ingest", json={"from_email": "a@b.example", "body": ""}).status_code == 422


def test_m2_ingest_reply_roundtrip(live_client: TestClient) -> None:
    response = live_client.post(
        "/api/v1/replies/ingest",
        json={
            "from_email": "jordan@prospect.example",
            "from_name": "Jordan",
            "subject": "Re: hello",
            "body": "Sounds interesting, can we talk Thursday?",
        },
    )
    assert response.status_code == 200
    assert "ai_mode" in response.json()


def test_m2_council_endpoints(live_client: TestClient) -> None:
    assert isinstance(live_client.get("/api/v1/council/weights").json(), dict)
    run = live_client.post("/api/v1/council/run", json={"dry_run": True})
    assert run.status_code == 200
    assert "status" in run.json()


def test_websocket_telemetry_frame(live_client: TestClient) -> None:
    with live_client.websocket_connect("/ws/telemetry") as socket:
        frame = socket.receive_json()
    assert {"timestamp", "workers", "inboxes", "waterfall", "decisions"} <= set(frame)
