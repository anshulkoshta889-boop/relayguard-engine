# RelayGuard

**Autonomous Signal-to-Meeting & Outbound Infrastructure Engine**

RelayGuard turns buying signals (funding rounds, leadership hires, job postings, stack changes) into booked meetings while protecting the one asset outbound teams cannot rebuild: sender reputation. A supervised swarm of workers finds signals, verifies contacts through an enrichment waterfall, and routes every send through a compliance firewall that can say no. Replies are classified and answered through a human-in-the-loop co-pilot, and an AI Council reweights outreach angles from campaign results.

All lead data in this repository is synthetic (domains use the reserved `.example` TLD).

## Mission Control

Open <http://localhost:8000/> for a dark-mode control room served by the engine itself: pure HTML5, Tailwind via CDN and vanilla JS, with no Node or npm build step.

- Live WebSocket telemetry with a `LIVE` / `RECONNECTING` status pill and automatic REST fallback.
- Four KPI cards: healthy sending pool, waterfall verification hit rate, firewall state (`ACTIVE`, `CIRCUIT TRIPPED`, `GLOBAL PAUSE`), and pending co-pilot approvals with the AI Council regime.
- A one-click demo bar: inject a DNC / spam-trap lead (blocked in red), inject a high-intent funding lead (passes in green), simulate a hot prospect reply, break DMARC on the first inbox and watch it get isolated, run the AI Council angle audit, and global pause / resume.
- Four live panels: inbox rotation pool, reply co-pilot queue with one-click **Approve Option 1 / 2**, worker health with council angle weights (0.25x to 1.25x), and the real-time firewall audit ledger.

## Architecture

```mermaid
flowchart LR
    UI["Mission Control UI<br/>GET /"] -- "REST" --> API
    UI == "WS /ws/telemetry" ==> API

    subgraph Engine["RelayGuard engine (one process)"]
        API["FastAPI control plane"]
        SUP["Worker supervisor<br/>heartbeats, backoff, auto-restart"]
        LEDGER[("Ledger<br/>audit, inboxes, replies")]
        CFG["Config manager"]
        FW["Compliance firewall<br/>DNC, role traps, cooldowns,<br/>rate limit, circuit breakers"]
        COP["Reply co-pilot"]
        COUNCIL["AI Council"]
        ROUTER["AI router<br/>tiered providers"]

        subgraph Swarm["Supervised workers"]
            RADAR["signal_radar"] --> Q1(["queue"]) --> ENR["waterfall_enricher"] --> Q2(["queue"]) --> DISP["dispatch_router"]
            WD["dns_watchdog"]
            RC["reply_copilot"]
            CW["ai_council"]
        end

        API --> SUP
        API --> LEDGER
        API --> COP
        API --> COUNCIL
        DISP --> FW --> LEDGER
        FW --> CFG
        WD --> LEDGER
        WD -. "restarts dead workers" .-> SUP
        RC --> COP --> ROUTER
        CW --> COUNCIL --> ROUTER
        COUNCIL -. "angle weights" .-> RADAR
    end

    COP -. "hot lead alerts" .-> TG["Telegram ChatOps (optional)"]
    ROUTER -.-> LLM["Gemini / OpenRouter (optional)"]
```

## Engineering highlights

- **Compliance before volume.** Every send passes the firewall: DNC domains, role-account traps, domain cooldowns, a send-rate window and circuit breakers. Every decision, allowed or blocked, lands in an audit ledger.
- **Self-healing worker swarm.** Each worker is a supervised thread with exception isolation, exponential backoff (1s up to 16s), heartbeats, and a watchdog that restarts any thread that dies.
- **Safety workers never sleep.** During a global pause the DNS watchdog and reply co-pilot keep running, because they only make things safer and opt-outs must still be honoured.
- **Inbox rotation with automatic isolation.** SPF, DKIM and DMARC failures or reputation trips isolate an inbox while traffic shifts to healthy ones; repair restores it.
- **Bounded, back-pressured pipeline.** Fixed-size queues, per-item retry before drop, and shutdown-aware puts.
- **Human in the loop.** Replies are classified, two drafts are generated, and nothing is sent until an operator approves an option.
- **Closed-loop optimisation.** The AI Council proposes angle weights, validates them, and the signal generator samples angles using the approved weights.
- **Zero-build UI and a typed API.** Pydantic request models with `extra="forbid"`, OpenAPI docs at `/docs`, and a single-file dashboard.

## Quickstart

### Docker (one command)

```bash
mkdir -p relayguard_data
docker compose up --build
```

Then open <http://localhost:8000/>. State persists in `./relayguard_data`. The container runs as a non-root user (uid 1000), so on Linux make sure that directory is writable by it (`sudo chown 1000:1000 relayguard_data`) if the engine cannot create its files.

Optional keys: `cp .env.example .env` and fill in what you need. The stack starts without a `.env` file.

### Local

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py                    # add --fresh to reset state, --simulate-replies for demo replies
```

Run the test suite with `pytest`.

> **Security note.** The control endpoints (`/api/v1/control/*`, `/api/v1/events/inject`, reply approval) are unauthenticated. `python run.py` binds to `127.0.0.1`, and `docker-compose.yml` publishes the port on host loopback only. Do not expose this service to a network without an authenticating proxy in front of it.

## API

Interactive docs are served at `/docs`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Mission Control dashboard |
| `GET` | `/health` | Liveness, uptime, DB state, active workers, healthy inboxes |
| `GET` | `/api/v1/workers` | Worker heartbeats |
| `GET` | `/api/v1/inboxes` | Inbox pool health (SPF/DKIM/DMARC, reputation) |
| `GET` | `/api/v1/waterfall/stats` | Enrichment waterfall statistics |
| `GET` | `/api/v1/guardrails/status` | Breakers, paused workers, DNC and cooldown counts, active config |
| `GET` | `/api/v1/audit?limit=50` | Recent firewall decisions |
| `POST` | `/api/v1/control/pause` | Global pause, or one worker via `{"worker": "..."}` |
| `POST` | `/api/v1/control/resume` | Resume, or restore DNS with `{"repair_inbox_id": "..."}` |
| `POST` | `/api/v1/control/break-dns/{inbox_id}?record=dmarc` | Chaos: fail `spf`, `dkim` or `dmarc` on an inbox |
| `POST` | `/api/v1/events/inject` | Inject a custom lead through the firewall |
| `POST` | `/api/v1/replies/ingest` | Submit a prospect reply (webhook or operator) |
| `GET` | `/api/v1/replies/pending?limit=50` | Replies awaiting approval |
| `GET` | `/api/v1/replies?limit=50` | All replies |
| `GET` | `/api/v1/replies/{reply_id}` | Reply detail with drafts |
| `POST` | `/api/v1/replies/{reply_id}/approve` | Approve draft option 1 or 2, optionally edited |
| `POST` | `/api/v1/replies/{reply_id}/reject` | Reject a reply |
| `POST` | `/api/v1/council/run` | Run the AI Council now (`{"dry_run": true}` to preview) |
| `GET` | `/api/v1/council/weights` | Current angle weights and council status |
| `WS` | `/ws/telemetry` | Telemetry frame every second: workers, inboxes, waterfall, latest decisions |

## Configuration

Everything is optional. Copy `.env.example` to `.env` (Docker Compose reads it automatically) or export the variables before `python run.py`.

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | Enables the Gemini tier of the AI router |
| `OPENROUTER_API_KEY` | Enables the OpenRouter tier of the AI router |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Enable Telegram ChatOps (both required) |
| `RELAYGUARD_SIMULATE_REPLIES` | `1` for demo mode: synthetic prospects answer synthetic sends |
| `RELAYGUARD_COUNCIL_INTERVAL_SEC` | Seconds between scheduled council runs (default 300) |
| `RELAYGUARD_HOME` | Directory for the ledger, config, weights and pause files (Docker sets `/app/relayguard_data`) |
| `RELAYGUARD_HOST` | Bind address (default `127.0.0.1`; the Docker image sets `0.0.0.0`) |

The startup banner prints the active AI mode and tier order, and whether Telegram ChatOps is enabled.

## Project layout

```
relayguard/
  api.py            FastAPI app, REST and WebSocket control plane, GET /
  workers.py        Worker swarm and self-healing supervisor
  static/index.html Mission Control dashboard
run.py              CLI entrypoint
Dockerfile          Slim Python 3.11 image, non-root, healthcheck
docker-compose.yml  One-command stack with a persistent data volume
tests/              pytest suite
```
