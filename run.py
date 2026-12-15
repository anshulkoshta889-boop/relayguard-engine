"""RelayGuard CLI entrypoint: ``python run.py [--fresh] [--port 8000] [--simulate-replies]``."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import uvicorn

from relayguard.ai_council import WEIGHTS_NAME
from relayguard.ai_router import AIRouter
from relayguard.api import CONFIG_NAME, create_app
from relayguard.chatops import CHAT_ENV, TOKEN_ENV
from relayguard.storage import DEFAULT_DB_NAME, Ledger

# RELAYGUARD_HOME relocates all runtime state (ledger, config, weights, pause files);
# the Docker image points it at the mounted volume. RELAYGUARD_HOST defaults to
# loopback because the control endpoints are unauthenticated.
ROOT = Path(os.environ.get("RELAYGUARD_HOME", "").strip() or Path(__file__).resolve().parent)
HOST = os.environ.get("RELAYGUARD_HOST", "").strip() or "127.0.0.1"


def reset_state(root: Path) -> None:
    """Delete the ledger, config, angle weights and pause files."""
    Ledger.remove_files(root / DEFAULT_DB_NAME)
    (root / CONFIG_NAME).unlink(missing_ok=True)
    (root / WEIGHTS_NAME).unlink(missing_ok=True)
    (root / f"{WEIGHTS_NAME}.tmp").unlink(missing_ok=True)
    for path in root.glob("PAUSE_*.txt"):
        path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the RelayGuard engine.")
    parser.add_argument("--fresh", action="store_true", help="reset all local state")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--simulate-replies",
        action="store_true",
        help="demo mode: synthetic prospects occasionally answer the synthetic sends",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        reset_state(ROOT)
    if args.simulate_replies:
        os.environ["RELAYGUARD_SIMULATE_REPLIES"] = "1"
    print(f"RelayGuard on http://{HOST}:{args.port}  (Swagger UI: /docs)")
    router = AIRouter.from_env()
    print(f"AI mode: {router.mode} (tiers: {' > '.join(router.tiers)})")
    chatops_on = bool(os.environ.get(TOKEN_ENV, "").strip() and os.environ.get(CHAT_ENV, "").strip())
    print(f"Telegram ChatOps: {'enabled' if chatops_on else 'off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)'}")
    uvicorn.run(create_app(runtime_dir=ROOT, ai_router=router), host=HOST, port=args.port)


if __name__ == "__main__":
    main()
