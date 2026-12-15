FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

RUN groupadd --gid 1000 relayguard && useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin relayguard && mkdir -p /app/relayguard_data && chown -R relayguard:relayguard /app

COPY --chown=relayguard:relayguard relayguard/ /app/relayguard/
COPY --chown=relayguard:relayguard run.py /app/run.py

# All runtime state (ledger, config, angle weights, pause files) lives on the mounted volume.
# The container must listen on all interfaces; docker-compose.yml publishes the port on host loopback only.
ENV RELAYGUARD_HOME=/app/relayguard_data \
    RELAYGUARD_HOST=0.0.0.0

USER relayguard
VOLUME ["/app/relayguard_data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["python", "run.py", "--port", "8000"]
