"""RelayGuard - Autonomous Signal-to-Meeting & Outbound Infrastructure Engine.

All data handled by this package is synthetic. Nothing is ever sent over the
network: enrichment, DNS records and inbox telemetry are deterministic or
randomised simulations.
"""

from relayguard.models import (
    BuyingSignalEvent,
    ComplianceVerdict,
    EnrichmentSource,
    InboxNode,
    InboxStatus,
    ReasonCode,
    SmtpStatus,
    SystemConfig,
    TriggerType,
    WorkerHeartbeat,
    WorkerStatus,
)

__version__ = "0.1.0"

__all__ = [
    "BuyingSignalEvent",
    "ComplianceVerdict",
    "EnrichmentSource",
    "InboxNode",
    "InboxStatus",
    "ReasonCode",
    "SmtpStatus",
    "SystemConfig",
    "TriggerType",
    "WorkerHeartbeat",
    "WorkerStatus",
    "__version__",
]
