"""MemLocket: Local-first, Vault-isolated & auditable memory engine."""

from memlocket.core.governance import GovernanceService
from memlocket.core.ingest import (
    ConsolidationEngine,
    EntityDraft,
    IngestOperation,
    IngestPlan,
    IngestResult,
    LinkDraft,
    PrefilterResult,
    gather_conflict_candidates,
    prefilter_turn,
)
from memlocket.core.models import (
    ContextPack,
    ContextPackReport,
    EntityRecord,
    MemoryItem,
    MemoryType,
    PrivacyLevel,
    MemoryStatus,
    RouteDecision,
)
from memlocket.core.vector import FastEmbedder, OpenAICompatEmbedder
from memlocket.factory import open_sdk
from memlocket.sdk import MemLocket

__all__ = [
    "MemLocket",
    "open_sdk",
    "MemoryItem",
    "EntityRecord",
    "MemoryType",
    "PrivacyLevel",
    "MemoryStatus",
    "RouteDecision",
    "FastEmbedder",
    "OpenAICompatEmbedder",
    "ContextPack",
    "ContextPackReport",
    "GovernanceService",
    "ConsolidationEngine",
    "PrefilterResult",
    "EntityDraft",
    "LinkDraft",
    "IngestOperation",
    "IngestPlan",
    "IngestResult",
    "gather_conflict_candidates",
    "prefilter_turn",
]
__version__ = "0.2.5"
