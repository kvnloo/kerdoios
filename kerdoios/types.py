from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .quota import QuotaState


ResourceType = Literal["llm", "gpu", "cpu", "vm", "service"]
PrivacyClass = Literal["public", "confidential", "local_only"]
ProvenanceKind = Literal["provider_claim", "public_benchmark", "hermes_benchmark", "observed_execution", "fixture"]

# Rivers inventory vocabulary. inventory/TAXONOMY.md is the prose for these sets.
OfferClass = Literal["A", "B", "C", "D", "E"]
OFFER_KINDS: dict[str, tuple[str, ...]] = {
    "A": ("A1", "A2", "A3", "A4", "A5"),
    "B": ("B1", "B2", "B3", "B4"),
    "C": ("C1", "C2"),
    "D": ("D1",),
    "E": ("E1", "E2"),
}
Window = Literal["minute", "hour", "five_hour", "day", "week", "month", "one_time", "none"]
WINDOW_SECONDS: dict[str, float | None] = {
    "minute": 60.0,
    "hour": 3600.0,
    "five_hour": 5 * 3600.0,
    "day": 86400.0,
    "week": 7 * 86400.0,
    "month": 30 * 86400.0,
    "one_time": None,
    "none": None,
}
ResetRule = Literal["fixed_utc", "rolling", "anchored", "on_expiry", "never", "unknown"]
MeterKind = Literal["burn_pace", "rate_limit_headers", "receipts", "provider_api", "manual", "none"]
AccessKind = Literal["api", "cli", "harness", "app_on_device", "browser", "owned"]
OfferStatus = Literal[
    "idea", "researched", "eligible", "signed_up", "keyed", "wired", "metered", "in_use", "blocked", "dead"
]
# Forward order of the lifecycle; blocked and dead sit outside it.
STATUS_ORDER: tuple[str, ...] = (
    "idea", "researched", "eligible", "signed_up", "keyed", "wired", "metered", "in_use",
)
GateOwner = Literal["kevin", "provider", "agent"]
TERMS_FLAGS: tuple[str, ...] = (
    "one_account_per_person",
    "no_commercial_use",
    "no_automation",
    "no_resale",
    "personal_use_only",
    "region_restricted",
    "trains_on_inputs",
)


class Mode(str, Enum):
    FREE = "free"
    CHEAP = "cheap"
    BALANCED = "balanced"
    FAST = "fast"
    MAX = "max"
    SCALE = "scale"
    PRIVATE = "private"


@dataclass(frozen=True)
class CapabilityProfile:
    reasoning: float = 0.5
    coding: float = 0.5
    tool_use: float = 0.5
    vision: float = 0.0
    provenance: ProvenanceKind = "provider_claim"


@dataclass(frozen=True)
class Capacity:
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    tokens_per_day: int | None = None
    concurrency: int = 1
    context_window: int = 8192
    cpu_cores: float | None = None
    ram_gb: float | None = None
    vram_gb: float | None = None


@dataclass(frozen=True)
class Economics:
    input_token_price: float | None = None
    output_token_price: float | None = None
    hourly_price: float = 0.0
    remaining_free_quota: float = 0.0
    remaining_credits: float = 0.0
    seconds_until_quota_reset: float | None = None
    seconds_until_credits_expire: float | None = None
    # Dimensional quota (rpm/rpd/tpm/tpd + provenance). The scalar fields above
    # stay for existing callers; this is the non-lossy picture.
    quota: "QuotaState | None" = None

    def marginal_cost_per_token(self) -> float:
        if self.remaining_free_quota > 0 or self.remaining_credits > 0:
            return 0.0
        inp = self.input_token_price
        out = self.output_token_price
        # Unset prices are unknown; callers must not treat this 0 as a free tier.
        return (0.0 if inp is None else inp) + (0.0 if out is None else out)

    def expiration_urgency(self) -> float:
        """Higher when free capacity is about to vanish. Permanent local stock is 1.0."""
        horizon = self.seconds_until_credits_expire or self.seconds_until_quota_reset
        free = self.remaining_free_quota + self.remaining_credits
        if free <= 0:
            return 1.0
        if horizon is None or horizon <= 0:
            return 1.0
        # remaining / time — invert so soon-to-expire ranks high
        days = max(horizon / 86400.0, 1e-6)
        return min(10.0, 1.0 + (free / days))


@dataclass(frozen=True)
class Telemetry:
    latency_p50_ms: float = 800.0
    latency_p95_ms: float = 2000.0
    failure_rate: float = 0.02
    availability: float = 0.99
    # Observed generation rate, not a provider admission limit.
    output_tok_s: float | None = None


@dataclass(frozen=True)
class ResourceOffer:
    id: str
    provider: str
    resource_type: ResourceType
    model: str | None
    local: bool
    capabilities: CapabilityProfile
    capacity: Capacity
    economics: Economics
    telemetry: Telemetry
    tools: tuple[str, ...] = ()
    privacy_ok: tuple[PrivacyClass, ...] = ("public", "confidential")
    source: str = "fixture"
    confidence: float = 0.5
    facts: OfferFacts | None = None  # set when the offer came from a ledger row

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuotaConstraint:
    """One scarce-resource budget (shared across MoA members when group matches)."""

    name: str
    limit: float
    unit: str = "requests"  # requests | tokens | usd | seconds | pct | credits | hours | minutes | gpu_hours
    group: str | None = None  # shared group id for multi-model MoA
    remaining: float | None = None
    # Ledger facts. None means the row did not say, never "no window".
    window: Window | None = None
    reset: ResetRule | None = None
    reset_at: str | None = None  # ISO-8601, only for anchored resets
    perishable: bool = False  # unused capacity is lost at reset

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Evidence:
    quote: str
    verified_at: str  # YYYY-MM-DD
    url: str | None = None
    command: str | None = None


@dataclass(frozen=True)
class Terms:
    url: str
    verified_at: str
    lines: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Meter:
    kind: MeterKind
    lane: str | None = None  # burn_pace: live.json lanes key
    ref: str | None = None  # provider_api / receipts: adapter-specific locator


@dataclass(frozen=True)
class Blocked:
    step: str
    gate: GateOwner
    reason_kind: str  # money | card | phone | eligibility | other
    why: str
    ask: str | None = None


@dataclass(frozen=True)
class OfferFacts:
    """One Rivers-inventory row: who holds it, how it is metered, what it may be used for."""

    row_id: str
    offer_class: OfferClass
    kind: str
    provider: str
    resource: str
    status: OfferStatus
    evidence: tuple[Evidence, ...]
    path: str = ""  # <class>/<id>.yaml relative to the offers dir
    account: str | None = None
    secret: str | None = None  # bws key name only
    access: AccessKind | None = None
    automation: str | None = None
    capability: str | None = None  # semantic-router:<provider>#<model>
    privacy: PrivacyClass | None = None
    limits: tuple[QuotaConstraint, ...] = ()
    unknown_limits: tuple[str, ...] = ()
    meter: Meter | None = None
    terms: Terms | None = None
    wired_into: str | None = None
    expires: str | None = None
    blocked: Blocked | None = None
    dead_reason: str | None = None

    @property
    def usable(self) -> bool:
        return self.status in ("metered", "in_use")


@dataclass(frozen=True)
class WorkRequirement:
    coding: float = 0.0
    reasoning: float = 0.0
    tool_use: bool = False
    vision: bool = False
    context: int = 8192
    parallelism: int = 1
    estimated_input_tokens: int = 4000
    estimated_output_tokens: int = 800
    maximum_cost: float | None = None
    maximum_latency_ms: float | None = None
    minimum_reliability: float = 0.0
    privacy: PrivacyClass = "public"
    mode: Mode = Mode.BALANCED
    tools: tuple[str, ...] = ()
    # Cross-repo bridge with z0int CapabilityCards (e.g. coding.delegate).
    # Optional: residual allocator only; does not invent new capability axes.
    capability_id: str | None = None
    # Multi-constraint quotas (shared groups keep MoA from double-booking).
    quotas: tuple[QuotaConstraint, ...] = ()
    # Optional join policy for multi-placement plans (planner metadata only).
    join_policy: str | None = None  # all | any | quorum
    retry_policy: dict[str, Any] | None = None


@dataclass
class Placement:
    offer_id: str
    provider: str
    model: str | None
    workers: int
    estimated_cost: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Rejection:
    offer_id: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionPlan:
    estimated_cost: float
    estimated_duration_seconds: float
    confidence: float
    placements: list[Placement]
    fallbacks: list[str]
    rejections: list[Rejection]
    mode: str
    unplaced_workers: int = 0
    # Free-only posture actually applied to this plan, plus the explicit
    # "everything free is spent" outcome so callers never infer paid spill.
    free_only: bool = False
    no_paid_spill: bool = True
    no_free_capacity: bool = False
    # V2 planner metadata — never inference / never self-heal execution
    retry_policy: dict[str, Any] | None = None
    quota_reservations: list[dict[str, Any]] = field(default_factory=list)
    join_policy: str | None = None
    schema: str = "kerdoios.execution_plan.v2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "estimated_cost": self.estimated_cost,
            "estimated_duration_seconds": self.estimated_duration_seconds,
            "confidence": self.confidence,
            "placements": [p.to_dict() for p in self.placements],
            "fallbacks": list(self.fallbacks),
            "rejections": [r.to_dict() for r in self.rejections],
            "mode": self.mode,
            "unplaced_workers": self.unplaced_workers,
            "free_only": self.free_only,
            "no_paid_spill": self.no_paid_spill,
            "no_free_capacity": self.no_free_capacity,
            "retry_policy": self.retry_policy or {"max_retries": 0, "on_failure": "fallback"},
            "quota_reservations": list(self.quota_reservations),
            "join_policy": self.join_policy or "all",
        }
