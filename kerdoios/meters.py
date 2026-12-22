"""Pure-read meter adapters for Rivers offer rows (docs/rivers-inventory.md §2).

Each adapter maps an OfferFacts row and a local evidence source to a typed
MeterReading using existing QuotaDimension / QuotaSource types. Adapters never
raise, never execute models, never write state and never make network calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timezone
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from .quota.ledger import QuotaLedger, default_ledger_path
from .quota.model import DAY_DIMENSIONS, QuotaDimension
from .quota.receipts import UsageReceipt, load_receipts, summarize_receipts
from .types import OfferFacts, QuotaConstraint

DEFAULT_BURN_PACE_PATH = Path.home() / ".local" / "state" / "routing" / "live.json"
BURN_PACE_STALE_SECONDS = 1800.0


@dataclass(frozen=True)
class MeterReading:
    row_id: str
    observed_at: float | None
    dimensions: Mapping[str, QuotaDimension]
    extras: Mapping[str, Any] = field(default_factory=dict)


def default_burn_pace_path() -> Path:
    override = os.environ.get("KERDOIOS_BURN_PACE_PATH")
    if override:
        return Path(override).expanduser()
    return DEFAULT_BURN_PACE_PATH


def default_receipts_path() -> Path | None:
    override = os.environ.get("KERDOIOS_RECEIPTS_PATH")
    return Path(override).expanduser() if override else None


def _parse_ts(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if parsed == parsed and parsed not in (float("inf"), float("-inf")) else None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _opt_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed in (float("inf"), float("-inf")):
        return None
    return parsed


def _unknown_dimensions(facts: OfferFacts) -> dict[str, QuotaDimension]:
    dims: dict[str, QuotaDimension] = {}
    for lim in facts.limits:
        dims[lim.name] = QuotaDimension(limit=float(lim.limit), remaining=None, source="unknown")
    for name in facts.unknown_limits:
        dims.setdefault(name, QuotaDimension(limit=None, remaining=None, source="unknown"))
    return dims


def read_burn_pace_live(path: Path | str | None = None) -> dict[str, Any] | None:
    """Single shared reader for ~/.local/state/routing/live.json. Never raises."""
    target = Path(path).expanduser() if path is not None else default_burn_pace_path()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return dict(payload) if isinstance(payload, Mapping) else None


def _lane_extras(lane_data: Mapping[str, Any]) -> dict[str, Any]:
    extras: dict[str, Any] = {}
    for key in ("band", "max_workflow_agents", "pace_ratio"):
        if key in lane_data:
            extras[key] = lane_data[key]
    return extras


def read_burn_pace(
    facts: OfferFacts,
    *,
    now: float,
    live_path: Path | str | None = None,
    live_doc: Mapping[str, Any] | None = None,
    stale_after_s: float = BURN_PACE_STALE_SECONDS,
) -> MeterReading:
    dims = _unknown_dimensions(facts)
    doc = live_doc if isinstance(live_doc, Mapping) else read_burn_pace_live(live_path)
    if not isinstance(doc, Mapping):
        return MeterReading(row_id=facts.row_id, observed_at=None, dimensions=dims)

    refreshed_ts = _parse_ts(doc.get("refreshed_at"))
    if refreshed_ts is None or (now - refreshed_ts) > stale_after_s:
        return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims)

    meter = facts.meter
    lane_key = meter.lane if meter is not None else None
    ref = meter.ref if meter is not None else None
    lanes = doc.get("lanes") if isinstance(doc.get("lanes"), Mapping) else {}
    lane_data = lanes.get(lane_key) if lane_key else None
    extras = _lane_extras(lane_data) if isinstance(lane_data, Mapping) else {}

    if ref == "codex_resets":
        raw_resets = doc.get("codex_resets")
        if not isinstance(raw_resets, list):
            return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims, extras=extras)
        expiries: list[float] = []
        for entry in raw_resets:
            if isinstance(entry, Mapping):
                status = str(entry.get("status", "available")).lower()
                if status != "available":
                    continue
                exp_ts = _parse_ts(entry.get("expires_ts"))
                if exp_ts is None:
                    exp_ts = _parse_ts(entry.get("expires_at"))
            else:
                exp_ts = _parse_ts(entry)
            if exp_ts is not None and exp_ts > now:
                expiries.append(exp_ts)
        count = float(len(expiries))
        soonest = min(expiries) if expiries else None
        extras = {**extras, "unexpired_resets": len(expiries)}
        for name, base_dim in list(dims.items()):
            dims[name] = QuotaDimension(
                limit=base_dim.limit,
                remaining=count,
                reset_at=soonest,
                source="account_observed",
            )
        return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims, extras=extras)

    if not isinstance(lane_data, Mapping):
        return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims)

    used_pct = _opt_float(lane_data.get("weekly_used_pct"))
    if used_pct is None:
        return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims, extras=extras)

    remaining = max(0.0, 100.0 - used_pct)
    lanes_at_ts = _parse_ts(doc.get("lanes_at")) or refreshed_ts
    hours_to_reset = _opt_float(lane_data.get("hours_to_reset"))
    reset_at = (lanes_at_ts + hours_to_reset * 3600.0) if (lanes_at_ts is not None and hours_to_reset is not None) else None

    target_names = [lim.name for lim in facts.limits if lim.name == "weekly" or lim.unit == "pct"]
    if not target_names and dims:
        target_names = [next(iter(dims))]
    for name in target_names:
        dims[name] = QuotaDimension(
            limit=100.0,
            remaining=remaining,
            reset_at=reset_at,
            source="account_observed",
        )
    return MeterReading(row_id=facts.row_id, observed_at=refreshed_ts, dimensions=dims, extras=extras)


def read_rate_limit_headers(
    facts: OfferFacts,
    *,
    now: float,
    ledger: QuotaLedger | None = None,
    ledger_path: Path | str | None = None,
) -> MeterReading:
    dims = _unknown_dimensions(facts)
    try:
        store = ledger if ledger is not None else QuotaLedger(ledger_path if ledger_path is not None else default_ledger_path()).load()
        state = store.get(facts.provider, facts.resource)
    except Exception:
        return MeterReading(row_id=facts.row_id, observed_at=None, dimensions=dims)

    if state is None or state.observed_at is None or not 0 <= now - state.observed_at < 86400:
        return MeterReading(row_id=facts.row_id, observed_at=None, dimensions=dims)

    fixed_days = {lim.name for lim in facts.limits if lim.window == "day" and lim.reset == "fixed_utc"}
    for name in list(dims):
        # Match strictly by dimension name so a minute TPM header never fills a daily TPD limit.
        reported = state.dimensions.get(name)
        if reported is None or not reported.known:
            continue
        # Re-exporting an old ledger must not turn a closed window into fresh stock.
        ttl = {"rpm": 60, "tpm": 60, "rph": 3600, "tph": 3600}.get(name, 86400)
        if now - state.observed_at >= ttl:
            continue
        if reported.reset_at is not None and not reported.reset_at > now:
            continue
        if name in fixed_days and now // 86400 != state.observed_at // 86400:
            continue
        if reported.remaining is not None and not math.isfinite(reported.remaining):
            continue
        limit_val = reported.limit if reported.limit is not None else dims[name].limit
        dims[name] = QuotaDimension(
            limit=limit_val,
            remaining=reported.remaining,
            reset_at=reported.reset_at,
            source=reported.source,
        )
    return MeterReading(row_id=facts.row_id, observed_at=state.observed_at, dimensions=dims)


def _window_start(limit: QuotaConstraint, now: float) -> float:
    if limit.reset == "rolling":
        return now - 86400.0
    if limit.reset == "anchored" and limit.reset_at:
        anchor = _parse_ts(limit.reset_at)
        if anchor is not None:
            steps = int((now - anchor) // 86400.0)
            return anchor + steps * 86400.0
    dt_now = datetime.fromtimestamp(now, tz=timezone.utc)
    return datetime.combine(dt_now.date(), time.min, tzinfo=timezone.utc).timestamp()


def _is_day_dimension(limit: QuotaConstraint) -> bool:
    if limit.name in DAY_DIMENSIONS:
        return True
    return limit.window == "day" and limit.unit in ("requests", "tokens")


def read_receipts(
    facts: OfferFacts,
    *,
    now: float,
    receipts: Iterable[UsageReceipt | Mapping[str, Any]] | None = None,
    receipts_path: Path | str | None = None,
) -> MeterReading:
    dims = _unknown_dimensions(facts)
    loaded: list[UsageReceipt | Mapping[str, Any]] | None = None
    if receipts is not None:
        loaded = list(receipts)
    else:
        path = Path(receipts_path).expanduser() if receipts_path is not None else default_receipts_path()
        if path is not None:
            try:
                loaded = load_receipts(path)
            except (OSError, UnicodeError):
                loaded = None

    if loaded is None:
        return MeterReading(row_id=facts.row_id, observed_at=None, dimensions=dims)

    reconstructed_any = False
    for lim in facts.limits:
        if not _is_day_dimension(lim):
            continue
        since_ts = _window_start(lim, now)
        usage = summarize_receipts(
            loaded,
            provider=facts.provider,
            model=facts.resource,
            since=since_ts,
            until=now,
        )
        # An empty, unrelated or malformed log is not evidence of a full allowance.
        if not usage.requests or (lim.unit == "tokens" and not usage.total_tokens):
            continue
        used = float(usage.requests) if (lim.unit == "requests" or lim.name == "rpd") else float(usage.total_tokens)
        dims[lim.name] = QuotaDimension(
            limit=float(lim.limit),
            remaining=max(0.0, float(lim.limit) - used),
            reset_at=since_ts + 86400.0,
            source="locally_reconstructed",
        )
        reconstructed_any = True

    return MeterReading(
        row_id=facts.row_id,
        observed_at=now if reconstructed_any else None,
        dimensions=dims,
    )


def read_meter(
    facts: OfferFacts,
    *,
    now: float,
    live_path: Path | str | None = None,
    live_doc: Mapping[str, Any] | None = None,
    ledger: QuotaLedger | None = None,
    ledger_path: Path | str | None = None,
    receipts: Iterable[UsageReceipt | Mapping[str, Any]] | None = None,
    receipts_path: Path | str | None = None,
) -> MeterReading:
    kind = facts.meter.kind if facts.meter is not None else "none"
    if kind == "burn_pace":
        return read_burn_pace(facts, now=now, live_path=live_path, live_doc=live_doc)
    if kind == "rate_limit_headers":
        return read_rate_limit_headers(facts, now=now, ledger=ledger, ledger_path=ledger_path)
    if kind == "receipts":
        return read_receipts(facts, now=now, receipts=receipts, receipts_path=receipts_path)
    return MeterReading(row_id=facts.row_id, observed_at=None, dimensions=_unknown_dimensions(facts))
