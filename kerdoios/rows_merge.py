"""Merge Rivers offer rows into planner offers (``--rows DIR``).

A row is evidence, not a price list. It enriches an adapter offer on
``(provider, model)``; it becomes its own offer only when a meter shows
measured remaining capacity. It never makes anything free by itself and it
fails closed: unusable, expired or exhausted rows contribute nothing, and an
exhausted row removes the adapter offer it matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .meters import read_meter
from .offer_rows import load_rows, to_resource_offer, OfferRowError
from .quota import QuotaDimension, QuotaState
from .quota.model import ALL_DIMENSIONS
from .types import OfferFacts, ResourceOffer

# Free-tier inference rows whose resource is a model id. A1 lanes, A4 credits
# and A5 apps are routed by other tools and carry no model to plan on.
PLANNABLE_KINDS = frozenset({"A2", "A3"})


@dataclass
class RowMerge:
    offers: list[ResourceOffer]
    notes: list[str] = field(default_factory=list)


def _horizon(facts: OfferFacts, now: datetime) -> float | None:
    """Soonest known reset of a perishable limit, in seconds. None when no row says."""
    found: list[float] = []
    for lim in facts.limits:
        if not lim.perishable:
            continue
        if lim.reset == "anchored" and lim.reset_at:
            try:
                at = datetime.fromisoformat(str(lim.reset_at).replace("Z", "+00:00"))
            except ValueError:
                continue
            if at.tzinfo is None:
                at = at.replace(tzinfo=timezone.utc)
            found.append((at - now).total_seconds())
        elif lim.reset == "fixed_utc" and lim.window == "day":
            midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), timezone.utc)
            found.append((midnight - now).total_seconds())
    positive = [s for s in found if s > 0]
    return min(positive) if positive else None


def _read_quota(
    facts: OfferFacts, now: datetime, meter_kwargs: dict | None
) -> tuple[QuotaState | None, bool]:
    """(state with measured dimensions or None, exhausted). Unmeasured rows give (None, False)."""
    if meter_kwargs is None or facts.meter is None:
        return None, False
    reading = read_meter(facts, now=now.timestamp(), **meter_kwargs)
    limits = {lim.name: lim for lim in facts.limits}
    dims: dict[str, QuotaDimension] = {}
    exhausted = False
    for name, dim in reading.dimensions.items():
        if dim.source == "unknown" or dim.remaining is None:
            continue
        if dim.remaining <= 0:
            exhausted = True
        if name in ALL_DIMENSIONS:
            lim = limits.get(name)
            dims[name] = replace(dim, limit=dim.limit if dim.limit is not None else (lim.limit if lim else None))
    if not dims:
        return None, exhausted
    return QuotaState(provider=facts.provider, model=facts.resource, dimensions=dims, observed_at=reading.observed_at), exhausted


def _overlay(base: QuotaState | None, row: QuotaState) -> QuotaState:
    """Row dimensions fill windows the adapter does not know; adapter-known windows win."""
    if not isinstance(base, QuotaState):
        return row
    dims = dict(base.dimensions)
    for key, dim in row.dimensions.items():
        if not dims.get(key, QuotaDimension()).known:
            dims[key] = dim
    return replace(base, dimensions=dims)


def _enrich(offer: ResourceOffer, facts: OfferFacts, quota: QuotaState | None, now: datetime) -> ResourceOffer:
    econ = offer.economics
    if quota is not None:
        econ = replace(econ, quota=_overlay(econ.quota, quota))
        measured = quota.dim("tpd").remaining
        if econ.remaining_free_quota <= 0 and measured is not None and measured > 0:
            econ = replace(econ, remaining_free_quota=float(measured))
    if econ.seconds_until_quota_reset is None:
        econ = replace(econ, seconds_until_quota_reset=_horizon(facts, now))
    return replace(offer, economics=econ, facts=facts)


def merge_rows(
    offers: list[ResourceOffer],
    rows_dir: Path,
    now: datetime,
    *,
    meter_kwargs: dict | None = None,
) -> RowMerge:
    """Raises OfferRowError on an invalid or empty directory; never plans a partial set."""
    rows = load_rows(Path(rows_dir))
    if not rows:
        raise OfferRowError(f"no offer rows found under {rows_dir}")
    merged = list(offers)
    notes: list[str] = []
    claimed: set[tuple[str, str]] = set()
    enriched: set[int] = set()
    for facts in rows:
        expired = facts.expires is not None and facts.expires <= now.date().isoformat()
        if not facts.usable or expired:
            notes.append(f"{facts.row_id}: skipped ({'expired' if expired else facts.status})")
            continue
        if facts.offer_class != "A" or facts.kind not in PLANNABLE_KINDS:
            notes.append(f"{facts.row_id}: skipped (kind {facts.kind} is not plannable inference)")
            continue
        key = (facts.provider, facts.resource)
        if key in claimed:
            # One offer per model: a second row is the same account again or a second
            # account whose capacity we cannot sum without a quota ledger per account.
            notes.append(f"{facts.row_id}: skipped (capacity for {facts.provider}/{facts.resource} already counted)")
            continue
        quota, exhausted = _read_quota(facts, now, meter_kwargs)
        if exhausted:
            before = len(merged)
            merged = [o for o in merged if (o.provider, o.model) != (facts.provider, facts.resource)]
            notes.append(f"{facts.row_id}: exhausted; dropped {before - len(merged)} matching offer(s)")
            continue
        target = next(
            (i for i, o in enumerate(merged) if (o.provider, o.model) == (facts.provider, facts.resource) and i not in enriched),
            None,
        )
        if target is not None:
            merged[target] = _enrich(merged[target], facts, quota, now)
            enriched.add(target)
        elif quota is not None and quota.has_free_capacity():
            merged.append(_enrich(to_resource_offer(facts), facts, quota, now))
            enriched.add(len(merged) - 1)
        else:
            notes.append(f"{facts.row_id}: skipped (no adapter offer and no measured capacity)")
            continue
        claimed.add(key)
    return RowMerge(merged, notes)
