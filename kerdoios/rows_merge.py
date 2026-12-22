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
from .types import OfferFacts, ResourceOffer, WorkRequirement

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
    # Carry documented limits for inspection, without supplying missing balances.
    declared = {q.name: QuotaDimension(limit=q.limit, source="unknown")
                for q in facts.limits if q.name in ALL_DIMENSIONS}
    if declared:
        quota = _overlay(quota, QuotaState(provider=facts.provider, model=facts.resource, dimensions=declared))
    if quota is not None:
        combined = _overlay(econ.quota, quota)
        econ = replace(econ, quota=combined)
        measured = combined.dim("tpd")
        priced = any((price or 0) > 0 for price in (econ.input_token_price, econ.output_token_price))
        if measured.known and measured.remaining is not None and measured.remaining > 0:
            if econ.remaining_free_quota > 0:
                econ = replace(econ, remaining_free_quota=min(econ.remaining_free_quota, measured.remaining))
            elif not priced and not econ.remaining_credits:
                econ = replace(econ, remaining_free_quota=float(measured.remaining))
    if econ.seconds_until_quota_reset is None:
        econ = replace(econ, seconds_until_quota_reset=_horizon(facts, now))
    # A public-only row cannot inherit confidential access from the adapter.
    allowed = tuple(p for p in offer.privacy_ok if p == "public" or p == facts.privacy)
    return replace(offer, economics=econ, facts=facts, privacy_ok=allowed)


def planning_offers(offers: list[ResourceOffer], req: WorkRequirement) -> list[ResourceOffer]:
    """One concurrent request per worker. This estimate never reserves capacity."""
    result = []
    tokens = max(1, req.estimated_input_tokens + req.estimated_output_tokens)
    for offer in offers:
        if offer.facts is None:
            continue
        econ = offer.economics
        workers = offer.capacity.concurrency
        if econ.remaining_credits > 0 and not (offer.local or econ.remaining_free_quota > 0):
            continue  # credit is not a free grant
        if econ.remaining_free_quota > 0:
            workers = min(workers, int(econ.remaining_free_quota // tokens))
        quota = econ.quota
        if isinstance(quota, QuotaState):
            for name, dim in quota.dimensions.items():
                if not dim.known or dim.remaining is None:
                    continue
                if name in ("rpm", "rph", "rpd"):
                    workers = min(workers, int(dim.remaining))
                elif name in ("tpm", "tph", "tpd"):
                    workers = min(workers, int(dim.remaining // tokens))
            if not any(d.known and d.remaining is not None for d in quota.dimensions.values()):
                # Limit-only metadata must neither prove capacity nor override an
                # adapter's independent free-tier proof in free_only_rejection.
                econ = replace(econ, quota=None)
        if workers > 0:
            result.append(replace(offer, economics=econ, capacity=replace(offer.capacity, concurrency=workers)))
    return result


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
            # The ledger has no account dimension: never sum a second account.
            notes.append(f"{facts.row_id}: skipped (capacity for {facts.provider}/{facts.resource} already counted)")
            continue
        if (facts.terms and "no_automation" in facts.terms.flags) or facts.privacy == "local_only":
            merged = [o for o in merged if (o.provider, o.model) != key]
            notes.append(f"{facts.row_id}: skipped (terms or privacy exclude automated remote inference)")
            continue
        quota, exhausted = _read_quota(facts, now, meter_kwargs)
        if exhausted:
            before = len(merged)
            merged = [o for o in merged if (o.provider, o.model) != (facts.provider, facts.resource)]
            notes.append(f"{facts.row_id}: exhausted; dropped {before - len(merged)} matching offer(s)")
            continue
        target = next(
            (i for i, o in enumerate(merged) if (o.provider, o.model) == (facts.provider, facts.resource)),
            None,
        )
        if target is not None:
            merged[target] = _enrich(merged[target], facts, quota, now)
        elif quota is not None and quota.has_free_capacity():
            merged.append(_enrich(to_resource_offer(facts), facts, quota, now))
        else:
            notes.append(f"{facts.row_id}: skipped (no adapter offer and no measured capacity)")
            continue
        claimed.add(key)
    return RowMerge(merged, notes)
