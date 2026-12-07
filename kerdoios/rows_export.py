"""Portable offer facts, with optional pure-read local meter enrichment."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .meters import read_meter
from .quota.ledger import QuotaLedger, _atomic_write
from .quota.receipts import UsageReceipt
from .types import OfferFacts, QuotaConstraint

WINDOW_DAYS = {"minute": 1 / 1440, "hour": 1 / 24, "five_hour": 5 / 24,
               "day": 1, "week": 7, "month": 30}


def _daily(limit: QuotaConstraint, expires: date | None, now: datetime) -> float | None:
    if limit.window == "one_time":
        if expires is None:
            return None
        seconds = (datetime.combine(expires, time.min, timezone.utc) - now).total_seconds()
        return limit.limit * 86400 / seconds if seconds > 0 else None
    days = WINDOW_DAYS.get(limit.window or "")
    return limit.limit / days if days else None


def export_rows(
    rows: list[OfferFacts],
    offers_dir: Path,
    now: datetime,
    *,
    read_meters: bool = False,
    live_path: Path | str | None = None,
    live_doc: Mapping[str, Any] | None = None,
    ledger: QuotaLedger | None = None,
    ledger_path: Path | str | None = None,
    receipts: Iterable[UsageReceipt | Mapping[str, Any]] | None = None,
    receipts_path: Path | str | None = None,
) -> dict:
    use_meters = read_meters or any(
        x is not None for x in (live_path, live_doc, ledger, ledger_path, receipts, receipts_path)
    )
    now_ts = now.timestamp()
    result = []
    totals: defaultdict[str, float] = defaultdict(float)
    backlog: Counter = Counter()
    unnormalized = []
    for row in rows:
        expires = date.fromisoformat(row.expires) if row.expires else None
        usable = row.usable and (expires is None or expires > now.date())
        if not usable:
            backlog[row.status] += 1
        per_day: defaultdict[str, float] = defaultdict(float)
        limits = []
        for dim in row.limits:
            limits.append(dict(name=dim.name, limit=dim.limit, unit=dim.unit, window=dim.window,
                               reset=dim.reset, reset_at=dim.reset_at, perishable=dim.perishable,
                               group=dim.group))
            daily = _daily(dim, expires, now)
            if daily is not None:
                per_day[dim.unit] += daily
            else:
                unnormalized.append(f"{row.row_id}/{dim.name}")
        for name in row.unknown_limits:
            limits.append(dict(name=name, limit=None, unit=None, window=None, reset=None,
                               reset_at=None, perishable=None, group=None))
            unnormalized.append(f"{row.row_id}/{name}")
        for dim in limits:
            dim.update(remaining=None, remaining_source="unknown", observed_at=None)

        meter_extras: dict[str, Any] = {}
        if use_meters and row.meter is not None:
            reading = read_meter(
                row,
                now=now_ts,
                live_path=live_path,
                live_doc=live_doc,
                ledger=ledger,
                ledger_path=ledger_path,
                receipts=receipts,
                receipts_path=receipts_path,
            )
            meter_extras = dict(reading.extras)
            for dim in limits:
                measured = reading.dimensions.get(dim["name"])
                if measured is None or measured.source == "unknown":
                    continue
                if dim["limit"] is None and measured.limit is not None:
                    dim["limit"] = measured.limit
                dim["remaining"] = measured.remaining
                dim["remaining_source"] = measured.source
                dim["observed_at"] = reading.observed_at
                if measured.reset_at is not None:
                    dim["reset_at"] = measured.reset_at

        if usable:
            for unit, daily in per_day.items():
                totals[unit] += daily
        entry: dict[str, Any] = {
            "id": row.row_id, "class": row.offer_class, "kind": row.kind,
            "provider": row.provider, "resource": row.resource, "status": row.status,
            "usable": usable, "account": row.account, "secret": row.secret,
            "access": row.access, "privacy": row.privacy, "wired_into": row.wired_into,
            "capability": row.capability, "terms_flags": list(row.terms.flags) if row.terms else [],
            "limits": limits, "per_day": dict(per_day),
        }
        if meter_extras:
            entry["meter_extras"] = meter_extras
        result.append(entry)
    return dict(schema="kerdoios.offer_rows.v1", generated_at=now.isoformat().replace("+00:00", "Z"),
                offers_dir=str(offers_dir), rows=result, capacity_per_day=dict(totals),
                unnormalized=sorted(unnormalized), backlog=dict(backlog))


def write_export(document: dict, output: Path | None) -> None:
    if output is not None:
        _atomic_write(output, json.dumps(document, sort_keys=True, indent=2, allow_nan=False) + "\n")
    rows = document["rows"]
    totals = ", ".join(f"{k}={v:,.6g}" for k, v in sorted(document["capacity_per_day"].items()))
    print(f"{len(rows)} rows, usable {sum(row['usable'] for row in rows)}, capacity/day: {totals or 'none quantified'}")
    for row in rows:
        measured = [
            f"{lim['name']}={lim['remaining']:,.6g} ({lim['remaining_source']})"
            for lim in row.get("limits", [])
            if lim.get("remaining") is not None and lim.get("remaining_source") != "unknown"
        ]
        if measured:
            print(f"  {row['id']}: {', '.join(measured)}")
