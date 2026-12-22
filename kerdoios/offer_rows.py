"""Rivers inventory: load and validate offer rows (one YAML file per offer).

Rows live in ``<offers dir>/<class>/<id>.yaml``. This module is the only
reader: it validates every rule in inventory/TAXONOMY.md, returns typed
``OfferFacts`` and turns them into ``ResourceOffer`` for the planner. It never
reads secrets, never calls a provider and never writes rows.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from .types import (
    OFFER_KINDS,
    STATUS_ORDER,
    TERMS_FLAGS,
    WINDOW_SECONDS,
    Blocked,
    CapabilityProfile,
    Capacity,
    Economics,
    Evidence,
    Meter,
    OfferFacts,
    QuotaConstraint,
    ResourceOffer,
    Telemetry,
    Terms,
)
from .yaml_subset import YamlSubsetError, loads

ALLOWED_KEYS = frozenset(
    {
        "id", "class", "kind", "provider", "resource", "status", "evidence",
        "account", "secret", "access", "automation", "capability", "privacy",
        "limits", "meter", "terms", "wired_into", "expires", "blocked", "dead_reason",
    }
)
LIMIT_KEYS = frozenset({"name", "value", "unit", "window", "reset", "reset_at", "perishable", "group"})
UNITS = frozenset({"requests", "tokens", "usd", "seconds", "minutes", "hours", "gpu_hours", "pct", "credits", "gb"})
RESETS = frozenset({"fixed_utc", "rolling", "anchored", "on_expiry", "never", "unknown"})
METERS = frozenset({"burn_pace", "rate_limit_headers", "receipts", "provider_api", "manual", "none"})
ACCESS = frozenset({"api", "cli", "harness", "app_on_device", "browser", "owned"})
PRIVACY = frozenset({"public", "confidential", "local_only"})
STATUSES = frozenset(STATUS_ORDER) | {"blocked", "dead"}
GATES = frozenset({"kevin", "provider", "agent"})
REASON_KINDS = frozenset({"money", "card", "phone", "eligibility", "other"})
KEVIN_REASONS = frozenset({"money", "card", "phone"})
CLASS_RESOURCE_TYPE = {"A": "llm", "B1": "cpu", "B2": "gpu", "B3": "vm", "B4": "service", "C": "service", "D": "service", "E": "service"}

_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SECRET_NAME = re.compile(r"^[A-Z][A-Z0-9_]*$")
_CAPABILITY = re.compile(r"^semantic-router:[a-z0-9][a-z0-9-]*#\S+$")
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+")


class OfferRowError(ValueError):
    pass


def _at_least(status: Any, stage: str) -> bool:
    """True when ``status`` has reached ``stage`` on the forward lifecycle."""
    if status not in STATUS_ORDER:
        return False
    return STATUS_ORDER.index(status) >= STATUS_ORDER.index(stage)


def _date_ok(value: Any) -> bool:
    if not _DATE.fullmatch(str(value)):
        return False
    try:
        date.fromisoformat(str(value))
    except ValueError:
        return False
    return True


def _check_limits(row: Mapping[str, Any], errors: list[str]) -> None:
    limits = row.get("limits")
    status = row.get("status")
    if limits is None:
        if _at_least(status, "researched"):
            errors.append(f"limits: required at status {status!r} (use value: unknown, never a guess)")
        return
    if not isinstance(limits, list):
        errors.append("limits: must be a list")
        return
    for i, lim in enumerate(limits):
        where = f"limits[{i}]"
        if not isinstance(lim, Mapping):
            errors.append(f"{where}: must be a mapping")
            continue
        for key in lim:
            if key not in LIMIT_KEYS:
                errors.append(f"{where}: unknown key {key!r}")
        if not lim.get("name"):
            errors.append(f"{where}.name: required")
        value = lim.get("value")
        if value != "unknown" and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
            errors.append(f"{where}.value: number or 'unknown'")
        if lim.get("unit") not in UNITS:
            errors.append(f"{where}.unit: {lim.get('unit')!r} not in {sorted(UNITS)}")
        if lim.get("window") not in WINDOW_SECONDS:
            errors.append(f"{where}.window: {lim.get('window')!r} not in {sorted(WINDOW_SECONDS)}")
        if lim.get("reset") not in RESETS:
            errors.append(f"{where}.reset: {lim.get('reset')!r} not in {sorted(RESETS)}")
        if lim.get("reset") == "anchored" and not lim.get("reset_at"):
            errors.append(f"{where}.reset_at: required when reset is anchored")
        if not isinstance(lim.get("perishable"), bool):
            errors.append(f"{where}.perishable: required (true when unused capacity is lost at reset)")


def _check_evidence(row: Mapping[str, Any], errors: list[str]) -> None:
    evidence = row.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        errors.append("evidence: at least one {url|command, quote, verified_at}")
        return
    for i, ev in enumerate(evidence):
        where = f"evidence[{i}]"
        if not isinstance(ev, Mapping):
            errors.append(f"{where}: must be a mapping")
            continue
        for key in ev:
            if key not in ("url", "command", "quote", "verified_at"):
                errors.append(f"{where}: unknown key {key!r}")
        if not ev.get("url") and not ev.get("command"):
            errors.append(f"{where}: needs url or command")
        if not ev.get("quote"):
            errors.append(f"{where}.quote: required")
        if not _date_ok(ev.get("verified_at")):
            errors.append(f"{where}.verified_at must be YYYY-MM-DD")


def _check_terms(row: Mapping[str, Any], errors: list[str]) -> None:
    terms = row.get("terms")
    status = row.get("status")
    if terms is None:
        # Owned hardware has no provider terms to record.
        if _at_least(status, "eligible") and row.get("access") != "owned":
            errors.append(f"terms: required at status {status!r} (record ToS before claiming)")
        return
    if not isinstance(terms, Mapping):
        errors.append("terms: must be a mapping")
        return
    if not terms.get("url"):
        errors.append("terms.url: required")
    if not _date_ok(terms.get("verified_at")):
        errors.append("terms.verified_at must be YYYY-MM-DD")
    if not isinstance(terms.get("lines", []), list):
        errors.append("terms.lines: must be a list")
    flags = terms.get("flags", [])
    if not isinstance(flags, list):
        errors.append("terms.flags: must be a list")
    else:
        for flag in flags:
            if flag not in TERMS_FLAGS:
                errors.append(f"terms.flags: unknown flag {flag!r} (known: {', '.join(TERMS_FLAGS)})")


def _check_meter(row: Mapping[str, Any], errors: list[str]) -> None:
    meter = row.get("meter")
    status = row.get("status")
    if meter is None:
        if _at_least(status, "metered"):
            errors.append(f"meter: required at status {status!r}")
        return
    if not isinstance(meter, Mapping) or meter.get("kind") not in METERS:
        errors.append(f"meter.kind: not in {sorted(METERS)}")
        return
    if meter["kind"] == "none" and _at_least(status, "metered"):
        errors.append(f"meter: kind 'none' cannot be at status {status!r}")
    if meter["kind"] == "burn_pace" and not meter.get("lane"):
        errors.append("meter.lane: required for burn_pace (the live.json lanes key)")
    for key in meter:
        if key not in ("kind", "lane", "ref"):
            errors.append(f"meter: unknown key {key!r}")


def _check_blocked(row: Mapping[str, Any], errors: list[str]) -> None:
    status = row.get("status")
    blocked = row.get("blocked")
    if status == "dead" and not row.get("dead_reason"):
        errors.append("dead_reason: required when status is dead")
    if status != "blocked":
        if blocked is not None:
            errors.append("blocked: only allowed when status is blocked")
        return
    if not isinstance(blocked, Mapping):
        errors.append("blocked: required when status is blocked ({step, gate, reason_kind, why})")
        return
    if blocked.get("step") not in ("discover", "verify", "claim", "wire", "meter", "use", "prune"):
        errors.append("blocked.step: one engine stage (discover|verify|claim|wire|meter|use|prune)")
    if blocked.get("gate") not in GATES:
        errors.append(f"blocked.gate: not in {sorted(GATES)}")
    if blocked.get("reason_kind") not in REASON_KINDS:
        errors.append(f"blocked.reason_kind: not in {sorted(REASON_KINDS)}")
    if blocked.get("reason_kind") in KEVIN_REASONS and blocked.get("gate") != "kevin":
        errors.append("blocked.gate: money/card/phone is Kevin's gate")
    if not blocked.get("why"):
        errors.append("blocked.why: required")
    if blocked.get("gate") == "kevin" and not blocked.get("ask"):
        errors.append("blocked.ask: required when the gate is kevin (one line he can answer)")


def validate_row(row: Any, *, rel_path: str) -> list[str]:
    """Every rule violation in one row, as human-readable lines. Empty means valid."""
    if not isinstance(row, Mapping):
        return ["row must be a mapping"]
    errors: list[str] = []
    for key in row:
        if key not in ALLOWED_KEYS:
            errors.append(f"unknown key {key!r}")
    rel = Path(rel_path)
    row_id = row.get("id")
    if not isinstance(row_id, str) or not _ID.match(row_id):
        errors.append("id: lowercase slug required")
    elif row_id != rel.stem:
        errors.append(f"id {row_id!r} != filename {rel.stem!r}")
    offer_class = row.get("class")
    if offer_class not in OFFER_KINDS:
        errors.append(f"class: {offer_class!r} not in {sorted(OFFER_KINDS)}")
    else:
        if len(rel.parts) >= 2 and rel.parts[-2] != offer_class.lower():
            errors.append(f"folder {rel.parts[-2]!r} != class {offer_class!r} (expected {offer_class.lower()}/)")
        if row.get("kind") not in OFFER_KINDS[offer_class]:
            errors.append(f"kind {row.get('kind')!r} is not in class {offer_class} {OFFER_KINDS[offer_class]}")
    for key in ("provider", "resource"):
        if not isinstance(row.get(key), str) or not row.get(key):
            errors.append(f"{key}: required string")
    status = row.get("status")
    if status not in STATUSES:
        errors.append(f"status: {status!r} not in {list(STATUS_ORDER) + ['blocked', 'dead']}")
    access = row.get("access")
    if access is not None and access not in ACCESS:
        errors.append(f"access: {access!r} not in {sorted(ACCESS)}")
    if access is None and _at_least(status, "eligible"):
        errors.append(f"access: required at status {status!r}")
    if access in ("app_on_device", "browser") and not row.get("automation"):
        errors.append(f"automation: required for access {access!r} (what it costs us to drive it)")
    privacy = row.get("privacy")
    if privacy is not None and privacy not in PRIVACY:
        errors.append(f"privacy: {privacy!r} not in {sorted(PRIVACY)}")
    if privacy is None and _at_least(status, "wired"):
        errors.append(f"privacy: required at status {status!r}")
    account = row.get("account")
    if account is not None and (not isinstance(account, str) or _EMAIL.search(account)):
        errors.append("account: a label, not an email (rows must not carry PII)")
    secret = row.get("secret")
    if secret is not None and not _SECRET_NAME.match(str(secret)):
        errors.append("secret: must be a bws key NAME (UPPER_SNAKE), never a value")
    if secret is None and access == "api" and _at_least(status, "keyed"):
        errors.append(f"secret: required for api access at status {status!r}")
    capability = row.get("capability")
    if capability is not None and not _CAPABILITY.match(str(capability)):
        errors.append("capability: must be semantic-router:<provider>#<model> (point at the catalog row, do not copy it)")
    if not row.get("wired_into") and _at_least(status, "wired"):
        errors.append(f"wired_into: required at status {status!r} (where it executes)")
    if row.get("kind") == "A4" and not _date_ok(row.get("expires")):
        errors.append("expires: required for kind A4 (YYYY-MM-DD)")
    elif row.get("expires") is not None and not _date_ok(row.get("expires")):
        errors.append("expires: must be YYYY-MM-DD")
    _check_limits(row, errors)
    _check_evidence(row, errors)
    _check_terms(row, errors)
    _check_meter(row, errors)
    _check_blocked(row, errors)
    return errors


def _facts(row: Mapping[str, Any], rel_path: str) -> OfferFacts:
    limits: list[QuotaConstraint] = []
    unknown: list[str] = []
    for lim in row.get("limits") or []:
        if lim["value"] == "unknown":
            unknown.append(str(lim["name"]))
            continue
        limits.append(
            QuotaConstraint(
                name=str(lim["name"]),
                limit=float(lim["value"]),
                unit=lim["unit"],
                group=lim.get("group"),
                window=lim["window"],
                reset=lim["reset"],
                reset_at=lim.get("reset_at"),
                perishable=lim["perishable"],
            )
        )
    terms = row.get("terms")
    meter = row.get("meter")
    blocked = row.get("blocked")
    return OfferFacts(
        row_id=row["id"],
        offer_class=row["class"],
        kind=row["kind"],
        provider=str(row["provider"]),
        resource=str(row["resource"]),
        status=row["status"],
        evidence=tuple(
            Evidence(quote=str(e["quote"]), verified_at=str(e["verified_at"]), url=e.get("url"), command=e.get("command"))
            for e in row["evidence"]
        ),
        path=rel_path,
        account=row.get("account"),
        secret=row.get("secret"),
        access=row.get("access"),
        automation=row.get("automation"),
        capability=row.get("capability"),
        privacy=row.get("privacy"),
        limits=tuple(limits),
        unknown_limits=tuple(unknown),
        meter=Meter(kind=meter["kind"], lane=meter.get("lane"), ref=meter.get("ref")) if meter else None,
        terms=Terms(
            url=str(terms["url"]),
            verified_at=str(terms["verified_at"]),
            lines=tuple(str(x) for x in terms.get("lines") or ()),
            flags=tuple(terms.get("flags") or ()),
        )
        if terms
        else None,
        wired_into=row.get("wired_into"),
        expires=None if row.get("expires") is None else str(row["expires"]),
        blocked=Blocked(
            step=blocked["step"],
            gate=blocked["gate"],
            reason_kind=blocked["reason_kind"],
            why=str(blocked["why"]),
            ask=blocked.get("ask"),
        )
        if blocked
        else None,
        dead_reason=row.get("dead_reason"),
    )


def load_rows(offers_dir: Path) -> list[OfferFacts]:
    """Every row under ``offers_dir``. Raises once with every error from every file."""
    errors: list[str] = []
    rows: list[OfferFacts] = []
    seen: dict[str, str] = {}
    resources: dict[tuple[str, str, str | None], str] = {}
    for path in sorted(Path(offers_dir).glob("*/*.yaml")):
        rel = path.relative_to(offers_dir).as_posix()
        try:
            data = loads(path.read_text(encoding="utf-8"))
        except YamlSubsetError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        problems = validate_row(data, rel_path=rel)
        if problems:
            errors.extend(f"{rel}: {p}" for p in problems)
            continue
        if data["id"] in seen:
            errors.append(f"{rel}: id {data['id']!r} already used by {seen[data['id']]}")
            continue
        seen[data["id"]] = rel
        facts = _facts(data, rel)
        key = (facts.provider, facts.resource, facts.account or None)
        if key in resources:
            errors.append(f"{rel}: duplicate (provider, resource, account) already used by {resources[key]}")
            continue
        resources[key] = rel
        rows.append(facts)
    if errors:
        raise OfferRowError("\n".join(errors))
    return rows


def _resource_type(facts: OfferFacts) -> str:
    return CLASS_RESOURCE_TYPE.get(facts.kind) or CLASS_RESOURCE_TYPE[facts.offer_class]


def to_resource_offer(facts: OfferFacts) -> ResourceOffer:
    """Planner view of a row. Prices stay unknown: a row is not proof of a free price."""
    local = facts.kind == "B1"
    return ResourceOffer(
        id=f"ledger:{facts.row_id}",
        provider=facts.provider,
        resource_type=_resource_type(facts),  # type: ignore[arg-type]  # values come from CLASS_RESOURCE_TYPE, a subset of ResourceType
        model=facts.resource if facts.offer_class == "A" else None,
        local=local,
        capabilities=CapabilityProfile(),
        capacity=Capacity(),
        economics=Economics(),
        telemetry=Telemetry(),
        privacy_ok=(facts.privacy,) if facts.privacy else ("public",),
        source=f"ledger:{facts.path}",
        confidence=0.5,
        facts=facts,
    )
