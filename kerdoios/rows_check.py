"""Read-only setup checks: catalog references and evidence age."""
from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from .offer_rows import OfferRowError
from .types import OfferFacts
from .yaml_subset import YamlSubsetError, loads


def _catalog_ids(path: Path) -> set[str]:
    doc = loads(path.read_text(encoding="utf-8"))
    models = doc.get("models") if isinstance(doc, dict) else None
    if not isinstance(models, list) or not all(isinstance(item, dict) for item in models):
        raise YamlSubsetError("expected models[]")
    return {item[k] for item in models for k in ("id", "catalog") if isinstance(item.get(k), str)}


def validate_catalog(rows: list[OfferFacts], root: Path) -> None:
    """Resolve references only. Never import catalog claims into capacity or prices."""
    providers = root / "config/catalog/resources/providers"
    cache: dict[Path, set[str] | None] = {}
    errors: list[str] = []
    for row in rows:
        if not row.capability:
            continue
        provider, model = row.capability.removeprefix("semantic-router:").split("#", 1)
        path = providers / f"{provider}.yaml"  # provider already validated as a slug
        if path not in cache:
            try:
                cache[path] = _catalog_ids(path)
            except (OSError, UnicodeError, YamlSubsetError):
                cache[path] = None
        ids = cache[path]
        if ids is None:
            errors.append(f"{row.path}: catalog: unreadable {path}")
        elif model not in ids:
            errors.append(f"{row.path}: catalog: {model} not found in {path}")
    if errors:
        raise OfferRowError("\n".join(errors))


def stale_rows(rows: list[OfferFacts], *, days: int, today: date | None = None) -> list[tuple[str, int]]:
    """UTC calendar days since newest evidence. No deletion or change of status."""
    if days < 0:
        raise OfferRowError("--days must be non-negative")
    today = today or datetime.now(timezone.utc).date()
    queue = []
    for row in rows:
        newest = max(date.fromisoformat(ev.verified_at) for ev in row.evidence)
        age = (today - newest).days
        if age > days:
            queue.append((row.path, age))
    return sorted(queue, key=lambda pair: (-pair[1], pair[0]))
