from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .aodl import AodlIngestError, load_aodl, work_requirement_from_aodl
from .allocation_request import AllocationRequestError, load_allocation_request, work_requirement_from_allocation_request
from .explain import explain
from .inventory import discover_all
from .observed import (
    MEASUREMENT_STATES,
    Observation,
    import_allocation_observations,
    record,
    tokens_per_verified_task,
)
from .optimize import plan
from .providers.free import is_free
from .types import Mode, WorkRequirement


def _req(ns: argparse.Namespace) -> WorkRequirement:
    flags = WorkRequirement(
        coding=ns.coding,
        reasoning=ns.reasoning,
        tool_use=not ns.no_tools,
        context=ns.context,
        parallelism=ns.workers,
        maximum_cost=ns.budget,
        privacy=ns.privacy,
        mode=Mode(ns.mode),
        tools=("github",) if not ns.no_tools else (),
        capability_id=getattr(ns, "capability_id", None),
    )
    path = getattr(ns, "aodl", None)
    alloc = getattr(ns, "allocation_request", None)
    if alloc:
        return work_requirement_from_allocation_request(load_allocation_request(alloc), defaults=flags)
    if not path:
        return flags
    return work_requirement_from_aodl(load_aodl(path), defaults=flags)



def _inventory_row(offer) -> dict:
    return {
        "id": offer.id,
        "provider": offer.provider,
        "model": offer.model,
        "concurrency": offer.capacity.concurrency,
        "context": offer.capacity.context_window,
        "source": offer.source,
        "free": is_free(offer),
        "prices": {
            "input": offer.economics.input_token_price,
            "output": offer.economics.output_token_price,
        },
        "tools": list(offer.tools),
    }


def _row_view(facts) -> dict:
    return {
        "id": facts.row_id,
        "status": facts.status,
        "account": facts.account,
        "capability": facts.capability,
        "privacy": facts.privacy,
        "wired_into": facts.wired_into,
        "terms_flags": list(facts.terms.flags) if facts.terms else [],
        "limits": [
            {"name": q.name, "limit": q.limit, "unit": q.unit, "window": q.window, "perishable": q.perishable}
            for q in facts.limits
        ],
    }


def _add_rows_args(item: argparse.ArgumentParser) -> None:
    item.add_argument("--rows", type=Path, default=None, metavar="DIR", help="Merge usable Rivers offer rows from DIR (see docs/rivers-inventory.md)")
    item.add_argument("--rows-meters", action="store_true", help="With --rows: read local burn-pace, quota-ledger and receipt meters; exhausted rows are dropped")
    item.add_argument("--live-json", type=Path, default=None, help="With --rows-meters: burn-pace live.json")
    item.add_argument("--quota-ledger", type=Path, default=None, help="With --rows-meters: quota_ledger.json")
    item.add_argument("--receipts", type=Path, default=None, help="With --rows-meters: usage receipts JSONL")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kerdoios", description="Hermes Kerdoios — allot scarce compute")
    sub = parser.add_subparsers(dest="command", required=True)

    inv_p = sub.add_parser("inventory", help="Show resource inventory")
    inv_p.add_argument("--live", action="store_true", help="Also query live adapters (OpenRouter public, local, keyed Groq/Cerebras)")
    inv_p.add_argument("--no-fixture", action="store_true", help="Omit the deterministic fixture catalog")
    inv_p.add_argument(
        "--free",
        action="store_true",
        help="Keep free models as the initial list (OpenRouter public/snapshot, plus keyed Groq/Cerebras free-tier; implies live, omits fixture)",
    )
    inv_p.add_argument("--refresh", action="store_true", help="Bypass inventory cache and fetch live OpenRouter")
    _add_rows_args(inv_p)

    rows_p = sub.add_parser("rows", help="Rivers inventory offer rows (inventory/TAXONOMY.md)")
    rows_sub = rows_p.add_subparsers(dest="rows_command", required=True)
    rows_validate = rows_sub.add_parser("validate", help="Validate every <class>/<id>.yaml under a directory")
    rows_validate.add_argument("dir", help="Offers directory, e.g. inventory/offers")
    rows_validate.add_argument("--catalog", type=Path, help="Resolve capability refs in a local semantic-router checkout")
    rows_stale = rows_sub.add_parser("stale", help="List rows older than N days by newest evidence, oldest first")
    rows_stale.add_argument("dir", type=Path)
    rows_stale.add_argument("--days", type=int, default=30)
    rows_export = rows_sub.add_parser("export", help="Summarize usable capacity/day and optionally write JSON")
    rows_export.add_argument("dir", type=Path)
    rows_export.add_argument("--out", type=Path)
    rows_export.add_argument("--with-meters", action="store_true", help="Enrich rows from local burn-pace, quota-ledger and receipt meters")
    rows_export.add_argument("--live-json", type=Path, default=None, help="Path to burn-pace live.json")
    rows_export.add_argument("--quota-ledger", type=Path, default=None, help="Path to quota_ledger.json")
    rows_export.add_argument("--receipts", type=Path, default=None, help="Path to usage receipts JSONL")

    rt_p = sub.add_parser(
        "runtime",
        help="Runtime inventory projection: typed trust per role, evidence, location, backend",
    )
    rt_p.add_argument("--live", action="store_true", default=True)
    rt_p.add_argument("--no-fixture", action="store_true", default=True)
    rt_p.add_argument("--k8s", action="store_true", help="Include Kubernetes capacity as offers")
    rt_p.add_argument("--gguf-dir", default="/mnt/zer0models/zer0-models/gguf")
    rt_p.add_argument("--evidence", action="append", default=None,
                      help="JSON evidence document to fold into typed trust (repeatable)")
    rt_p.add_argument("--summary", action="store_true", help="Counts and trust map only")

    plan_p = sub.add_parser("plan", help="Build an execution portfolio")
    explain_p = sub.add_parser("explain", help="Print why workers were placed")
    for item in (plan_p, explain_p):
        item.add_argument("--live", action="store_true")
        _add_rows_args(item)
        item.add_argument(
            "--free",
            action="store_true",
            help="Keep free models as the initial list (OpenRouter public/snapshot plus keyed Groq/Cerebras free-tier; implies live, omits fixture)",
        )
        item.add_argument("--observed", action="store_true", help="Blend in observed execution outcomes (KERDOIOS_OBSERVED_LOG or ~/.hermes/cache/kerdoios/observed.jsonl)")
        item.add_argument("--workers", type=int, default=8)
        item.add_argument("--budget", type=float, default=None)
        item.add_argument("--mode", default="cheap", choices=[m.value for m in Mode])
        item.add_argument("--context", type=int, default=128_000)
        item.add_argument("--privacy", default="public", choices=["public", "confidential", "local_only"])
        item.add_argument("--coding", type=float, default=0.7)
        item.add_argument("--reasoning", type=float, default=0.6)
        item.add_argument("--no-tools", action="store_true")
        item.add_argument(
            "--aodl",
            default=None,
            help="AODL-shaped work spec JSON path (or - for stdin)",
        )
        item.add_argument(
            "--capability-id",
            dest="capability_id",
            default=None,
            help="z0int capability id for residual allocation (e.g. coding.delegate)",
        )
        item.add_argument(
            "--allocation-request",
            dest="allocation_request",
            default=None,
            help="z0int.allocation_request.v1 JSON path (or - for stdin)",
        )

    record_p = sub.add_parser("record", help="Log an observed execution outcome")
    record_p.add_argument("--provider", required=True)
    record_p.add_argument("--model", required=True)
    record_p.add_argument("--task-type", default="unknown")
    record_p.add_argument("--completed", action="store_true")
    record_p.add_argument("--cost", type=float, default=0.0)
    record_p.add_argument("--retried", action="store_true")
    record_p.add_argument("--capability-id", dest="capability_id", default=None)
    record_p.add_argument("--input-tokens", dest="input_tokens", type=int, default=None)
    record_p.add_argument("--output-tokens", dest="output_tokens", type=int, default=None)
    record_p.add_argument("--cached-input-tokens", dest="cached_input_tokens", type=int, default=None)
    record_p.add_argument("--context-tokens", dest="context_tokens", type=int, default=None)
    record_p.add_argument("--latency-ms", dest="latency_ms", type=float, default=None)
    record_p.add_argument("--fallback-count", dest="fallback_count", type=int, default=0)
    record_p.add_argument("--quota-before", dest="quota_before", type=float, default=None)
    record_p.add_argument("--quota-after", dest="quota_after", type=float, default=None)
    record_p.add_argument("--execution-completed", dest="execution_completed", action="store_true")
    record_p.add_argument("--verified-success", dest="verified_success", action="store_true")
    record_p.add_argument("--verified-null", dest="verified_null", action="store_true", help="explicitly leave verified_success null")
    record_p.add_argument("--harness-id", dest="harness_id", default=None)
    record_p.add_argument("--session-id", dest="session_id", default=None)
    record_p.add_argument("--trace-id", dest="trace_id", default=None)
    record_p.add_argument("--turn-id", dest="turn_id", default=None)
    record_p.add_argument("--quota-group", dest="quota_group", default=None)
    record_p.add_argument(
        "--measurement-state",
        dest="measurement_state",
        choices=sorted(MEASUREMENT_STATES),
        default=None,
        help="Measurement coverage: complete|partial|unsupported|failed|unknown",
    )
    record_p.add_argument(
        "--state-reason",
        dest="state_reason",
        default=None,
        help="Bounded non-secret reason code/text for measurement state",
    )
    obs_p = sub.add_parser("observations", help="Observation log utilities")
    obs_sub = obs_p.add_subparsers(dest="obs_command", required=True)
    obs_imp = obs_sub.add_parser("import", help="Import z0int.allocation_observation.v1 JSONL")
    obs_imp.add_argument("path", type=Path, help="JSONL path")
    obs_imp.add_argument("--dest", type=Path, default=None, help="observed.jsonl override")
    econ_p = sub.add_parser("economics", help="Tokens/cost per verified task from observed log")
    econ_p.add_argument("--capability-id", dest="capability_id", default=None)
    econ_p.add_argument("--path", type=Path, default=None, help="observed.jsonl override")


    ns = parser.parse_args(argv)
    if ns.command == "observations":
        if ns.obs_command == "import":
            print(json.dumps(import_allocation_observations(ns.path, dest=ns.dest), indent=2))
            return 0
        print("unknown observations subcommand", file=sys.stderr)
        return 2
    if ns.command == "record":
        record(
            Observation(
                provider=ns.provider,
                model=ns.model,
                task_type=ns.task_type,
                completed=ns.completed or bool(getattr(ns, "execution_completed", False)),
                actual_cost=ns.cost,
                retried=ns.retried,
                capability_id=ns.capability_id,
                input_tokens=ns.input_tokens,
                output_tokens=ns.output_tokens,
                cached_input_tokens=ns.cached_input_tokens,
                context_tokens=ns.context_tokens,
                latency_ms=ns.latency_ms,
                fallback_count=ns.fallback_count or 0,
                quota_before=ns.quota_before,
                quota_after=ns.quota_after,
                execution_completed=bool(getattr(ns, "execution_completed", False)) or ns.completed,
                verified_success=(
                    None
                    if getattr(ns, "verified_null", False)
                    else (True if getattr(ns, "verified_success", False) else None)
                ),
                harness_id=getattr(ns, "harness_id", None),
                session_id=getattr(ns, "session_id", None),
                trace_id=getattr(ns, "trace_id", None),
                turn_id=getattr(ns, "turn_id", None),
                quota_group=getattr(ns, "quota_group", None),
                measurement_state=getattr(ns, "measurement_state", None),
                state_reason=getattr(ns, "state_reason", None),
            )
        )
        return 0
    if ns.command == "rows":
        from collections import Counter

        from .offer_rows import OfferRowError, load_rows

        try:
            rows = load_rows(Path(ns.dir))
            if ns.rows_command == "validate" and ns.catalog is not None:
                from .rows_check import validate_catalog

                if not rows:
                    raise OfferRowError("no offer rows found")
                validate_catalog(rows, ns.catalog)
            if ns.rows_command == "stale":
                from .rows_check import stale_rows

                if not Path(ns.dir).is_dir():
                    raise OfferRowError(f"not an offers directory: {ns.dir}")
                for path, age in stale_rows(rows, days=ns.days):
                    print(f"{path} {age}")
                return 0
            if ns.rows_command == "export":
                from datetime import datetime, timezone
                from .rows_export import export_rows, write_export

                if not rows:
                    raise OfferRowError("no offer rows found")
                write_export(
                    export_rows(
                        rows,
                        ns.dir,
                        datetime.now(timezone.utc),
                        read_meters=bool(ns.with_meters),
                        live_path=ns.live_json,
                        ledger_path=ns.quota_ledger,
                        receipts_path=ns.receipts,
                    ),
                    ns.out,
                )
                return 0
        except (OfferRowError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        by_status = Counter(r.status for r in rows)
        print(f"{len(rows)} rows valid; " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))
        return 0
    if ns.command == "economics":
        print(
            json.dumps(
                tokens_per_verified_task(
                    capability_id=getattr(ns, "capability_id", None),
                    path=getattr(ns, "path", None),
                ),
                indent=2,
            )
        )
        return 0
    requirement = None
    if ns.command not in ("inventory", "runtime"):
        try:
            requirement = _req(ns)
        except AodlIngestError as exc:
            print(f"aodl: {exc}", file=sys.stderr)
            return 2
        except AllocationRequestError as exc:
            print(f"allocation_request: {exc}", file=sys.stderr)
            return 2
    include_fixture = True
    live = False
    free_only = bool(getattr(ns, "free", False))
    refresh = bool(getattr(ns, "refresh", False))
    if ns.command == "inventory":
        include_fixture = not ns.no_fixture
        live = ns.live
    else:
        live = bool(getattr(ns, "live", False))
    if free_only:
        live = True
        include_fixture = False
    rows_dir = getattr(ns, "rows", None)
    if rows_dir is None and getattr(ns, "rows_meters", False):
        parser.error("--rows-meters requires --rows DIR")
    if ns.command in ("plan", "explain", "inventory") and not ns.rows_meters and any(
        path is not None for path in (ns.live_json, ns.quota_ledger, ns.receipts)
    ):
        parser.error("meter paths require --rows DIR --rows-meters")
    if rows_dir is not None:
        # Explicit rows are the inventory: do not add the demo catalog beside them.
        include_fixture = False
    offers = discover_all(
        include_fixture=include_fixture,
        live=live,
        free_only=free_only,
        refresh=refresh,
    )
    policy = None
    if rows_dir is not None:
        from datetime import datetime, timezone

        from .offer_rows import OfferRowError
        from .quota import PlanningPolicy
        from .rows_merge import merge_rows, planning_offers

        meters = None
        if ns.rows_meters:
            meters = dict(live_path=ns.live_json, ledger_path=ns.quota_ledger, receipts_path=ns.receipts)
        try:
            merged = merge_rows(offers, rows_dir, datetime.now(timezone.utc), meter_kwargs=meters)
        except (OfferRowError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        offers = merged.offers
        for note in merged.notes:
            print(f"rows: {note}", file=sys.stderr)
        if requirement is not None:
            # An explicit private inventory is the eligible set, not permission to
            # fall through to unrelated snapshot models or paid seats.
            policy = PlanningPolicy(free_only=True)
            offers = planning_offers(offers, requirement)
    if ns.command == "inventory":
        out = []
        for o in offers:
            item = _inventory_row(o)
            if o.facts is not None:
                item["row"] = _row_view(o.facts)
                if o.economics.quota is not None:
                    item["quota"] = o.economics.quota.to_dict()
            out.append(item)
        print(json.dumps(out, indent=2))
        return 0
    if ns.command == "runtime":
        import json as _json

        from . import projection

        docs = []
        for path in ns.evidence or []:
            docs.extend(_json.load(open(path)))
        entries = projection.build(
            offers,
            include_k8s=ns.k8s,
            evidence_docs=docs,
            gguf_dir=ns.gguf_dir,
        )
        s = projection.summary(entries)
        print(_json.dumps(s if ns.summary else s, indent=2))
        return 0
    built = plan(offers, requirement, use_observed=bool(getattr(ns, "observed", False)), policy=policy)
    if ns.command == "explain":
        print(explain(offers, requirement, built))
        return 0
    print(json.dumps(built.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
