# Rivers inventory: contracts

Row schema and lifecycle: `inventory/TAXONOMY.md` (built: `kerdoios rows
validate`, `rows export`, meter adapters, `--rows` on the planner). Not
built yet: `rows stale`. This file holds the three contracts those build
tickets implement: the export document, meter adapters,
and the research-engine stages. Kerdoios stays a ledger and planner: no second
gateway, no provider SDK, no sign-ups, no scraping inside the package.

## 1. Export document (`kerdoios rows export`)

The one thing consumers read. Written atomically to a path the caller names
(Studio convention: `~/.local/state/routing/offers.json`). Kerdoios runs no
daemon; the meter refresh and the daily pass call `rows export`.

```json
{
  "schema": "kerdoios.offer_rows.v1",
  "generated_at": "2026-12-01T12:00:00Z",
  "offers_dir": "<path>",
  "rows": [{
    "id": "groq-gpt-oss-120b", "class": "A", "kind": "A2",
    "provider": "groq", "resource": "openai/gpt-oss-120b",
    "status": "in_use", "usable": true,
    "account": "veeman961", "secret": "GROQ_API_KEY",
    "access": "api", "privacy": "public", "wired_into": "sr:free",
    "capability": "semantic-router:groq#openai/gpt-oss-120b",
    "terms_flags": ["no_resale"],
    "limits": [{
      "name": "rpd", "limit": 1000, "unit": "requests", "window": "day",
      "reset": "fixed_utc", "reset_at": null, "perishable": true,
      "remaining": 640, "remaining_source": "provider_header", "observed_at": 1796100000
    }],
    "per_day": {"requests": 1000, "tokens": 200000}
  }],
  "capacity_per_day": {"requests": 0, "tokens": 0, "gpu_hours": 0, "pct": 0},
  "unnormalized": ["<row id>/<limit name>", "..."],
  "backlog": {"idea": 0, "researched": 0, "blocked": 0}
}
```

Rules:
- `limit: null` for an `unknown` limit; `remaining: null` with `remaining_source: "unknown"` when no meter has read it. Never 0 as a stand-in.
- `capacity_per_day` sums `per_day` over usable rows only, per unit. One-time limits divide by days until `expires`; `window: none` or `unknown` go to `unnormalized`.
- Secret **names** may appear; values never do (the loader never reads bws).
- Readers treat a file whose `generated_at` is older than 26 h as absent.

## 2. Meter adapter contract

One adapter per `meter.kind`. Pure read, no writes, no model calls.

```python
def read(facts: OfferFacts, *, now: float) -> MeterReading: ...

@dataclass(frozen=True)
class MeterReading:
    row_id: str
    observed_at: float | None
    dimensions: Mapping[str, QuotaDimension]   # keyed by the row's limit name
    extras: Mapping[str, Any] = {}             # e.g. burn-pace band, max_workflow_agents
```

- Never raises. A missing file, stale source or parse error returns the dimension with `source="unknown"`, `remaining=None`.
- Reuses `kerdoios.quota.QuotaDimension` / `QuotaSource`. No new provenance values.
- Network only in `provider_api` adapters, and only behind an explicit `--live` flag.

| `meter.kind` | Source | Mapping |
|---|---|---|
| `burn_pace` | `~/.local/state/routing/live.json` (<private:host-name> burn-pace, every 10 min) | `lanes[meter.lane]`: `limit=100`, `remaining=100 − weekly_used_pct`, `reset_at = lanes_at + hours_to_reset × 3600`, `source="account_observed"`; `band`, `max_workflow_agents`, `pace_ratio` into `extras`. `meter.ref: codex_resets` counts unexpired `codex_resets[]` instead. `refreshed_at` older than 30 min → unknown. Must reuse the burn-pace reader from PR #66 if that lands first; one reader, not two. |
| `rate_limit_headers` | existing quota ledger (`kerdoios/quota/ledger.py`), fed by executors from response headers via `kerdoios.quota.parse` | `QuotaLedger.get(provider, resource)` dimensions copied through by name (`rpm/rpd/tpm/tpd`). |
| `receipts` | existing usage receipts (`kerdoios/quota/receipts.py`) | day dimensions (`rpd`, `tpd`) reconstructed: `remaining = limit − confirmed use today`, `source="locally_reconstructed"`. Closes #51 for Groq/Cerebras. |
| `provider_api` | one small read per provider (Modal credits, Kaggle GPU quota, GH Actions minutes via `gh api`) | one ticket per provider; until then the row stays `manual`. |
| `manual` | the row's own evidence | `limit` from the row, `remaining=None`, `source="unknown"`. |
| `none` | nothing | allowed only below `metered`. |

### How the readers use it

- **sr:free pool** <private:host-name>, z0intelligence#290): for every usable row with `wired_into: sr:free`, take `rpm/rpd/tpm/tpd` limits and `remaining` from the export instead of its hard-coded table. A model with no export row keeps today's hard-coded value and logs `offers: no row`. The pool still executes; the ledger never does.
- **routing-pick / routing_core** (kvnloo/home): keeps reading `live.json` for paid lanes (it already does) and `routing.json` for rules. New: `--kind <k> --public` free-lane candidates come from usable A2/A3 rows with `privacy: public`, ordered by perishable remaining. Facts live in the export; rules stay in `routing.json`. Its existing `load_ledger()` means `routing.json`; the new loader is named `load_offers()` to keep the two apart.
- **Kerdoios planner**: `inventory|plan|explain --rows <dir>`, see below.

### Planner input: `--rows DIR`

```bash
kerdoios inventory --free --rows <dir>                    # Groq row listed once, facts attached
kerdoios plan --free --rows <dir> --rows-meters \
    --quota-ledger ~/.cache/kerdoios/quota_ledger.json    # exhausted rows drop their offer
kerdoios explain --rows <dir> --workers 4
```

Rules, all enforced by `kerdoios/rows_merge.py`:

- Only `metered` and `in_use` rows that have not passed `expires` count. Anything else is skipped and named on stderr (`rows: <id>: skipped (...)`).
- Only class A kinds A2/A3 (a model id in `resource`) are plannable. A1 lanes, A4 credits, A5 apps and non-LLM rows are routed by other tools and never become offers.
- A row **enriches** the live or free adapter offer on `(provider, model)`: it attaches `facts`, fills quota windows the adapter does not know (the adapter's own windows win) and sets the reset horizon from the soonest perishable limit (`Economics.seconds_until_quota_reset`) when the adapter has none.
- With no matching adapter offer a row becomes its own offer only if a meter measured positive remaining capacity. Capability, context and prices stay at unknown defaults, so such an offer rarely survives hard filters.
- A row never makes a price free. Prices stay `None`; `is_free` turns true only through a measured `tpd` remaining, the same rule as any other offer.
- One offer per `(provider, model)`: a second row for the same model (same account again, or another account) is skipped, so capacity is never summed twice.
- `--rows-meters` reads local meters through `read_meter` (`--live-json`, `--quota-ledger`, `--receipts`, defaults as in `rows export`). A measured dimension at or below 0 drops the matching adapter offer. An unmeasured meter is not capacity and not exhaustion.
- `--rows` without `--live`/`--free` adds no fixture demo offers. With `--free --rows`, `plan`/`explain` run free-only, so an all-unusable directory returns `no_free_capacity: true`.
- An invalid or empty rows directory exits 1 and plans nothing. Without `--rows`, output is byte-identical to before (golden files in `tests/fixtures/golden_*`).
- `inventory --rows` adds a `row` object (id, status, account, wired_into, terms flags, limits) to offers that carry facts; `explain` adds a `ledger row` line per selected offer.

## 3. Research engine (discover → prune)

Stages 1–3 are agent procedure, not Kerdoios code: ROADMAP puts account
creation and promotion scraping out of the package. The engine is a Hermes
skill plus a script in the private rows repo, and it changes the inventory
only by opening PRs with rows that pass `kerdoios rows validate`. Kerdoios
supplies `rows validate`, `rows export` and `rows stale`.

| Stage | Does | Moves status to | Done-check (exact) |
|---|---|---|---|
| 1 discover | Diff candidate sources: awesome-startup-credits, free-LLM-API lists, OpenRouter catalog diff, provider changelogs, Kevin's mail sign-up domains, agent-reach HN/Reddit/X | `idea` | every new row validates; dedupe on `(provider, resource)` against existing rows; each has ≥1 evidence URL |
| 2 verify | Fetch the limits/pricing page and the ToS page; quote them | `researched` (→ `eligible` when eligibility is met) | every known limit's number appears in an evidence `quote` dated today; `terms.url` fetched; unclear clauses get one Claude judgment, logged |
| 3 claim | Sign up in a cua space (veeman961, else proton); key into bws | `signed_up` → `keyed` | `bws secret list` shows `secret` by name; row has no value (validator). Money/card/phone, or a `one_account_per_person` breach → `blocked`, `gate: kevin`, one `ask` |
| 4 wire | Add to the executor that runs it (sr:free pool, Hermes provider, device runner) | `wired` | one real request/job through `wired_into` succeeded, with its receipt path in evidence |
| 5 meter | Pick the adapter; run `rows export` | `metered` | export shows ≥1 dimension with `remaining_source ≠ unknown`, observed inside its stale window |
| 6 use | Planner/routers place work on it | `in_use` | ≥1 observed execution in the last 7 days (`observed.jsonl` or routing `decisions.jsonl`) |
| 7 prune | `rows stale --days 30`: re-run verify on stale rows; limits changed → PR; provider gone → `dead`; `in_use` with no use in 30 days → back to `metered` | — | after the pass, zero rows with newest `verified_at` > 30 days, or each listed with its failed fetch |

### The daily pass

- **Carrier:** a new Hermes cron, label `poteto/rivers-daily-pass`, host Studio, owner poteto, `30 5 * * *` (America/Chicago). One pass runs prune, then verify on `idea` rows, then discover, capped at 20 rows per day. Mondays it also writes Kevin's weekly diff (capacity/day added, new rows, blocked asks). No second timer.
- **Models:** reading and extraction on free models through `routing-pick --kind <k> --public` (A2/A3 rows). Only public pages go in the prompt. Claude is used only to judge unclear ToS clauses, at most 5 calls a day.
- **Gate:** the timer guard (11-28) requires Kevin's approval and a REGISTRY entry before any new timer. Drafted entry: log `<private:local-path>/cron/output/<job id>/`; health `python3 -m kerdoios rows validate <rows dir>` plus last run under 26 h; surface: TV fleet page. Until Kevin approves, the pass runs on demand only.
