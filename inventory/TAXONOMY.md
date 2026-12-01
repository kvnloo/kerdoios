# Rivers inventory taxonomy

The Rivers inventory is one ledger of every scarce resource Kerdoios may plan
across: paid subscriptions, free-tier keys, credits, devices, clouds, sandboxes,
storage, data tools. One **offer row** is one YAML file. `kerdoios rows validate
<dir>` enforces every row rule below; `kerdoios/offer_rows.py` is the only reader.

Kerdoios owns the schema, the validator and the planner view. It does not sign
up for anything, scrape promotions or execute work (see ROADMAP.md).

## Where rows live

`<offers dir>/<class letter, lowercase>/<id>.yaml`, e.g. `a/groq-gpt-oss-120b.yaml`.

Real rows live in a **private** repo, not here. Rows name accounts, the plans
held and the terms that bind them, and this repo is public. Kerdoios ships the
schema and fixture rows only (`tests/fixtures/offers/`).

## Classes and kinds

Two levels: **class** (what kind of river) and **kind** (how it is metered and reached).

| Kind | Name | Typical meter | Examples |
|---|---|---|---|
| **A** | **Inference** | | |
| A1 | Paid subscription, windowed | `burn_pace` | Claude Max lanes, ChatGPT/Codex (incl. Codex cloud tasks) |
| A2 | Free-tier API key, rate-limited | `rate_limit_headers`, `receipts` | Groq, Cerebras, OpenRouter `:free`, SambaNova, NVIDIA NIM, Gemini, Mistral |
| A3 | Free inside a harness | `receipts`, `manual` | opencode `deepseek-*-free`, free routes bundled in a CLI |
| A4 | Prepaid or promo credits (one-time, expiring) | `provider_api`, `manual` | Groq/Cerebras starter credit, OpenAI promo credits, Codex reset credits |
| A5 | Consumer app surface (no API) | `manual` | ChatGPT Android, ChatGPT "dot", Codex cloud web |
| **B** | **Compute** | | |
| B1 | Owned hardware | `manual` (idle hours) | groot, Studio, MBP, S25, S22, Lenovo |
| B2 | Free GPU | `provider_api` | Modal, Kaggle, Colab, Lightning, Beam |
| B3 | Cloud free tier | `provider_api`, `manual` | Oracle Always Free, AWS, GCP, Azure |
| B4 | Sandbox or CI runner | `provider_api` | GitHub Actions minutes, boat.dev, Railway, Avrea |
| **C** | **Storage and infra** | | |
| C1 | Storage and model hubs | `provider_api` | HF Hub, Cloudflare R2, Backblaze B2 |
| C2 | Hosting and observability | `provider_api` | Grafana Cloud, Vercel |
| **D** | **Credit programs** | | |
| D1 | Application, not capacity yet | `none` | AWS Activate, NVIDIA Inception. A granted program becomes a new A4/B3 row. |
| **E** | **Data and tools** | | |
| E1 | Search and scrape APIs | `rate_limit_headers`, `provider_api` | Jina, Exa, Apify |
| E2 | Other metered agent tools | `provider_api`, `manual` | anything else an agent spends |

Planner resource type follows the kind: A → `llm`, B1 → `cpu`, B2 → `gpu`, B3 → `vm`, everything else → `service`. B1 rows are `local`.

## Status lifecycle

```
idea → researched → eligible → signed_up → keyed → wired → metered → in_use
                     (any stage) → blocked  (one step, one gate)
                     (any stage) → dead     (dead_reason)
```

A row is **usable** only at `metered` or `in_use`. Everything else is backlog.

| Reached status | The row must also have |
|---|---|
| any | `id` (= filename), `class` (= folder), `kind`, `provider`, `resource`, `status`, ≥1 `evidence` |
| `researched` | `limits` (each value a number or `unknown`) |
| `eligible` | `terms` (unless `access: owned`), `access` |
| `keyed` | `secret` when `access: api` |
| `wired` | `wired_into`, `privacy` |
| `metered` | `meter` with a kind other than `none` |
| `blocked` | `blocked: {step, gate, reason_kind, why}`; `ask` when the gate is `kevin` |
| `dead` | `dead_reason` |

**Gates.** Free sign-ups are pre-approved (cua space, keys into bws). Money,
card or phone is always `gate: kevin` with one `ask` line he can answer. The
validator rejects a money/card/phone block that names any other gate.

## Fields

| Field | Type | Rule |
|---|---|---|
| `id` | slug | lowercase `a-z0-9-`, equals the filename stem, unique |
| `class`, `kind` | see table | kind must belong to class |
| `provider` | string | provider id; match the semantic-router provider file id when one exists |
| `resource` | string | model id, GPU type, VM shape, "minutes"… |
| `account` | label | which login holds it (`veeman961`, `proton`…). **Never an email.** |
| `secret` | `UPPER_SNAKE` | the bws key **name**. Never a value. |
| `access` | `api` `cli` `harness` `app_on_device` `browser` `owned` | |
| `automation` | string | required for `app_on_device` / `browser`: what it costs us to drive it (virtual display, phone time) |
| `capability` | `semantic-router:<provider>#<model>` | points at the semantic-router catalog row. Do not copy context, pricing or tool flags into the row. Unknown keys are rejected, so they cannot creep in. |
| `privacy` | `public` `confidential` `local_only` | what data may be sent to it |
| `limits` | list | see below |
| `meter` | `{kind, lane?, ref?}` | how remaining is read; `burn_pace` needs `lane` (the `live.json` lanes key) |
| `terms` | `{url, verified_at, lines, flags}` | the ToS lines that matter, quoted, plus closed-set flags |
| `wired_into` | string | where it executes: `sr:free`, `routing-pick`, `hermes:provider:<id>`, `device:<host>`… |
| `expires` | `YYYY-MM-DD` | required for A4 |
| `evidence` | list of `{url or command, quote, verified_at}` | every number traces to one quote |

### One limit

```yaml
limits:
  - name: rpd            # free label; rpm/rpd/tpm/tpd match kerdoios.quota dimensions
    value: 1000          # number, or the word unknown. Never a guess.
    unit: requests       # requests tokens usd seconds minutes hours gpu_hours pct credits gb
    window: day          # minute hour five_hour day week month one_time none
    reset: fixed_utc     # fixed_utc rolling anchored on_expiry never unknown
    reset_at: "..."      # ISO-8601, only and always with reset: anchored
    perishable: true     # required: is unused capacity lost at reset?
    group: groq-shared   # optional: limits shared across rows (MoA double-booking guard)
```

Known limits become `QuotaConstraint(window, reset, reset_at, perishable)`;
`unknown` ones are listed in `OfferFacts.unknown_limits` and never defaulted.

### Terms flags

`one_account_per_person`, `no_commercial_use`, `no_automation`, `no_resale`,
`personal_use_only`, `region_restricted`, `trains_on_inputs`. A flag is
recorded, not ignored: the engine's claim stage stops at `gate: kevin` before
it would breach one (for example a second account where the terms say one per
person).

## Usable capacity per day

The number that tracks "1000x": for every usable row and every known limit,
`value × 86400 / window seconds` (one-time limits: `value / days until expires`),
summed **per unit**. Units are never added across each other. The backlog
(rows not yet usable, by status) is reported next to it.

## Writing rows (YAML subset)

Rows use a strict subset any YAML tool also reads: block mappings, block lists,
`[a, b]` flow lists of scalars, quoted or plain scalars, `#` comments. Anchors,
tags, flow mappings, `|`/`>` block scalars, tabs and duplicate keys are
rejected. Quote any string that contains `: `.
