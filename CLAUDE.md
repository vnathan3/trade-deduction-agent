# Trade Deduction Resolution Agent

## Project goal
Build an LLM agent that resolves retail trade deductions. It reads a messy deduction claim, matches it to the right promotion/contract, calculates what is actually owed, and classifies the claim as **valid**, **partial**, or **invalid** with reasoning. Low-confidence decisions are routed to a human review queue.

This is an engineering-focused portfolio project. Priorities: clean architecture, tests, measurable evals, and reproducibility. **The agent's accuracy should always be measured against a rules-based baseline.**

## Domain primer
A **trade deduction** is when a retailer short-pays a supplier's invoice and keeps the difference as money it says it is owed, usually for a promotion.

Example: a promo pays $0.50/unit for a March feature ad. The invoice is $30,000, and the retailer pays $25,000, deducting $5,000. Proof of performance shows 8,000 units sold, so $4,000 is owed. Resolution: $4,000 valid, $1,000 invalid (disputed).

**Promotion types to support:**
- `off_invoice`: discount per unit on shipped units
- `scan_down`: per-unit rate on units *sold* (POS data) during the promo window
- `feature_display`: lump sum or per-unit rate if the retailer ran an ad/display (needs proof of performance)
- `lump_sum`: fixed amount (e.g., slotting fee)

**Non-promo deduction types:** damaged goods, shortage, pricing discrepancy, unearned early-pay discount.

**Common invalid patterns (planted in synthetic data):**
- Overclaim (amount > earned)
- Claim outside the promo window / expired promo
- No matching promotion for that customer/product
- Duplicate claim (the same claim, promo or not, taken again on a later invoice)
- Wrong rate applied
- Early-pay discount taken after the discount period
- No supporting record (damage, shortage, or overbilling claimed on a line whose delivery and price records show none)

## Data rules
- **All data is synthetic.** Never use real employer or client data.
- Public data may seed realism:
  - Products: Open Food Facts (real brands, UPCs, categories)
  - Sales volumes: Walmart M5 dataset (Kaggle)
- Customer/retailer names are fictional (e.g., "Northeast Grocery Co.").
- Every generated deduction has a **ground-truth label**: status, correct amount, and error type. These labels are the eval set.
- Generation must be **deterministic** (fixed random seed) so datasets are reproducible.

## Tech stack
- Python 3.12, managed with `uv`
- FastAPI (API), SQLAlchemy 2.0 ORM, Pydantic v2 (schemas & structured outputs)
- SQLite in early phases, then Postgres via Docker Compose (only the connection string should change)
- Anthropic Claude API with tool use for the agent
- pytest, ruff (lint/format), mypy (types)
- GitHub Actions for CI, Docker for packaging

## Data model (initial)
- `customers`: id, name, region, early_pay_discount_pct, early_pay_discount_days, net_days (e.g. "2/10 net 30" → 2, 10, 30)
- `products`: id, upc, name, brand, category, list_price (the agreed price, used to check pricing discrepancies)
- `promotions`: id, customer_id, product_id, promo_type, rate, lump_sum_amount, start_date, end_date, requires_proof
- `invoices`: id, customer_id, invoice_date, due_date, total_amount
- `invoice_lines`: id, invoice_id, product_id, quantity (shipped), unit_price
- `deliveries`: id, invoice_id, product_id, quantity_received, quantity_damaged (proof of delivery; supports shortage and damage claims)
- `payments`: id, invoice_id, payment_date, amount_paid (supports early-pay discount checks)
- `sales`: id, customer_id, product_id, week_start, units_sold (proof of performance / POS)
- `deductions`: id, customer_id, invoice_id, product_id (nullable), claimed_amount, claim_date, reason_code, raw_document (messy text), document_path
- `deduction_labels`: deduction_id, true_status, true_amount, error_type, true_promotion_id (nullable) (ground truth; **never exposed to the agent**)
- `resolutions`: id, deduction_id, method (rules|agent), status, approved_amount, confidence, reasoning, needs_review, model, cost_usd, latency_ms, created_at

## Resolution rules
These define ground truth. The generator, the rules baseline, and the agent all follow them.

**Status** (`true_amount` = what is actually owed, capped at the claimed amount):
- **valid**: `true_amount == claimed_amount`. An underclaim is valid at the claimed amount; we never approve more than was claimed.
- **partial**: `0 < true_amount < claimed_amount`
- **invalid**: `true_amount == 0`

Amounts are compared to the cent after rounding with `ROUND_HALF_UP`. There is no other tolerance.

**How each deduction type is verified:**
| Type | Owed amount | Source |
|---|---|---|
| `off_invoice` | rate × units shipped in window | `invoice_lines` |
| `scan_down` | rate × units sold in window | `sales` |
| `feature_display` | lump sum or rate × units sold, only with proof of performance | `promotions`, `sales` |
| `lump_sum` | fixed amount, once per promotion | `promotions` |
| damaged goods | quantity_damaged × unit_price | `deliveries`, `invoice_lines` |
| shortage | (quantity shipped − quantity_received) × unit_price | `deliveries`, `invoice_lines` |
| pricing discrepancy | (unit_price − list_price) × quantity, when invoiced above the agreed price | `invoice_lines`, `products` |
| early-pay discount | discount_pct × invoice total, only if paid within discount_days of invoice_date | `customers`, `payments`, `invoices` |

**Error types → status:**
| `error_type` | Status |
|---|---|
| `none` | valid |
| `overclaim` | partial |
| `wrong_rate` (rate higher than contracted) | partial |
| `partial_window` (claim period only partly overlaps the promo) | partial |
| `outside_window` (no overlap / expired promo) | invalid |
| `no_matching_promo` | invalid |
| `duplicate` (any reason code) | invalid |
| `late_early_pay` | invalid |
| `no_supporting_record` (nothing damaged, fully received, or billed at list) | invalid |

## Folder structure
```
trade-deduction-agent/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── docker-compose.yml
├── src/deductions/
│   ├── db/            # SQLAlchemy models, session, migrations
│   ├── generator/     # synthetic data generation (Phase 1)
│   ├── extraction/    # LLM document → structured claim (Phase 2)
│   ├── rules/         # rules-based baseline matcher (Phase 3)
│   ├── agent/         # tool definitions + agent loop (Phase 4)
│   ├── evals/         # eval harness + reports (Phase 5)
│   └── api/           # FastAPI app (Phase 6)
├── data/              # generated datasets, seed files (gitignored if large)
├── tests/
└── reports/           # eval outputs (markdown/CSV)
```

## Phases
1. **Synthetic data generator.** Customers, products, promotions, invoices, deliveries, payments, sales, and ~500 deductions with ~70% valid / ~15% partial / ~15% invalid, using the error types above. `raw_document` gets a simple templated text in Phase 1; Phase 2 replaces it with messy LLM-written text. CLI: `uv run generate --seed 42 --n-deductions 500`.
2. **Extraction.** Claude turns each clean deduction into a messy remittance email/claim text. Then a separate extraction step parses the messy text back into a Pydantic `ClaimExtract` model with validation and retries. Measure field-level extraction accuracy.
3. **Rules baseline.** A deterministic matcher: find the promo by customer/product/date, compute the expected amount, compare to the claimed amount, flag duplicates, and check damage, shortage and pricing claims against the delivery and invoice records. Score it against the labels.
4. **Agent.** Claude with tools: `lookup_promotions`, `get_invoice`, `get_sales`, `calc_expected_amount`, `find_similar_claims`. Output is a structured `Resolution` with reasoning and confidence.
5. **Eval harness.** Run rules and agent on the same set. Report accuracy, precision/recall for invalid claims, amount error (MAE), cost per claim, latency, and a confusion matrix. Save to `reports/`.
6. **Production touches.** Confidence-threshold routing to a review queue, structured logging/traces of each agent step, FastAPI endpoints (`POST /deductions`, `POST /deductions/{id}/resolve`, batch resolve, `GET /review-queue`), Postgres via Docker Compose, CI.

## Phase 1 tasks (complete)
- [x] Set up the project with `uv`, ruff, mypy, pytest, and a `.gitignore`
- [x] SQLAlchemy models for the tables above, plus SQLite session setup
- [x] Product loader: sample ~100 products from Open Food Facts (or a bundled CSV fallback if download is unavailable)
- [x] Generators for customers (~10), promotions (~150), invoices + lines, deliveries, payments, weekly sales
- [x] Deduction generator: valid claims computed per the resolution rules, then error injectors (one function per error type) at configurable rates
- [x] Write ground-truth labels for every deduction, plus a templated `raw_document`
- [x] CLI entry point with `--seed` and `--n-deductions`
- [x] Tests: determinism (same seed → same data), label consistency (valid claims' claimed == true amount), every error type appears
- [x] Short summary report: counts by status and error type

## Current phase: Phase 2 (extraction)
- [x] `ClaimExtract` schema (pydantic + JSON schema for structured outputs) with validators
- [x] Generator records each document's facts (`document_facts` table, ground truth for extraction); templates render from them
- [x] LLM layer: `LLMClient` protocol, Anthropic client, per-call cost/latency log, JSONL response cache, spending cap
- [x] Messify: style per deduction, fact-survival and label-leak checks with retries, cached and applied by `generate`
- [x] Extraction with validation-error retries, `claim_extractions` table, field-level scoring report
- [x] Tests on a scripted fake client
- [ ] Real run: messify and extract the 500 deductions, commit `datasets/` and `reports/extraction_eval.md`

## Conventions
- Business logic stays pure and testable. Keep LLM calls and DB access behind small interfaces.
- Use `Decimal` for money, never float.
- All LLM outputs are parsed into Pydantic models. Never trust raw text.
- Ground-truth labels must never reach the agent's tools or prompts.
- Log model, token usage, cost, and latency for every LLM call.
- Before marking a phase done: tests pass, ruff and mypy are clean, and the README is updated.
