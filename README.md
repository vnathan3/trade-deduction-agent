# Trade Deduction Resolution Agent

An LLM agent that resolves retail trade deductions. It reads a messy deduction claim, matches it to the right promotion or contract, calculates what is actually owed, and classifies the claim as **valid**, **partial**, or **invalid** with reasoning. Low-confidence decisions go to a human review queue. The agent's accuracy is always measured against a rules-based baseline.

All data is synthetic. See [CLAUDE.md](CLAUDE.md) for the full spec, data model, and resolution rules.

## Status
Phase 1 (synthetic data generator) is complete. Phase 2 (extraction) is next.

```bash
uv run generate --seed 42 --n-deductions 500
```

This builds the whole dataset into SQLite (`data/deductions.db`) in a couple of seconds and writes a summary to [`reports/data_summary.md`](reports/data_summary.md): 10 retailers, 100 products, 150 promotions, a year of invoices, deliveries, payments and weekly sales, and 500 deductions labeled 70% valid / 15% partial / 15% invalid across 8 planted error types. The same seed always produces the same database.

How it works:
- **World** ([`generator/world.py`](src/deductions/generator/world.py)): customers with payment terms, product assortments, non-overlapping promotions, biweekly invoices (with forward-buying on off-invoice deals and some lines billed above list price), deliveries with shortages and damage, payment dates, and weekly sales with promotional lift.
- **Deductions** ([`generator/deductions.py`](src/deductions/generator/deductions.py)): every claim the retailer could legitimately take is listed with what is owed, then one injector per error type turns some into overclaims, wrong rates, window errors, unmatched promos, duplicates, late early-pay discounts, and damage, shortage or pricing claims with no supporting record. Each claim is short-paid on a real invoice, and payments net out the deductions.
- **Amounts** ([`amounts.py`](src/deductions/amounts.py)): the resolution math from the spec, shared by the generator, the rules baseline and the agent so all three agree.
- **Storage** ([`db/`](src/deductions/db)): money is exact (NUMERIC on Postgres, integer cents on SQLite, floats rejected), and ground-truth labels have no ORM relationship from any other table, so resolver code can't reach them by accident. The database URL comes from `DEDUCTIONS_DATABASE_URL`.

### Product data
Product names, brands, UPCs and categories come from [Open Food Facts](https://world.openfoodfacts.org), © Open Food Facts contributors, under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). Prices are synthetic.

A snapshot ships with the package (`src/deductions/generator/catalog.csv`), so data generation never needs the network and the same seed always gives the same products. To fetch a fresh snapshot into `data/off_catalog.csv`, which then takes precedence:

```bash
uv run python -m deductions.generator.products
```

## Setup
Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 automatically.

```bash
uv sync
```

## Development
```bash
uv run pytest
uv run ruff check .
uv run ruff format .
uv run mypy
```

## Layout
| Path | Contents |
|---|---|
| `src/deductions/db/` | SQLAlchemy models and session |
| `src/deductions/generator/` | Synthetic data generation (Phase 1) |
| `src/deductions/extraction/` | Messy document → structured claim (Phase 2) |
| `src/deductions/rules/` | Rules-based baseline (Phase 3) |
| `src/deductions/agent/` | Agent tools and loop (Phase 4) |
| `src/deductions/evals/` | Eval harness (Phase 5) |
| `src/deductions/api/` | FastAPI app (Phase 6) |
| `data/` | Generated datasets (gitignored) |
| `reports/` | Eval outputs |
