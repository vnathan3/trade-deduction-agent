# Trade Deduction Resolution Agent

An LLM agent that resolves retail trade deductions. It reads a messy deduction claim, matches it to the right promotion or contract, calculates what is actually owed, and classifies the claim as **valid**, **partial**, or **invalid** with reasoning. Low-confidence decisions go to a human review queue. The agent's accuracy is always measured against a rules-based baseline.

All data is synthetic. See [CLAUDE.md](CLAUDE.md) for the full spec, data model, and resolution rules.

## Status
Phase 1 (synthetic data generator) is in progress. Done so far:

- Project setup (uv, ruff, strict mypy, pytest)
- Database models for all 11 tables, with SQLite session setup

Money is stored exactly: NUMERIC on Postgres, integer cents on SQLite, and floats are rejected. Ground-truth labels have no ORM relationship from any other table, so resolver code can't reach them by accident.

The database URL comes from `DEDUCTIONS_DATABASE_URL` (default `sqlite:///data/deductions.db`).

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
