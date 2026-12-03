"""`uv run generate`: build the synthetic dataset into the database and write a summary."""

import argparse
from pathlib import Path

from deductions.db.session import (
    create_schema,
    database_url,
    drop_schema,
    make_engine,
    make_session_factory,
)
from deductions.generator.deductions import generate_deductions
from deductions.generator.messify import DEFAULT_CACHE, apply_documents
from deductions.generator.persist import save_deductions, save_world
from deductions.generator.products import load_catalog
from deductions.generator.report import summarize
from deductions.generator.world import generate_world
from deductions.llm import ResponseCache


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="generate", description="Generate the synthetic trade deduction dataset."
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument(
        "--n-deductions", type=int, default=500, help="deductions to generate (default 500)"
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="SQLAlchemy URL (default: $DEDUCTIONS_DATABASE_URL or sqlite:///data/deductions.db)",
    )
    parser.add_argument(
        "--documents",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"messy documents from `uv run messify` (default {DEFAULT_CACHE}; "
        "templates are used where none is cached)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/data_summary.md"),
        help="where to write the summary (default reports/data_summary.md)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    url = args.database_url or database_url()
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)

    world = generate_world(load_catalog(), seed=args.seed)
    deduction_set = generate_deductions(world, args.n_deductions, seed=args.seed)
    deduction_set, messy = apply_documents(deduction_set, args.seed, ResponseCache(args.documents))

    engine = make_engine(url)
    drop_schema(engine)  # the dataset is fully determined by the seed: rebuild it
    create_schema(engine)
    with make_session_factory(engine)() as session:
        save_world(session, world)
        save_deductions(session, deduction_set)
        session.commit()
    engine.dispose()

    summary = summarize(world, deduction_set, args.seed, messy_documents=messy)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Database: {url}\nReport: {args.report}")


if __name__ == "__main__":
    main()
