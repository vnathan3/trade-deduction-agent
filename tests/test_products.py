from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from deductions.db.models import Product
from deductions.generator.products import (
    PRICE_BANDS,
    CatalogEntry,
    bundled_catalog,
    fetch_open_food_facts,
    is_us_upc,
    is_valid_upc,
    load_catalog,
    sample_products,
    write_catalog_csv,
)


@pytest.mark.parametrize(
    ("code", "valid"),
    [
        ("016000275263", True),  # Cheerios, UPC-A
        ("0016000275263", True),  # same product as EAN-13
        ("016000275264", False),  # wrong check digit
        ("20621483", False),  # EAN-8 isn't accepted
        ("01600027526X", False),
        ("", False),
    ],
)
def test_upc_check_digit(code: str, valid: bool) -> None:
    assert is_valid_upc(code) is valid


@pytest.mark.parametrize(
    ("code", "us"),
    [
        ("0016000275263", True),  # General Mills, prefix 001
        ("016000275263", True),  # same, as UPC-A
        ("6111032001003", False),  # Danone Morocco, prefix 611
        ("8690627023500", False),  # Turkish coffee, prefix 869
        ("0016000275264", False),  # US prefix but bad check digit
    ],
)
def test_us_barcode_filter(code: str, us: bool) -> None:
    assert is_us_upc(code) is us


def test_upc_is_normalized_to_13_digits() -> None:
    entry = CatalogEntry(
        upc="016000275263", name="Cheerios", brand="General Mills", category="Breakfast Cereal"
    )
    assert entry.upc == "0016000275263"


def test_catalog_entry_rejects_bad_rows() -> None:
    with pytest.raises(ValidationError):
        CatalogEntry(
            upc="016000275263", name=" ", brand="General Mills", category="Breakfast Cereal"
        )
    with pytest.raises(ValidationError):
        CatalogEntry(
            upc="016000275263", name="Cheerios", brand="General Mills", category="Lawn Care"
        )


def test_bundled_catalog_is_big_enough_and_clean() -> None:
    catalog = bundled_catalog()
    upcs = [e.upc for e in catalog]
    assert len(catalog) >= 100
    assert len(set(upcs)) == len(upcs)
    assert all(is_us_upc(upc) for upc in upcs)
    assert set(Counter(e.category for e in catalog)) == set(PRICE_BANDS)


def test_sample_is_deterministic_and_order_independent() -> None:
    catalog = bundled_catalog()
    first = sample_products(catalog, 100, seed=42)
    assert first == sample_products(catalog, 100, seed=42)
    assert first == sample_products(list(reversed(catalog)), 100, seed=42)
    assert first != sample_products(catalog, 100, seed=7)


def test_sample_spreads_across_categories_with_valid_prices() -> None:
    products = sample_products(bundled_catalog(), 100, seed=42)
    assert len({p.upc for p in products}) == 100
    counts = Counter(p.category for p in products)
    assert max(counts.values()) - min(counts.values()) <= 1
    for p in products:
        band = PRICE_BANDS[p.category]
        assert type(p.list_price) is Decimal
        assert band.low <= p.list_price <= band.high
        assert p.list_price == p.list_price.quantize(Decimal("0.01"))


def test_sample_larger_than_catalog_fails() -> None:
    with pytest.raises(ValueError, match="catalog has"):
        sample_products(bundled_catalog()[:5], 10, seed=1)


def test_sampled_products_insert_into_the_database(session: Session) -> None:
    session.add_all(p.to_model() for p in sample_products(bundled_catalog(), 100, seed=42))
    session.commit()
    assert len(session.scalars(select(Product)).all()) == 100


def test_load_catalog_prefers_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "off_catalog.csv"
    assert load_catalog(cache) == bundled_catalog()  # no cache yet: bundled snapshot

    only = CatalogEntry(
        upc="0016000275263", name="Cheerios", brand="General Mills", category="Breakfast Cereal"
    )
    write_catalog_csv([only], cache)
    assert load_catalog(cache) == [only]


def test_fetch_keeps_good_rows_and_skips_bad_ones() -> None:
    responses: dict[str, list[dict[str, Any]]] = {
        "breakfast-cereals": [
            {"code": "0016000275263", "product_name": "Cheerios", "brands": "General Mills,Cereal"},
            {"code": "0016000275264", "product_name": "Bad check digit", "brands": "X"},
            {"code": "0038000845246", "product_name": "", "brands": "Kellogg's"},
            {"code": "0030000010402", "product_name": "Quaker Oats", "brands": None},
            {"code": "6111032001003", "product_name": "Assil vanille", "brands": "Danone"},
        ],
        "chips-and-fries": [
            # Same product again under another category: kept once.
            {"code": "0016000275263", "product_name": "Cheerios", "brands": "General Mills"},
            {"code": "0028400090858", "product_name": "Lay's Classic", "brands": "Lay's"},
        ],
    }
    requested: list[str] = []
    sleeps: list[float] = []

    def fake_fetch(url: str) -> dict[str, Any]:
        requested.append(url)
        for tag, rows in responses.items():
            if f"categories_tags_en={tag}&" in url:
                return {"products": rows}
        return {"products": []}

    entries = fetch_open_food_facts(per_category=5, fetch_json=fake_fetch, sleep=sleeps.append)

    assert [(e.upc, e.brand, e.category) for e in entries] == [
        ("0016000275263", "General Mills", "Breakfast Cereal"),
        ("0028400090858", "Lay's", "Chips"),
    ]
    assert len(requested) == len(PRICE_BANDS)  # one search per category
    assert len(sleeps) == len(PRICE_BANDS) - 1  # rate-limit pause between searches
    assert all("countries_tags_en=united-states" in url for url in requested)


def test_fetch_stops_at_per_category_limit() -> None:
    rows = [
        {"code": "0016000275263", "product_name": "Cheerios", "brands": "General Mills"},
        {"code": "0028400090858", "product_name": "Lay's Classic", "brands": "Lay's"},
    ]
    entries = fetch_open_food_facts(
        per_category=1, fetch_json=lambda url: {"products": rows}, sleep=lambda s: None
    )
    # Every category returns the same two rows: the first category takes one, the
    # second takes the other, and the rest find only duplicates.
    assert len(entries) == 2
