"""Product catalog: real grocery products from Open Food Facts, with synthetic prices.

Open Food Facts gives real brands, names, UPCs and categories, but no prices, so
list prices are drawn from a per-category price band with the generator's seed.

Where the catalog comes from, in order:
1. a cached snapshot at `data/off_catalog.csv` (written by `refresh_catalog`),
2. the snapshot bundled with the package (`catalog.csv`).

Generation never downloads on its own: a live download would change over time and
break "same seed, same data". Run `uv run python -m deductions.generator.products`
to fetch a fresh snapshot into the cache on purpose.

Product data © Open Food Facts contributors, available under the Open Database
License (ODbL): https://world.openfoodfacts.org
"""

import csv
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from deductions.db.models import Product

OFF_SEARCH_URL = "https://world.openfoodfacts.org/api/v2/search"
USER_AGENT = (
    "trade-deduction-agent/0.1 (portfolio project; github.com/vnathan3/trade-deduction-agent)"
)
DEFAULT_CACHE_PATH = Path("data/off_catalog.csv")
CSV_FIELDS = ("upc", "name", "brand", "category")


class PriceBand(BaseModel):
    model_config = ConfigDict(frozen=True)

    low: Decimal
    high: Decimal


# Open Food Facts category tag -> (our category name, typical US shelf price band).
CATEGORIES: dict[str, tuple[str, PriceBand]] = {
    "breakfast-cereals": ("Breakfast Cereal", PriceBand(low=Decimal("3.49"), high=Decimal("6.99"))),
    "chips-and-fries": ("Chips", PriceBand(low=Decimal("2.99"), high=Decimal("5.99"))),
    "biscuits": ("Cookies & Crackers", PriceBand(low=Decimal("2.99"), high=Decimal("5.99"))),
    "sodas": ("Soft Drinks", PriceBand(low=Decimal("1.99"), high=Decimal("7.99"))),
    "yogurts": ("Yogurt", PriceBand(low=Decimal("0.99"), high=Decimal("6.49"))),
    "pastas": ("Pasta", PriceBand(low=Decimal("1.29"), high=Decimal("3.99"))),
    "coffees": ("Coffee", PriceBand(low=Decimal("6.99"), high=Decimal("14.99"))),
    "frozen-pizzas": ("Frozen Pizza", PriceBand(low=Decimal("4.99"), high=Decimal("9.99"))),
    "peanut-butters": ("Nut Butters", PriceBand(low=Decimal("2.99"), high=Decimal("7.49"))),
    "chocolates": ("Candy & Chocolate", PriceBand(low=Decimal("1.49"), high=Decimal("5.49"))),
}
PRICE_BANDS: dict[str, PriceBand] = {name: band for name, band in CATEGORIES.values()}


def is_valid_upc(code: str) -> bool:
    """True for a 12-digit UPC-A or 13-digit EAN-13 with a correct check digit."""
    if not code.isdigit() or len(code) not in (12, 13):
        return False
    digits = [int(c) for c in code.zfill(13)]
    total = sum(d * (3 if i % 2 else 1) for i, d in enumerate(digits[:12]))
    return (10 - total % 10) % 10 == digits[12]


def is_us_upc(code: str) -> bool:
    """True if the barcode was issued in the US or Canada (GS1 prefixes 000-139).

    Open Food Facts' "sold in the United States" tag also covers imports, which
    look out of place in a fictional US grocery supplier's catalog.
    """
    return is_valid_upc(code) and int(code.zfill(13)[:3]) <= 139


class CatalogEntry(BaseModel):
    """A real product as it appears in the catalog, before a price is assigned."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    upc: str
    name: str
    brand: str
    category: str

    @field_validator("upc")
    @classmethod
    def _valid_upc(cls, value: str) -> str:
        if not is_valid_upc(value):
            raise ValueError(f"invalid UPC/EAN check digit: {value!r}")
        return value.zfill(13)

    @field_validator("name", "brand", "category")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("category")
    @classmethod
    def _known_category(cls, value: str) -> str:
        if value not in PRICE_BANDS:
            raise ValueError(f"unknown category {value!r}")
        return value


class ProductSpec(BaseModel):
    """A sampled product with its synthetic list price, ready to insert."""

    model_config = ConfigDict(frozen=True)

    upc: str
    name: str
    brand: str
    category: str
    list_price: Decimal

    def to_model(self) -> Product:
        return Product(**self.model_dump())


# --- reading and writing snapshots -------------------------------------------------


def read_catalog_csv(rows: Iterable[str]) -> list[CatalogEntry]:
    return [CatalogEntry.model_validate(row) for row in csv.DictReader(rows)]


def write_catalog_csv(entries: Sequence[CatalogEntry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for entry in sorted(entries, key=lambda e: (e.category, e.upc)):
            writer.writerow(entry.model_dump())


def bundled_catalog() -> list[CatalogEntry]:
    text = resources.files("deductions.generator").joinpath("catalog.csv").read_text("utf-8")
    return read_catalog_csv(text.splitlines())


def load_catalog(cache_path: Path = DEFAULT_CACHE_PATH) -> list[CatalogEntry]:
    """The cached Open Food Facts snapshot if one exists, else the bundled snapshot."""
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as f:
            return read_catalog_csv(f)
    return bundled_catalog()


# --- fetching from Open Food Facts ---------------------------------------------------

FetchJson = Callable[[str], dict[str, Any]]


def _http_get_json(url: str) -> dict[str, Any]:
    """GET JSON, retrying timeouts and the 429/503s Open Food Facts uses for rate limiting."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                data: dict[str, Any] = json.load(response)
            return data
        except (urllib.error.HTTPError, TimeoutError, urllib.error.URLError) as err:
            retryable = not isinstance(err, urllib.error.HTTPError) or err.code in (429, 503)
            if not retryable or attempt == 3:
                raise
            time.sleep(15 * 2**attempt)
    raise AssertionError("unreachable")


# Open Food Facts allows about 10 search requests per minute.
SEARCH_INTERVAL_SECONDS = 7.0


def fetch_open_food_facts(
    per_category: int = 15,
    fetch_json: FetchJson = _http_get_json,
    sleep: Callable[[float], None] = time.sleep,
    tags: Iterable[str] | None = None,
) -> list[CatalogEntry]:
    """Most-scanned US-made products per category, skipping imports and bad rows.

    `tags` limits the fetch to some Open Food Facts categories (default: all), so an
    interrupted download can resume.
    """
    entries: dict[str, CatalogEntry] = {}
    selected = list(CATEGORIES) if tags is None else list(tags)
    for i, tag in enumerate(selected):
        category, _band = CATEGORIES[tag]
        if i:
            sleep(SEARCH_INTERVAL_SECONDS)
        query = urllib.parse.urlencode(
            {
                "categories_tags_en": tag,
                "countries_tags_en": "united-states",
                "fields": "code,product_name,brands",
                "sort_by": "unique_scans_n",
                "page_size": per_category * 8,  # headroom for imports and bad rows
            }
        )
        kept = 0
        for item in fetch_json(f"{OFF_SEARCH_URL}?{query}").get("products", []):
            if kept == per_category:
                break
            if not is_us_upc(str(item.get("code") or "")):
                continue
            brand = str(item.get("brands") or "").split(",")[0]
            try:
                entry = CatalogEntry(
                    upc=str(item.get("code") or ""),
                    name=str(item.get("product_name") or ""),
                    brand=brand,
                    category=category,
                )
            except ValueError:
                continue
            if entry.upc in entries:  # the same product listed under two categories
                continue
            entries[entry.upc] = entry
            kept += 1
        print(f"{category}: {kept} products", file=sys.stderr)
    return list(entries.values())


def refresh_catalog(cache_path: Path = DEFAULT_CACHE_PATH, per_category: int = 15) -> int:
    """Download a fresh snapshot into the cache. Returns the number of products saved."""
    entries = fetch_open_food_facts(per_category)
    write_catalog_csv(entries, cache_path)
    return len(entries)


# --- sampling ------------------------------------------------------------------------


def price_for(category: str, rng: random.Random) -> Decimal:
    """A shelf-style price (ending in 9 cents) inside the category's band."""
    band = PRICE_BANDS[category]
    low, high = int(band.low * 100), int(band.high * 100)
    cents = rng.randint(low, high)
    cents = min(max(cents - cents % 10 + 9, low), high)
    return Decimal(cents).scaleb(-2)


def sample_products(catalog: Sequence[CatalogEntry], n: int, seed: int) -> list[ProductSpec]:
    """Pick n products spread evenly across categories, with seeded prices.

    The result depends only on the catalog contents, n and seed, not on catalog order.
    """
    if n > len(catalog):
        raise ValueError(f"asked for {n} products but the catalog has {len(catalog)}")
    rng = random.Random(seed)
    by_category: dict[str, list[CatalogEntry]] = {}
    for entry in sorted(catalog, key=lambda e: e.upc):
        by_category.setdefault(entry.category, []).append(entry)
    for entries in by_category.values():
        rng.shuffle(entries)

    picked: list[CatalogEntry] = []
    queues = [by_category[c] for c in sorted(by_category)]
    while len(picked) < n:
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop())

    return [
        ProductSpec(**entry.model_dump(), list_price=price_for(entry.category, rng))
        for entry in picked
    ]


if __name__ == "__main__":
    count = refresh_catalog()
    print(f"Saved {count} products to {DEFAULT_CACHE_PATH}", file=sys.stderr)
