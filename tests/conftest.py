from collections.abc import Iterator

import pytest
from sqlalchemy.orm import Session

from deductions.db.session import create_schema, make_engine, make_session_factory


@pytest.fixture
def session() -> Iterator[Session]:
    engine = make_engine("sqlite://")
    create_schema(engine)
    factory = make_session_factory(engine)
    with factory() as s:
        yield s
    engine.dispose()
