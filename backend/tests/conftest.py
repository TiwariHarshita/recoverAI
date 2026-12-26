from __future__ import annotations

import os

import pytest
from sqlalchemy.engine import make_url

from app.db.database import build_engine, build_session_factory, create_schema, drop_schema


@pytest.fixture()
def db():
    """An empty database: PostgreSQL when TEST_DATABASE_URL is set, otherwise SQLite."""
    url = os.getenv("TEST_DATABASE_URL") or "sqlite+pysqlite:///:memory:"
    if url.startswith("postgresql") and not (make_url(url).database or "").endswith("_test"):
        pytest.fail("These tests delete every table, so the database name must end in _test.")

    engine = build_engine(url)
    drop_schema(engine)
    create_schema(engine)
    try:
        yield engine, build_session_factory(engine)
    finally:
        drop_schema(engine)
        engine.dispose()
