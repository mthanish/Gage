"""Test-session safety: no test may touch the real database.

pytest loads this file before any test module, so DATABASE_URL points at a throwaway
SQLite file before backend.database creates its engine. (On 18 October a test module set
DATABASE_URL at its own import time, after another module had already imported the
backend, and wrote 2,109 test rows into storage/observations.db.) Every test also checks
that the engine really is the throwaway one.
"""
import os
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_TMP = Path(tempfile.mkdtemp(prefix="gage_tests_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'tests.db').as_posix()}"
os.environ.setdefault("JWT_SECRET", "test-secret-" + "x" * 40)
REAL_DB = (ROOT / "storage" / "observations.db").resolve()


@pytest.fixture(autouse=True)
def _never_the_real_database():
    from backend.database import engine

    db = engine.url.database
    if db and db != ":memory:":
        assert Path(db).resolve() != REAL_DB, f"tests are connected to the real database {REAL_DB}"
    yield
