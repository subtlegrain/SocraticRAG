"""Migrations stay in sync with the ORM models."""

from pathlib import Path

from alembic import command
from sqlalchemy import inspect

from socraticrag.db import Database, alembic_config


def test_upgrade_creates_all_tables_and_is_idempotent(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'a.db'}")
    db.migrate()  # second run is a no-op
    tables = set(inspect(db.engine).get_table_names())
    assert {"papers", "chunks", "concepts", "questions", "tutor_sessions"} <= tables
    db.dispose()


def test_models_have_no_unmigrated_changes(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'b.db'}"
    Database(url).dispose()
    # Raises if autogenerate would produce a new revision (model changed, no migration).
    command.check(alembic_config(url))
