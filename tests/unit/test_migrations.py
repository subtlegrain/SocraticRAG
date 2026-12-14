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


def test_interrupted_ddl_is_rolled_back(tmp_path: Path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'c.db'}")
    try:
        with db.engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE half_done (x INTEGER)")
            raise RuntimeError("migration interrupted")
    except RuntimeError:
        pass
    assert "half_done" not in inspect(db.engine).get_table_names()
    db.dispose()


def test_upgrade_keeps_existing_papers(tmp_path: Path) -> None:
    """Every migration must work on a database that already holds data."""
    url = f"sqlite:///{tmp_path / 'd.db'}"
    cfg = alembic_config(url)
    command.upgrade(cfg, "0001")
    from sqlalchemy import create_engine

    engine = create_engine(url)
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO papers (id, filename, file_path, sha256, status, questions_status, "
            "created_at) VALUES ('p1', 'a.pdf', '/x', 'h', 'ready', 'ready', '2026-01-01')"
        )
    engine.dispose()
    db = Database(url)  # upgrades to head on open
    with db.session() as s:
        from socraticrag.db import Paper

        paper = s.get(Paper, "p1")
        assert paper is not None and paper.authors == []
    db.dispose()
