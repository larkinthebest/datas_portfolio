import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from app.db.base import Base

ROOT = Path(__file__).resolve().parents[2]


def migrate(url, *arguments):
    environment = {**os.environ, "DATABASE_URL": url}
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and local Alembic command
        [sys.executable, "-m", "alembic", *arguments], cwd=ROOT,
        env=environment, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_upgrade_existing_schema_preserves_data(tmp_path):
    path = tmp_path / "upgrade.sqlite"
    url = f"sqlite+aiosqlite:///{path.as_posix()}"
    migrate(url, "upgrade", "20260831_0001")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO tenants(id, name, status) VALUES (?, ?, ?)", ("a" * 32, "existing", "active"))
    migrate(url, "upgrade", "head")
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute("SELECT name FROM tenants").fetchone() == ("existing",)
        for table in Base.metadata.sorted_tables:
            columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{table.name}")')}
            assert columns == set(table.columns.keys()), table.name
        assert connection.execute("SELECT version_num FROM alembic_version").fetchone()[0] == "20260905_0002"
    migrate(url, "downgrade", "20260831_0001")
    migrate(url, "upgrade", "head")


def test_postgres_migration_compiles_offline():
    sql = migrate("postgresql+asyncpg://offline:offline@localhost/offline", "upgrade", "head", "--sql")
    assert "CREATE TABLE vector_cleanup" in sql
    assert "CREATE EXTENSION IF NOT EXISTS pg_trgm" in sql
    assert "BIGINT" in sql
