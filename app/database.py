import aiosqlite
import os

DB_PATH = os.environ.get("DB_PATH", "registry.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT UNIQUE NOT NULL,
    team        TEXT NOT NULL,
    description TEXT DEFAULT '',
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS versions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id      INTEGER NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    version       TEXT NOT NULL,
    status        TEXT DEFAULT 'dev' CHECK(status IN ('dev','staging','production','archived')),
    metrics       TEXT DEFAULT '{}',
    parameters    TEXT DEFAULT '{}',
    dataset       TEXT DEFAULT '',
    artifact_path TEXT NOT NULL,
    created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(model_id, version)
);
"""


async def get_db() -> aiosqlite.Connection:
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA foreign_keys = ON")
    return db


async def init_db():
    db = await aiosqlite.connect(DB_PATH)
    await db.executescript(SCHEMA)
    await db.close()
