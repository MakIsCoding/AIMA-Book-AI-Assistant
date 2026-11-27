"""Tiny database layer: the same SQL runs on Postgres (Neon) or SQLite.

DATABASE_URL=postgresql://...  -> Postgres through a small connection pool (Neon recommended)
DATABASE_URL empty            -> local SQLite file (handy offline / for development)

Queries are written with "?" placeholders and portable SQL (ON CONFLICT upserts); the
Postgres backend converts placeholders to %s.
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

SCHEMA = {
    "postgres": """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, email TEXT NOT NULL, name TEXT, picture TEXT,
            created DOUBLE PRECISION, last_login DOUBLE PRECISION, blocked BOOLEAN NOT NULL DEFAULT FALSE);
        CREATE TABLE IF NOT EXISTS settings (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            prefs TEXT NOT NULL DEFAULT '{}', gemini_key_enc BYTEA, key_hint TEXT);
        CREATE TABLE IF NOT EXISTS history (
            id BIGSERIAL PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created DOUBLE PRECISION, kind TEXT, question TEXT, scope TEXT);
        CREATE INDEX IF NOT EXISTS history_user ON history(user_id, created DESC);
        CREATE TABLE IF NOT EXISTS usage (
            id BIGSERIAL PRIMARY KEY, created DOUBLE PRECISION NOT NULL, user_id TEXT, client TEXT,
            kind TEXT, own_key BOOLEAN, model TEXT, ok BOOLEAN);
        CREATE INDEX IF NOT EXISTS usage_created ON usage(created DESC);
        CREATE INDEX IF NOT EXISTS usage_user ON usage(user_id, created DESC);
        ALTER TABLE users ADD COLUMN IF NOT EXISTS last_seen DOUBLE PRECISION;
        CREATE TABLE IF NOT EXISTS qa_log (
            id BIGSERIAL PRIMARY KEY, created DOUBLE PRECISION NOT NULL, user_id TEXT, client TEXT,
            kind TEXT, question TEXT, scope TEXT, outcome TEXT, answer TEXT, model TEXT,
            cached BOOLEAN, regenerated BOOLEAN, top_score DOUBLE PRECISION, latency_ms INTEGER, details TEXT,
            rating INTEGER, feedback TEXT, rated_at DOUBLE PRECISION);
        CREATE INDEX IF NOT EXISTS qa_log_created ON qa_log(created DESC);
        CREATE INDEX IF NOT EXISTS qa_log_outcome ON qa_log(outcome, created DESC);
        CREATE INDEX IF NOT EXISTS qa_log_user ON qa_log(user_id);
    """,
    "sqlite": """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY, email TEXT NOT NULL, name TEXT, picture TEXT,
            created REAL, last_login REAL, blocked INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS settings (
            user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
            prefs TEXT NOT NULL DEFAULT '{}', gemini_key_enc BLOB, key_hint TEXT);
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created REAL, kind TEXT, question TEXT, scope TEXT);
        CREATE INDEX IF NOT EXISTS history_user ON history(user_id, created DESC);
        CREATE TABLE IF NOT EXISTS usage (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, user_id TEXT, client TEXT,
            kind TEXT, own_key INTEGER, model TEXT, ok INTEGER);
        CREATE INDEX IF NOT EXISTS usage_created ON usage(created DESC);
        CREATE INDEX IF NOT EXISTS usage_user ON usage(user_id, created DESC);
        CREATE TABLE IF NOT EXISTS qa_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, user_id TEXT, client TEXT,
            kind TEXT, question TEXT, scope TEXT, outcome TEXT, answer TEXT, model TEXT,
            cached INTEGER, regenerated INTEGER, top_score REAL, latency_ms INTEGER, details TEXT,
            rating INTEGER, feedback TEXT, rated_at REAL);
        CREATE INDEX IF NOT EXISTS qa_log_created ON qa_log(created DESC);
        CREATE INDEX IF NOT EXISTS qa_log_outcome ON qa_log(outcome, created DESC);
        CREATE INDEX IF NOT EXISTS qa_log_user ON qa_log(user_id);
    """,
}


class Database:
    def __init__(self, url: str = "", sqlite_path: Path | None = None):
        self.lock = threading.Lock()
        if url.startswith(("postgres://", "postgresql://")):
            from psycopg_pool import ConnectionPool

            self.kind = "postgres"
            # Neon suspends idle compute; check connections before use and keep the pool small.
            self.pool = ConnectionPool(url, min_size=1, max_size=4, kwargs={"autocommit": True},
                                       check=ConnectionPool.check_connection, open=True)
        else:
            self.kind = "sqlite"
            sqlite_path = sqlite_path or Path("accounts.sqlite3")
            sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(sqlite_path), check_same_thread=False)
            self.conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.kind == "postgres" else sql

    def _migrate(self) -> None:
        script = SCHEMA[self.kind]
        if self.kind == "postgres":
            with self.pool.connection() as conn:
                conn.execute(script)
        else:
            with self.lock:
                self.conn.executescript(script)
                cols = {r[1] for r in self.conn.execute("PRAGMA table_info(users)")}
                if "blocked" not in cols:  # databases created before blocking existed
                    self.conn.execute("ALTER TABLE users ADD COLUMN blocked INTEGER NOT NULL DEFAULT 0")
                if "last_seen" not in cols:  # databases created before visit tracking existed
                    self.conn.execute("ALTER TABLE users ADD COLUMN last_seen REAL")
                self.conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> None:
        if self.kind == "postgres":
            with self.pool.connection() as conn:
                conn.execute(self._sql(sql), params)
        else:
            with self.lock:
                self.conn.execute(sql, params)
                self.conn.commit()

    def insert(self, sql: str, params: tuple = ()) -> int:
        """Run an INSERT and return the new row's id."""
        if self.kind == "postgres":
            with self.pool.connection() as conn:
                return int(conn.execute(self._sql(sql) + " RETURNING id", params).fetchone()[0])
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return int(cur.lastrowid)

    def all(self, sql: str, params: tuple = ()) -> list[tuple]:
        if self.kind == "postgres":
            with self.pool.connection() as conn:
                return list(conn.execute(self._sql(sql), params).fetchall())
        with self.lock:
            return list(self.conn.execute(sql, params).fetchall())

    def one(self, sql: str, params: tuple = ()) -> tuple | None:
        rows = self.all(sql, params)
        return rows[0] if rows else None
