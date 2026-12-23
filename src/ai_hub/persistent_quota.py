"""Opt-in durable rolling-window quotas for workers on one trusted host.

SQLite serializes admission transactions across independent processes.
The database must live on a private local filesystem, not network storage.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import math
from pathlib import Path
import sqlite3
import time
from typing import Callable

from .request_quota import WINDOW_SECONDS

MAX_ACTIVE_IDENTITIES = 33  # 32 scoped clients plus the separate legacy identity
BUSY_TIMEOUT_SECONDS = 2.0


class QuotaStoreError(RuntimeError):
    """The configured quota store cannot safely authorize a request."""


class PersistentRequestQuota:
    """Durable admission accounting; no plaintext credentials are stored."""

    def __init__(self, path: str, clock: Callable[[], float] = time.time):
        if not path or not Path(path).is_absolute():
            raise QuotaStoreError("Quota database requires an absolute file path")
        self._path = path
        self._clock = clock

    def check(
        self,
        identity: str,
        *,
        training: bool,
        request_limit: int,
        training_limit: int,
    ) -> int | None:
        if (type(request_limit) is not int or type(training_limit) is not int
                or type(training) is not bool
                or not 1 <= training_limit <= request_limit <= 10000):
            raise ValueError("Quota limits are invalid")
        if not isinstance(identity, str) or not 1 <= len(identity) <= 80:
            raise ValueError("Quota identity is invalid")
        digest = hashlib.sha256(identity.encode("utf-8")).digest()
        try:
            with closing(sqlite3.connect(
                self._path, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None
            )) as db:
                db.execute("PRAGMA synchronous = FULL")
                db.execute("BEGIN IMMEDIATE")
                # DDL and admission are committed in the same transaction.
                db.execute(
                    "CREATE TABLE IF NOT EXISTS quota_clock "
                    "(id INTEGER PRIMARY KEY CHECK(id = 1), last_seen REAL NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS quota_events "
                    "(identity BLOB NOT NULL, at REAL NOT NULL, "
                    "training INTEGER NOT NULL CHECK(training IN (0, 1)))"
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS quota_events_identity_at "
                    "ON quota_events(identity, at)"
                )
                db.execute(
                    "CREATE INDEX IF NOT EXISTS quota_events_at ON quota_events(at)"
                )
                now = self._clock()
                previous = db.execute(
                    "SELECT last_seen FROM quota_clock WHERE id = 1"
                ).fetchone()
                if not math.isfinite(now) or (previous and now < previous[0]):
                    raise QuotaStoreError("Quota store clock moved backwards")
                db.execute(
                    "INSERT INTO quota_clock(id, last_seen) VALUES(1, ?) "
                    "ON CONFLICT(id) DO UPDATE SET last_seen = excluded.last_seen",
                    (now,),
                )
                db.execute("DELETE FROM quota_events WHERE at <= ?", (now - WINDOW_SECONDS,))
                count = db.execute(
                    "SELECT COUNT(*) FROM quota_events WHERE identity = ?", (digest,)
                ).fetchone()[0]
                blocked = []
                if count >= request_limit:
                    # If limits were lowered, enough records must expire, not just one.
                    at = db.execute(
                        "SELECT at FROM quota_events WHERE identity = ? "
                        "ORDER BY at LIMIT 1 OFFSET ?", (digest, count - request_limit)
                    ).fetchone()[0]
                    blocked.append(at + WINDOW_SECONDS - now)
                if training:
                    train_count = db.execute(
                        "SELECT COUNT(*) FROM quota_events WHERE identity = ? AND training = 1",
                        (digest,),
                    ).fetchone()[0]
                    if train_count >= training_limit:
                        at = db.execute(
                            "SELECT at FROM quota_events WHERE identity = ? AND training = 1 "
                            "ORDER BY at LIMIT 1 OFFSET ?", (digest, train_count - training_limit)
                        ).fetchone()[0]
                        blocked.append(at + WINDOW_SECONDS - now)
                if count == 0:
                    active = db.execute(
                        "SELECT COUNT(DISTINCT identity) FROM quota_events"
                    ).fetchone()[0]
                    if active >= MAX_ACTIVE_IDENTITIES:
                        blocked.append(WINDOW_SECONDS)
                if blocked:
                    result = max(1, math.ceil(max(blocked)))
                else:
                    db.execute(
                        "INSERT INTO quota_events(identity, at, training) VALUES (?, ?, ?)",
                        (digest, now, int(training)),
                    )
                    result = None
                db.commit()
                return result
        except (sqlite3.Error, OSError) as exc:
            raise QuotaStoreError("Quota database unavailable") from exc
