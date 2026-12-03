"""Internal durable job ledger; not an API endpoint or execution sandbox.

One trusted host, one private SQLite database. Expired claims fail terminally
rather than automatically replaying work with unknown external side effects.
"""
from __future__ import annotations

from contextlib import contextmanager, closing
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import sqlite3
import time
from typing import Callable
import uuid

MAX_ACTIVE_JOBS = 128
MAX_OWNER_JOBS = 8
MAX_RUNNING_JOBS = 4
MAX_RUNNING_PER_OWNER = 1
MAX_RECORDS = 4096
MAX_SPEC_BYTES = 65536
MAX_RESULT_BYTES = 65536
MAX_LEASE_SECONDS = 300
_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_TERMINAL = ("succeeded", "failed", "cancelled")


class JobStoreError(RuntimeError):
    """The ledger is unavailable or its clock is unsafe."""


class JobCapacityError(JobStoreError):
    """The configured ledger admission capacity is exhausted."""


class JobConflictError(JobStoreError):
    """An existing idempotency key is bound to a different specification."""


@dataclass(frozen=True)
class Job:
    id: str
    owner: str
    spec: dict
    state: str
    cancel_requested: bool


@dataclass(frozen=True)
class Claim:
    job: Job
    token: str = field(repr=False)
    lease_until: float


class JobLedger:
    def __init__(self, path: str, clock: Callable[[], float] = time.time):
        if not path or not Path(path).is_absolute():
            raise ValueError("Job database requires an absolute file path")
        self.path = path
        self.clock = clock

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=2, isolation_level=None)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA synchronous = FULL")
                db.execute("PRAGMA foreign_keys = ON")
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS job_clock "
                           "(id INTEGER PRIMARY KEY CHECK(id=1), last_seen REAL NOT NULL)")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY, owner TEXT NOT NULL, spec TEXT NOT NULL,
                        state TEXT NOT NULL CHECK(state IN
                          ('queued','running','succeeded','failed','cancelled')),
                        created REAL NOT NULL, updated REAL NOT NULL,
                        worker TEXT, token_hash TEXT, lease_until REAL,
                        cancel_requested INTEGER NOT NULL DEFAULT 0
                          CHECK(cancel_requested IN (0,1))
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS job_submissions (
                        owner TEXT NOT NULL, request_key TEXT NOT NULL,
                        spec_hash TEXT NOT NULL, job_id TEXT NOT NULL UNIQUE,
                        PRIMARY KEY(owner, request_key),
                        FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
                    )
                """)
                db.execute("""
                    CREATE TABLE IF NOT EXISTS job_results (
                        job_id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                        FOREIGN KEY(job_id) REFERENCES jobs(id) ON DELETE CASCADE
                    )
                """)
                db.execute("CREATE INDEX IF NOT EXISTS jobs_state_created ON jobs(state, created, id)")
                db.execute("CREATE INDEX IF NOT EXISTS jobs_owner_state ON jobs(owner, state)")
                now = self.clock()
                prior = db.execute("SELECT last_seen FROM job_clock WHERE id=1").fetchone()
                if not math.isfinite(now) or (prior and now < prior[0]):
                    raise JobStoreError("Job ledger clock is unsafe")
                db.execute("INSERT INTO job_clock VALUES (1, ?) ON CONFLICT(id) "
                           "DO UPDATE SET last_seen=excluded.last_seen", (now,))
                # A lost lease has an unknown execution outcome; do not replay.
                db.execute("UPDATE jobs SET state='failed', updated=?, token_hash=NULL, "
                           "lease_until=NULL WHERE state='running' AND lease_until<=?", (now, now))
                yield db, now
                db.commit()
        except (sqlite3.Error, OSError) as exc:
            raise JobStoreError("Job ledger unavailable") from exc

    @staticmethod
    def _identity(value: str):
        if not isinstance(value, str) or not _IDENTITY.fullmatch(value):
            raise ValueError("Invalid job identity")

    @staticmethod
    def _lease(seconds: int):
        if type(seconds) is not int or not 1 <= seconds <= MAX_LEASE_SECONDS:
            raise ValueError("Invalid lease duration")

    @classmethod
    def _stored_object(cls, payload, max_bytes):
        try:
            if not isinstance(payload, str) or len(payload.encode("utf-8")) > max_bytes:
                raise ValueError("Invalid stored JSON size")
            def unique(pairs):
                obj = {}
                for key, value in pairs:
                    if key in obj:
                        raise ValueError("Duplicate stored JSON field")
                    obj[key] = value
                return obj
            obj = json.loads(payload, object_pairs_hook=unique)
            if type(obj) is not dict:
                raise ValueError("Stored value is not an object")
            cls._validate_json_value(obj)
            return obj
        except (ValueError, RecursionError, TypeError) as exc:
            raise JobStoreError("Stored job data is invalid") from exc

    @classmethod
    def _job(cls, row):
        return Job(row["id"], row["owner"], cls._stored_object(row["spec"], MAX_SPEC_BYTES),
                   row["state"], bool(row["cancel_requested"]))

    @staticmethod
    def _token_hash(token: str):
        if not isinstance(token, str) or len(token) != 64:
            raise ValueError("Invalid claim token")
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @classmethod
    def _validate_json_value(cls, value, depth=0):
        # Reject coercions that can collapse different Python specifications
        # to the same JSON digest, and bound nesting before serialization.
        if depth > 32:
            raise ValueError("Job spec nesting too deep")
        if type(value) is dict:
            for key, child in value.items():
                if type(key) is not str:
                    raise ValueError("Job spec object keys must be strings")
                key.encode("utf-8")
                cls._validate_json_value(child, depth + 1)
        elif type(value) is list:
            for child in value:
                cls._validate_json_value(child, depth + 1)
        elif type(value) is str:
            value.encode("utf-8")
        elif type(value) is float:
            if not math.isfinite(value):
                raise ValueError("Job spec numbers must be finite")
        elif value is not None and type(value) not in (int, bool):
            raise ValueError("Job spec must contain JSON values only")

    def submit(self, owner: str, spec: dict, *, request_key: str | None = None) -> Job:
        """Admit a job or return the existing record for an identical retry."""
        self._identity(owner)
        if request_key is not None:
            self._identity(request_key)
        if not isinstance(spec, dict):
            raise ValueError("Job spec must be an object")
        try:
            self._validate_json_value(spec)
            payload = json.dumps(spec, allow_nan=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Invalid job spec") from exc
        if len(payload.encode("utf-8")) > MAX_SPEC_BYTES:
            raise ValueError("Job spec too large")
        spec_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        job_id = uuid.uuid4().hex
        with self._transaction() as (db, now):
            if request_key is not None:
                existing = db.execute(
                    "SELECT spec_hash, job_id FROM job_submissions "
                    "WHERE owner=? AND request_key=?", (owner, request_key)
                ).fetchone()
                if existing:
                    if existing["spec_hash"] != spec_hash:
                        raise JobConflictError("Request key already bound to a different spec")
                    row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?",
                                     (existing["job_id"], owner)).fetchone()
                    if row is None:
                        raise JobStoreError("Job submission reference is invalid")
                    return self._job(row)
            total = db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            active = db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0]
            owned = db.execute("SELECT COUNT(*) FROM jobs WHERE owner=? AND state IN "
                               "('queued','running')", (owner,)).fetchone()[0]
            if total >= MAX_RECORDS or active >= MAX_ACTIVE_JOBS or owned >= MAX_OWNER_JOBS:
                raise JobCapacityError("Job ledger capacity exhausted")
            db.execute("INSERT INTO jobs(id,owner,spec,state,created,updated) "
                       "VALUES (?,?,?,'queued',?,?)", (job_id, owner, payload, now, now))
            if request_key is not None:
                db.execute("INSERT INTO job_submissions VALUES (?,?,?,?)",
                           (owner, request_key, spec_hash, job_id))
            return self._job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def get(self, owner: str, job_id: str) -> Job | None:
        self._identity(owner)
        with self._transaction() as (db, _):
            row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            return self._job(row) if row else None

    def list_owned(self, owner: str, *, limit: int = 50, offset: int = 0) -> list[Job]:
        """Return a bounded, deterministically ordered page for one owner."""
        self._identity(owner)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid job page limit")
        if type(offset) is not int or not 0 <= offset <= MAX_RECORDS:
            raise ValueError("Invalid job page offset")
        with self._transaction() as (db, _):
            rows = db.execute(
                "SELECT * FROM jobs WHERE owner=? ORDER BY created DESC,id DESC LIMIT ? OFFSET ?",
                (owner, limit, offset),
            ).fetchall()
            return [self._job(row) for row in rows]

    def claim(self, worker: str, lease_seconds: int = 60) -> Claim | None:
        self._identity(worker)
        self._lease(lease_seconds)
        with self._transaction() as (db, now):
            running = db.execute("SELECT COUNT(*) FROM jobs WHERE state='running'").fetchone()[0]
            if running >= MAX_RUNNING_JOBS:
                return None
            if db.execute("SELECT 1 FROM jobs WHERE state='running' AND worker=? LIMIT 1",
                          (worker,)).fetchone():
                return None
            row = db.execute(
                "SELECT q.* FROM jobs AS q WHERE q.state='queued' AND "
                "(SELECT COUNT(*) FROM jobs AS r WHERE r.state='running' AND r.owner=q.owner) < ? "
                "ORDER BY q.created,q.id LIMIT 1", (MAX_RUNNING_PER_OWNER,)
            ).fetchone()
            if not row:
                return None
            token = secrets.token_hex(32)
            until = now + lease_seconds
            db.execute("UPDATE jobs SET state='running', worker=?, token_hash=?, "
                       "lease_until=?, updated=? WHERE id=?",
                       (worker, self._token_hash(token), until, now, row["id"]))
            job = self._job(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
            return Claim(job, token, until)

    def renew(self, job_id: str, token: str, lease_seconds: int = 60) -> bool:
        self._lease(lease_seconds)
        digest = self._token_hash(token)
        with self._transaction() as (db, now):
            result = db.execute("UPDATE jobs SET lease_until=?, updated=? WHERE id=? "
                                "AND state='running' AND token_hash=? AND cancel_requested=0",
                                (now + lease_seconds, now, job_id, digest))
            return result.rowcount == 1

    def finish(self, job_id: str, token: str, outcome: str, *, result: dict | None = None) -> bool:
        if outcome not in _TERMINAL:
            raise ValueError("Invalid terminal outcome")
        payload = None
        if result is not None:
            if outcome != "succeeded" or not isinstance(result, dict):
                raise ValueError("Results require successful completion and a JSON object")
            try:
                payload = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("Invalid job result") from exc
            if len(payload.encode("utf-8")) > MAX_RESULT_BYTES:
                raise ValueError("Job result too large")
        digest = self._token_hash(token)
        with self._transaction() as (db, now):
            # Cancellation must be acknowledged by the current worker; it is
            # not proof that an already executing external operation stopped.
            result = db.execute("UPDATE jobs SET state=?, updated=?, token_hash=NULL, "
                                "lease_until=NULL WHERE id=? AND state='running' AND token_hash=? "
                                "AND (?!='cancelled' OR cancel_requested=1)",
                                (outcome, now, job_id, digest, outcome))
            if result.rowcount != 1:
                return False
            if payload is not None:
                db.execute("INSERT INTO job_results(job_id,payload) VALUES (?,?)", (job_id, payload))
            return True

    def get_result(self, owner: str, job_id: str) -> dict | None:
        self._identity(owner)
        with self._transaction() as (db, _):
            row = db.execute(
                "SELECT r.payload FROM job_results r JOIN jobs j ON j.id=r.job_id "
                "WHERE j.owner=? AND j.id=? AND j.state='succeeded'", (owner, job_id)
            ).fetchone()
            return self._stored_object(row["payload"], MAX_RESULT_BYTES) if row else None

    def cancel(self, owner: str, job_id: str) -> bool:
        self._identity(owner)
        with self._transaction() as (db, now):
            result = db.execute("UPDATE jobs SET cancel_requested=1, updated=?, "
                                "state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END "
                                "WHERE owner=? AND id=? AND state IN ('queued','running')",
                                (now, owner, job_id))
            return result.rowcount == 1

    def prune_terminal(self, retention_seconds: int) -> int:
        """Trusted operator action; never removes active jobs."""
        if type(retention_seconds) is not int or retention_seconds < 3600:
            raise ValueError("Retention must be at least one hour")
        with self._transaction() as (db, now):
            result = db.execute("DELETE FROM jobs WHERE state IN ('succeeded','failed','cancelled') "
                                "AND updated<=?", (now-retention_seconds,))
            return result.rowcount
