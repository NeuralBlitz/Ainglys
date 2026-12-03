"""Create a private, verified SQLite state backup without overwriting files."""
from __future__ import annotations
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import time


def backup_state(source: Path, destination: Path, *, timeout: float = 30) -> None:
    source = source.resolve(strict=True)
    destination = destination.absolute()
    if not source.is_file() or not destination.parent.is_dir():
        raise ValueError("Source and destination must use existing local directories")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Backup destination already exists")
    if not 0 < timeout <= 300:
        raise ValueError("Invalid backup timeout")
    fd, name = tempfile.mkstemp(prefix=".ainglys-backup-", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    deadline = time.monotonic() + timeout
    try:
        def progress(status, remaining, total):
            if time.monotonic() >= deadline:
                raise TimeoutError("Backup deadline exceeded")
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=2)) as src:
            with closing(sqlite3.connect(temporary)) as dst:
                src.backup(dst, pages=128, progress=progress, sleep=0.05)
                if dst.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise ValueError("Backup integrity check failed")
                if dst.execute("PRAGMA foreign_key_check").fetchone() is not None:
                    raise ValueError("Backup foreign key integrity check failed")
                dst.commit()
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        # Atomically publish without replacing an existing destination.
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    try:
        backup_state(args.source, args.destination)
    except (OSError, ValueError, sqlite3.Error):
        parser.exit(1, "State backup failed; inspect private storage and destination.\n")
    print("Verified SQLite snapshot created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
