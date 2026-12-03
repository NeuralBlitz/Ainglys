import sqlite3
import pytest
from scripts.backup_state import backup_state


def test_backup_captures_committed_data_and_is_private(tmp_path):
    source = tmp_path / "state.sqlite3"
    dest = tmp_path / "backup.sqlite3"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE jobs (id TEXT)")
        db.execute("INSERT INTO jobs VALUES ('job-1')")
    backup_state(source, dest)
    with sqlite3.connect(dest) as db:
        assert db.execute("SELECT id FROM jobs").fetchall() == [("job-1",)]
        assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
    with sqlite3.connect(source) as db:
        db.execute("INSERT INTO jobs VALUES ('job-2')")
    with sqlite3.connect(dest) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    if __import__("os").name == "posix":
        assert dest.stat().st_mode & 0o077 == 0


def test_existing_destination_is_not_overwritten(tmp_path):
    source = tmp_path / "state.sqlite3"
    sqlite3.connect(source).close()
    dest = tmp_path / "existing"
    dest.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        backup_state(source, dest)
    assert dest.read_bytes() == b"preserve"


def test_corrupt_source_leaves_no_published_backup(tmp_path):
    source = tmp_path / "bad.sqlite3"
    source.write_bytes(b"not sqlite")
    dest = tmp_path / "backup.sqlite3"
    with pytest.raises(sqlite3.Error):
        backup_state(source, dest)
    assert not dest.exists()
    assert not list(tmp_path.glob(".ainglys-backup-*"))
