import sqlite3
import pytest
from scripts.backup_state import backup_state

def test_orphaned_records_block_snapshot_publication(tmp_path):
    source=tmp_path/"source.db"
    dest=tmp_path/"backup.db"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE parent(id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE child(parent_id INTEGER REFERENCES parent(id))")
        db.execute("INSERT INTO child VALUES (1)")
    with pytest.raises(ValueError,match="foreign key"):
        backup_state(source,dest)
    assert not dest.exists()
    assert not list(tmp_path.glob(".ainglys-backup-*"))
