import pytest
from ai_hub.versioning import ModelVersioning

@pytest.mark.parametrize("version", ["../outside","/tmp/other","x/y",""])
def test_version_paths_rejected(tmp_path,version):
    store=ModelVersioning(str(tmp_path/"versions"))
    model=tmp_path/"model.pt"
    model.write_bytes(b"data")
    for fn in (lambda:store.save_version(str(model),version),lambda:store.delete_version(version),lambda:store.load_version(version)):
        with pytest.raises(ValueError):
            fn()

def test_duplicate_cannot_overwrite_and_unknown_delete_is_safe(tmp_path):
    store=ModelVersioning(str(tmp_path/"versions"))
    model=tmp_path/"model.pt"
    model.write_bytes(b"original")
    version=store.save_version(str(model),"v1")
    model.write_bytes(b"changed")
    with pytest.raises(ValueError):
        store.save_version(str(model),version)
    from pathlib import Path
    assert Path(store.load_version(version)).read_bytes()==b"original"
    orphan=store.versions_dir/"orphan"
    orphan.mkdir()
    assert not store.delete_version("orphan")
    assert orphan.exists()
