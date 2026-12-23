import pytest
from scripts.research_inventory import build_inventory

def test_source_root_symlink_not_counted_as_local_evidence(tmp_path):
    outside=tmp_path/"external"
    outside.mkdir()
    (outside/"core.py").write_text("def external(): pass")
    project=tmp_path/"projects"/"local"
    project.mkdir(parents=True)
    try:
        (project/"src").symlink_to(outside,target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    row=build_inventory(tmp_path)["projects"][0]
    assert row["source_files"]==[]
    assert row["implementation_signal"]=="no_source_module"
