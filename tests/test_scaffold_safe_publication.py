import pytest
from ai_hub.template_generator import create_package

@pytest.mark.parametrize("name", ["../outside", "/tmp/escape", "class", "1bad", "a__b"])
def test_invalid_package_names(tmp_path,name):
    with pytest.raises(ValueError):
        create_package(name,output_dir=str(tmp_path))

def test_existing_project_is_never_overwritten(tmp_path):
    target=tmp_path/"sample"
    target.mkdir()
    (target/"README.md").write_text("preserve")
    with pytest.raises(FileExistsError):
        create_package("sample",output_dir=str(tmp_path))
    assert (target/"README.md").read_text()=="preserve"
