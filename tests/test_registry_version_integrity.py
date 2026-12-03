import pytest
import torch
from ai_hub.model_registry import ModelRegistry


def test_duplicate_version_cannot_overwrite_model(tmp_path):
    registry = ModelRegistry(str(tmp_path))
    original = registry.register_model(torch.nn.Linear(2,2), "model", version="1.0.0")
    artifact = registry.get_model_path("model", original)
    before = artifact.read_bytes()
    with pytest.raises(ValueError):
        registry.register_model(torch.nn.Linear(2,2), "model", version="1.0.0")
    assert artifact.read_bytes() == before
    assert len(registry.list_versions("model")) == 1
    reopened = ModelRegistry(str(tmp_path))
    with pytest.raises(ValueError):
        reopened.register_model(torch.nn.Linear(2,2), "model", version="1.0.0")


@pytest.mark.parametrize("bad", ["../outside", "/tmp/file", "x/y"])
def test_unsafe_registry_lookup_and_ab_names(tmp_path, bad):
    registry = ModelRegistry(str(tmp_path))
    with pytest.raises(ValueError):
        registry.get_model_card(bad, "v1")
    with pytest.raises(ValueError):
        registry.get_ab_test_config(bad)
    with pytest.raises(ValueError):
        registry.create_ab_test(bad, ("a","v1"), ("b","v1"))


def test_ab_split_range(tmp_path):
    registry = ModelRegistry(str(tmp_path))
    with pytest.raises(ValueError):
        registry.create_ab_test("test", ("a","v1"), ("b","v1"), traffic_split=1.1)
