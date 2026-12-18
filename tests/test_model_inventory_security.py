"""Regression coverage for model inventory and deletion filesystem boundaries."""
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import ai_hub.api as api_module
from ai_hub.api import app
from ai_hub.request_quota import request_quota, principal_request_quotas


KEY = "model-inventory-test-credential-with-32-characters"


@pytest.fixture
def model_api(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    monkeypatch.setattr(api_module, "MODELS_DIR", model_dir)
    monkeypatch.delenv("AI_HUB_API_KEYS_JSON", raising=False)
    monkeypatch.setenv("AI_HUB_API_KEY", KEY)
    monkeypatch.setenv("AI_HUB_REQUESTS_PER_MINUTE", "600")
    monkeypatch.setenv("AI_HUB_TRAININGS_PER_MINUTE", "60")
    request_quota.reset()
    principal_request_quotas.reset()
    yield model_dir, TestClient(app, headers={"X-API-Key": KEY})
    request_quota.reset()
    principal_request_quotas.reset()


def test_inventory_preserves_valid_metadata(model_api):
    model_dir, client = model_api
    (model_dir / "good.pt").write_bytes(b"sample weights")
    sidecar = {
        "model_name": "good", "input_dim": 3,
        "hidden_dim": 4, "output_dim": 2,
    }
    (model_dir / "good.json").write_text(json.dumps(sidecar), encoding="utf-8")

    response = client.get("/models")
    assert response.status_code == 200
    assert response.json() == {
        "models": [{"name": "good", "path": str(model_dir / "good.pt"),
                    "metadata": sidecar}],
        "count": 1,
    }


@pytest.mark.parametrize("bad_content", [
    "{this is not json}",
    "x" * (64 * 1024 + 1),
    json.dumps({"model_name": "wrong", "input_dim": 3, "hidden_dim": 4, "output_dim": 2}),
])
def test_invalid_or_oversized_sidecars_do_not_crash_listing(model_api, bad_content):
    model_dir, client = model_api
    (model_dir / "safe.pt").write_bytes(b"sample weights")
    (model_dir / "safe.json").write_text(bad_content, encoding="utf-8")

    response = client.get("/models")
    assert response.status_code == 200
    assert response.json() == {
        "models": [{"name": "safe", "path": str(model_dir / "safe.pt")}],
        "count": 1,
    }


def test_inventory_ignores_symlinks_and_invalid_model_names(model_api, tmp_path):
    model_dir, client = model_api
    outside_model = tmp_path / "private.pt"
    outside_model.write_bytes(b"private artifact")
    outside_metadata = tmp_path / "private.json"
    outside_metadata.write_text('{"secret":"outside"}', encoding="utf-8")

    (model_dir / "linked.pt").symlink_to(outside_model)
    (model_dir / "linked.json").symlink_to(outside_metadata)
    (model_dir / "metadata_link.pt").write_bytes(b"sample weights")
    (model_dir / "metadata_link.json").symlink_to(outside_metadata)
    (model_dir / "invalid.name.pt").write_bytes(b"sample weights")

    response = client.get("/models")
    assert response.status_code == 200
    assert response.json() == {"models": [], "count": 0}
    assert outside_model.read_bytes() == b"private artifact"


def test_delete_refuses_symlinked_model_and_metadata(model_api, tmp_path):
    model_dir, client = model_api
    outside_model = tmp_path / "private.pt"
    outside_model.write_bytes(b"private artifact")
    (model_dir / "linked.pt").symlink_to(outside_model)

    response = client.delete("/models/linked")
    assert response.status_code == 422
    assert (model_dir / "linked.pt").is_symlink()
    assert outside_model.read_bytes() == b"private artifact"

    safe = model_dir / "safe.pt"
    safe.write_bytes(b"sample weights")
    outside_metadata = tmp_path / "private.json"
    outside_metadata.write_text('{"secret":"outside"}', encoding="utf-8")
    (model_dir / "safe.json").symlink_to(outside_metadata)

    response = client.delete("/models/safe")
    assert response.status_code == 422
    assert safe.read_bytes() == b"sample weights"
    assert outside_metadata.is_file()


def test_delete_regular_model_and_metadata(model_api):
    model_dir, client = model_api
    model = model_dir / "regular.pt"
    sidecar = model_dir / "regular.json"
    model.write_bytes(b"sample weights")
    sidecar.write_text("{}", encoding="utf-8")

    response = client.delete("/models/regular")
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"
    assert not model.exists()
    assert not sidecar.exists()


@pytest.mark.parametrize("bad", [
    b'{"input_dim":1,"input_dim":2,"hidden_dim":3,"output_dim":2}',
    b'{"input_dim":1,"hidden_dim":3,"output_dim":2,"extra":' + b'['*2000 + b']'*2000 + b'}',
    b'{"input_dim":1,"hidden_dim":3,"output_dim":2,"extra":[]}',
    b'{"input_dim":1,"hidden_dim":3,"output_dim":2,"extra":{}}',
    b'\xff',
])
def test_ambiguous_or_recursive_metadata_never_crashes_inventory(model_api, bad):
    directory, client = model_api
    (directory / "safe.pt").write_bytes(b"dummy")
    (directory / "safe.json").write_bytes(bad)
    response = client.get("/models")
    assert response.status_code == 200
    assert "metadata" not in response.json()["models"][0]
    assert client.post("/load/safe").status_code == 422


@pytest.mark.parametrize("extra", [
    pytest.param([1, "label"], id="nonempty-array"),
    pytest.param({"version": 1}, id="nonempty-object"),
    pytest.param({"versions": [1, 2]}, id="mixed-nesting"),
])
def test_model_metadata_rejects_containers_in_unknown_fields(tmp_path, extra):
    sidecar = tmp_path / "sample.json"
    sidecar.write_text(json.dumps({
        "model_name": "sample",
        "input_dim": 3,
        "hidden_dim": 4,
        "output_dim": 2,
        "version": 1,
        "extra": extra,
    }), encoding="utf-8")

    with pytest.raises(HTTPException) as error:
        api_module._load_model_metadata("sample", sidecar)

    assert error.value.status_code == 422
    assert error.value.detail == "Invalid model metadata"


def test_model_metadata_accepts_and_omits_unknown_scalar_fields(tmp_path):
    sidecar = tmp_path / "sample.json"
    expected = {
        "model_name": "sample",
        "input_dim": 3,
        "hidden_dim": 4,
        "output_dim": 2,
    }
    sidecar.write_text(json.dumps({
        **expected,
        "label": '{"versions": [1, 2]}',
        "version": 1,
        "score": 0.5,
        "archived": False,
        "notes": None,
    }), encoding="utf-8")

    assert api_module._load_model_metadata("sample", sidecar) == expected
