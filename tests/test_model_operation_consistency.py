"""Single-process model publication and error boundary regressions."""
from types import SimpleNamespace
import pytest
import torch
from fastapi import HTTPException
import ai_hub.api as api


def test_predict_uses_one_engine_snapshot(monkeypatch):
    original = SimpleNamespace(is_trained=True, model=SimpleNamespace(
        layers=[SimpleNamespace(in_features=2)]),
        predict=lambda x: torch.tensor([[0.0, 1.0]]))
    monkeypatch.setattr(api, "engine", original)
    real_tensor = torch.tensor
    def swap(data, *args, **kwargs):
        monkeypatch.setattr(api, "engine", None)
        return real_tensor(data, *args, **kwargs)
    monkeypatch.setattr(api.torch, "tensor", swap)
    assert api.predict(api.PredictRequest(data=[[0, 1]]))["predictions"] == [1]


def test_mutations_reject_when_model_update_lock_held():
    assert api._training_lock.acquire(blocking=False)
    try:
        for operation in (lambda: api.save_model(api.SaveRequest()),
                          lambda: api.delete_model("model")):
            with pytest.raises(HTTPException) as exc:
                operation()
            assert exc.value.status_code == 429
    finally:
        api._training_lock.release()


def test_save_rejects_nonregular_existing_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(api, "engine", SimpleNamespace(is_trained=True))
    (tmp_path / "model.pt").mkdir()
    with pytest.raises(HTTPException) as exc:
        api.save_model(api.SaveRequest())
    assert exc.value.status_code == 422
    assert not api._training_lock.locked()
