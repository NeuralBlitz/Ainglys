from types import SimpleNamespace
import torch
import pytest
from fastapi import HTTPException
import ai_hub.api as api

@pytest.mark.parametrize("bad",[float("nan"),float("inf")])
def test_nonfinite_model_output_is_controlled_error(monkeypatch,bad):
    engine=SimpleNamespace(is_trained=True,model=SimpleNamespace(layers=[SimpleNamespace(in_features=2)]),
                           predict=lambda x:torch.tensor([[bad,0.]]))
    monkeypatch.setattr(api,"engine",engine)
    with pytest.raises(HTTPException) as exc:
        api.predict(api.PredictRequest(data=[[0.,1.]]))
    assert exc.value.status_code==500
    assert exc.value.detail=="Model produced invalid predictions"
