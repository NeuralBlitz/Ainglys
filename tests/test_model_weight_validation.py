import pytest
import torch
from ai_hub.ml_engine import MLEngine


@pytest.mark.parametrize("defect", ["nan", "shape", "dtype", "missing", "extra"])
def test_invalid_checkpoint_does_not_mutate_model(tmp_path, defect):
    engine = MLEngine(2, 4, 2)
    original = {k:v.detach().clone() for k,v in engine.model.state_dict().items()}
    state = {k:v.detach().clone() for k,v in original.items()}
    name = next(iter(state))
    if defect == "nan":
        state[name].fill_(float("nan"))
    elif defect == "shape":
        state[name] = torch.zeros(1, device=engine.device)
    elif defect == "dtype":
        state[name] = state[name].double()
    elif defect == "missing":
        del state[name]
    else:
        state["unexpected"] = torch.zeros(1)
    path = tmp_path / "bad.pt"
    torch.save(state, path)
    with pytest.raises(ValueError):
        engine.load(str(path))
    assert not engine.is_trained
    assert all(torch.equal(value, original[k]) for k,value in engine.model.state_dict().items())


def test_valid_checkpoint_preserves_weights(tmp_path):
    engine = MLEngine(2, 4, 2)
    path = tmp_path / "valid.pt"
    engine.save(str(path))
    restored = MLEngine(2, 4, 2)
    restored.load(str(path))
    assert restored.is_trained
    assert all(torch.equal(v, engine.model.state_dict()[k]) for k,v in restored.model.state_dict().items())
