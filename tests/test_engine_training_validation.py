import pytest
import torch
from ai_hub.ml_engine import MLEngine

@pytest.mark.parametrize("epochs,lr",[(0,.001),(1,float("nan")),(1,0)])
def test_bad_training_parameters_fail(epochs,lr):
    e=MLEngine(2,4,2)
    with pytest.raises(ValueError):
        e.train(torch.ones(2,2),torch.tensor([0,1]),epochs,lr)
    assert not e.is_trained

def test_bad_features_fail_before_training():
    e=MLEngine(2,4,2)
    with pytest.raises(ValueError):
        e.train(torch.tensor([[float("nan"),0.]]),torch.tensor([0]),1)
    assert not e.is_trained
