import pytest
import torch
from ai_hub.ml_engine import MLEngine

@pytest.mark.parametrize("labels",[torch.tensor([[0],[1]]),torch.tensor([0]),torch.tensor([0.,1.]),torch.tensor([0,2])])
def test_invalid_labels_do_not_produce_accuracy(labels):
    with pytest.raises(ValueError):
        MLEngine(2,4,2).evaluate(torch.ones(2,2),labels)

def test_valid_accuracy_bounded():
    result=MLEngine(2,4,2).evaluate(torch.ones(2,2),torch.tensor([0,1]))
    assert 0 <= result["accuracy"] <= 1
