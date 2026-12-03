import numpy as np
import pytest
import torch
from ai_hub.interpretability import SaliencyAnalyzer

def test_default_target_is_selected_at_input_not_baseline():
    model=torch.nn.Linear(2,2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.,0.],[0.,3.]]))
        model.bias.copy_(torch.tensor([2.,0.]))
    result=SaliencyAnalyzer(model).compute_integrated_gradients(torch.tensor([[0.,2.]]),n_steps=10)
    assert np.allclose(result,[0.,6.])

def test_invalid_step_count_rejected():
    with pytest.raises(ValueError):
        SaliencyAnalyzer(torch.nn.Linear(2,2)).compute_integrated_gradients(torch.ones(1,2),n_steps=0)
