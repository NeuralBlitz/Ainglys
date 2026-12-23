import numpy as np
import torch
from ai_hub.interpretability import SaliencyAnalyzer

def test_batch_saliency_selects_each_samples_class_without_clearing_parameter_gradients():
    model=torch.nn.Linear(2,2,bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.,0.],[0.,3.]]))
    model.weight.grad=torch.ones_like(model.weight)
    result=SaliencyAnalyzer(model).compute_saliency(torch.tensor([[1.,0.],[0.,1.]]))
    assert np.allclose(result,[[2.,0.],[0.,3.]])
    assert torch.equal(model.weight.grad,torch.ones_like(model.weight))
