import pytest
import torch
from ai_hub import visualization

@pytest.mark.skipif(not visualization.PLOTLY_AVAILABLE, reason="Plotly unavailable")
def test_visualization_does_not_change_model_modes_or_batchnorm():
    model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2),torch.nn.Dropout())
    model.train()
    model[2].eval()
    modes=[m.training for m in model.modules()]
    before=model[1].running_mean.clone()
    assert visualization.ArchitectureVisualizer().visualize_model(model,(2,2)) is not None
    assert [m.training for m in model.modules()]==modes
    assert torch.equal(model[1].running_mean,before)
    assert all(not m._forward_hooks for m in model.modules())
