import pytest
import torch
from ai_hub.automl import HyperparameterOptimizer,OptimizationConfig,HyperparameterSpace

@pytest.mark.parametrize("score",[float("nan"),float("inf"),float("-inf")])
def test_invalid_objective_cannot_be_selected(tmp_path,score):
    opt=HyperparameterOptimizer(OptimizationConfig(strategy="random",max_iterations=2,output_dir=str(tmp_path)))
    opt.define_search_space(lr=HyperparameterSpace("lr","continuous",(.01,.1)))
    with pytest.raises(RuntimeError,match="No finite"):
        opt.optimize(lambda p:torch.nn.Linear(1,1),lambda m,p:score)
    assert not list(tmp_path.glob("*.json"))
