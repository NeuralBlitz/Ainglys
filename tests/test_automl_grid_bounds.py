import pytest
from ai_hub.automl import HyperparameterOptimizer,OptimizationConfig,HyperparameterSpace

@pytest.mark.parametrize("kind,bounds,choices",[
    ("discrete",(0,10**9),None),("discrete",(0.2,1.5),None),
    ("continuous",(2,1),None),("log_uniform",(0,1),None),
    ("categorical",(0,0),[]),("unknown",(0,1),None)])
def test_invalid_search_space_rejected_before_allocation(tmp_path,kind,bounds,choices):
    opt=HyperparameterOptimizer(OptimizationConfig(output_dir=str(tmp_path)))
    with pytest.raises(ValueError):
        opt.define_search_space(x=HyperparameterSpace("x",kind,bounds,choices))
