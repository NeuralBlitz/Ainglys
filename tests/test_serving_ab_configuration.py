import pytest
import torch
from ai_hub.serving import ModelServer,ServingConfig

def test_invalid_ab_configuration_never_replaces_existing_routing():
    server=ModelServer(ServingConfig(enable_batching=False,enable_gpu=False))
    for name in ["a","b"]:
        server.load_model(torch.nn.Linear(1,1),"model",name)
    server.setup_ab_test("model","a","b",.5)
    before=server.ab_test_configs["model"].copy()
    for version,split in [("missing",.5),("b",float("nan")),("b",1.1)]:
        with pytest.raises(ValueError):
            server.setup_ab_test("model","a",version,split)
    assert server.ab_test_configs["model"]==before
