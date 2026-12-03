import pytest
from ai_hub.distributed import DistributedConfig

@pytest.mark.parametrize("kwargs",[{"num_workers":0},{"batch_size":0},{"epochs":-1},{"learning_rate":float("nan")},{"resources_per_worker":{"CPU":-1}}])
def test_invalid_distributed_config_rejected(kwargs):
    with pytest.raises(ValueError):
        DistributedConfig(**kwargs)

def test_worker_resource_mapping_is_independent():
    resources={"CPU":2}
    config=DistributedConfig(use_gpu=False,resources_per_worker=resources)
    resources["CPU"]=99
    assert config.resources_per_worker=={"CPU":2}
