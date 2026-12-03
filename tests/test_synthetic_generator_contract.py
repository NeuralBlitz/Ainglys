import numpy as np
import pytest
from ai_hub.pipeline import DatasetLoader

def test_synthetic_generator_uses_supported_label_noise_parameter():
    a,y=DatasetLoader.generate_synthetic(40,4,2,0)
    b,z=DatasetLoader.generate_synthetic(40,4,2,0)
    assert a.shape==(40,4) and set(y)=={0,1}
    assert np.array_equal(a,b) and np.array_equal(y,z)

@pytest.mark.parametrize("args",[(0,4,2,.1),(20,1,10,.1),(20,4,2,1.1)])
def test_invalid_generation_parameters(args):
    with pytest.raises(ValueError):
        DatasetLoader.generate_synthetic(*args)
