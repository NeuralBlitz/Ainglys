import numpy as np
import pytest
from ai_hub.pipeline import DataAugmentation

def test_label_alignment_is_required():
    with pytest.raises(ValueError):
        DataAugmentation.shuffle(np.arange(3),np.arange(2))
    with pytest.raises(ValueError):
        DataAugmentation.split(np.arange(3),np.arange(2))

@pytest.mark.parametrize("ratio",[0,1,-1,float("nan"),0.01])
def test_empty_or_invalid_split_rejected(ratio):
    with pytest.raises(ValueError):
        DataAugmentation.split(np.arange(3),np.arange(3),ratio)

def test_shuffle_preserves_pairs():
    data=np.arange(20)
    x,y=DataAugmentation.shuffle(data,data*2)
    assert np.array_equal(y,x*2)
