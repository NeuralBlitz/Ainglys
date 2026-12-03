import pytest
from ai_hub.supervised import stratified_holdout_indices

@pytest.mark.parametrize("labels", [[True,True,0,0],[-1,-1,0,0],[0.,0.,1.,1.]])
def test_invalid_labels_rejected(labels):
    with pytest.raises(ValueError):
        stratified_holdout_indices(labels,.2,42)

@pytest.mark.parametrize("seed",[True,1.5,-1])
def test_invalid_seed_rejected(seed):
    with pytest.raises(ValueError):
        stratified_holdout_indices([0,0,1,1],.2,seed)
