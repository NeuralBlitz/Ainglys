import numpy as np
import pytest
from ai_hub.pipeline import Normalizer

@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf], [1e308,1e308]])
def test_bad_fit_preserves_statistics(bad):
    normalizer=Normalizer().fit(np.array([1.,2.]))
    old=normalizer.mean.copy()
    with pytest.raises(ValueError):
        normalizer.fit(bad)
    assert normalizer.mean==old

def test_constant_feature_round_trip():
    x=np.array([[1.,3.],[1.,5.]])
    n=Normalizer()
    assert np.allclose(n.inverse_transform(n.fit_transform(x)),x)
