import numpy as np
import pandas as pd
import pytest
from ai_hub import safe_dataset_codec as codec

def test_large_array_rejected_before_serializing(monkeypatch):
    monkeypatch.setattr(codec,"MAX_DATASET_BYTES",1024)
    def forbidden(*args,**kwargs):
        raise AssertionError("must not allocate serialized array")
    monkeypatch.setattr(codec.np,"save",forbidden)
    with pytest.raises(ValueError):
        codec.encode_dataset(np.ones(1024))

def test_duplicate_dataframe_columns_rejected():
    with pytest.raises(ValueError):
        codec.encode_dataset(pd.DataFrame([[1,2]],columns=["x","x"]))
