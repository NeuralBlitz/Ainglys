import numpy as np
import pytest
from ai_hub.pipeline import DatasetLoader

def test_object_array_rejected_before_file_creation(tmp_path):
    path=tmp_path/"data.npy"
    with pytest.raises(ValueError):
        DatasetLoader.save_numpy(np.array([{}],dtype=object),str(path))
    assert not path.exists()

def test_archive_is_not_single_array(tmp_path):
    path=tmp_path/"data.npz"
    np.savez(path,x=np.arange(3))
    with pytest.raises(ValueError):
        DatasetLoader.load_numpy(str(path))

def test_numeric_array_roundtrip(tmp_path):
    path=tmp_path/"data.npy"
    data=np.arange(4)
    DatasetLoader.save_numpy(data,str(path))
    assert np.array_equal(DatasetLoader.load_numpy(str(path)),data)
