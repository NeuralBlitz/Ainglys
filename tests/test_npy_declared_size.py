from io import BytesIO
import numpy as np
import pytest
from ai_hub.safe_dataset_codec import decode_dataset,encode_dataset

def test_oversized_declared_shape_rejected():
    stream=BytesIO()
    np.lib.format.write_array_header_1_0(stream,{"descr":"<f8","fortran_order":False,"shape":(10**9,)})
    with pytest.raises(ValueError):
        decode_dataset(stream.getvalue(),"npy")

def test_trailing_payload_rejected():
    blob,kind=encode_dataset(np.arange(4))
    with pytest.raises(ValueError):
        decode_dataset(blob+b"x",kind)

def test_valid_fortran_order_round_trip():
    a=np.asfortranarray(np.arange(12).reshape(3,4))
    blob,kind=encode_dataset(a)
    assert np.array_equal(a,decode_dataset(blob,kind))
