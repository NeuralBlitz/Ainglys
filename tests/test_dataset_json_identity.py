import pytest
from ai_hub.safe_dataset_codec import decode_dataset

@pytest.mark.parametrize("raw",[b'{"a":1,"a":2}',b'{"a":NaN}',b'{"a":Infinity}',b"["*2000+b"]"*2000])
def test_ambiguous_json_snapshot_rejected(raw):
    with pytest.raises(ValueError):
        decode_dataset(raw,"json")

def test_valid_snapshot_unchanged():
    assert decode_dataset(b'{"data":[1,true,null]}',"json")=={"data":[1,True,None]}
