import hashlib
import pytest
import torch
from ai_hub.model_registry import ModelRegistry

def test_registered_model_checksum_detects_modified_weights(tmp_path):
    store=ModelRegistry(str(tmp_path))
    record=store.register_model(torch.nn.Linear(2,2),"model")
    assert len(record.checksum)==64
    assert store.load_model("model",record.version_id)
    torch.save(torch.nn.Linear(2,2).state_dict(),store.get_model_path("model",record))
    with pytest.raises(ValueError,match="checksum mismatch"):
        store.load_model("model",record.version_id)

def test_legacy_md5_record_is_readable(tmp_path):
    store=ModelRegistry(str(tmp_path))
    record=store.register_model(torch.nn.Linear(2,2),"model")
    record.checksum=hashlib.md5(store.get_model_path("model",record).read_bytes(),usedforsecurity=False).hexdigest()
    assert store.load_model("model",record.version_id)
