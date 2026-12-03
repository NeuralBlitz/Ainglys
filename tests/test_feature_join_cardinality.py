import pandas as pd
import pytest
from ai_hub.feature_store import FeatureStore

def test_legacy_duplicate_entities_do_not_multiply_join_rows(tmp_path,monkeypatch):
    store=FeatureStore(str(tmp_path))
    monkeypatch.setattr(store,"get_feature",lambda name:pd.DataFrame({"entity_id":["a","a"],"value":[1,2]}))
    with pytest.raises(ValueError):
        store.get_online_features(["x"],["a"])
    with pytest.raises(ValueError):
        store.get_offline_features(["x"])

def test_duplicate_or_reserved_feature_names_rejected(tmp_path):
    store=FeatureStore(str(tmp_path))
    for names in (["x","x"],["entity_id"]):
        with pytest.raises(ValueError):
            store.get_online_features(names,["a"])
        with pytest.raises(ValueError):
            store.get_offline_features(names)
