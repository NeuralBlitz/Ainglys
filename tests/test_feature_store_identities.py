import pandas as pd
import pytest
from ai_hub.feature_store import FeatureStore


@pytest.mark.parametrize("name", ["../escape","*","a/b"])
def test_unsafe_feature_names_rejected(tmp_path, name):
    store = FeatureStore(str(tmp_path))
    with pytest.raises(ValueError):
        store.register_feature(name, [1], ["id"])
    with pytest.raises(ValueError):
        store.delete_feature(name)
    with pytest.raises(ValueError):
        store.get_feature(name, "v1")


@pytest.mark.parametrize("values,ids", [([1,2],["a"]), ([1,2],["a","a"]), ([1],[None])])
def test_ambiguous_entity_alignment_rejected(tmp_path, values, ids):
    with pytest.raises(ValueError):
        FeatureStore(str(tmp_path)).register_feature("f", values, ids)


def test_delete_all_does_not_remove_prefixed_feature(tmp_path):
    store = FeatureStore(str(tmp_path))
    for name in ("a_v1.parquet","a_b_v1.parquet"):
        (tmp_path / name).write_bytes(b"test")
    store.delete_feature("a")
    assert not (tmp_path / "a_v1.parquet").exists()
    assert (tmp_path / "a_b_v1.parquet").is_file()


def test_series_values_align_positionally(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda frame, path: captured.append(frame.copy()))
    store = FeatureStore(str(tmp_path))
    store.register_feature("feature", pd.Series([1,2], index=[7,8]), pd.Series(["a","b"], index=[3,4]))
    assert captured[0][["entity_id","value"]].values.tolist() == [["a",1],["b",2]]
