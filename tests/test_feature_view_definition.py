from datetime import datetime
import pytest
from ai_hub.feature_store import FeatureStore,FeatureMetadata

def test_feature_view_snapshot_and_validation(tmp_path):
    store=FeatureStore(str(tmp_path))
    store.metadata["age"]=FeatureMetadata("age","v1","int64","",datetime.now(),"owner")
    names=["age"]
    view=store.create_feature_view("valid",names)
    names.append("other")
    assert view.features==["age"]
    for name,features in [("bad/path",["age"]),("empty",[]),("duplicate",["age","age"])]:
        with pytest.raises(ValueError):
            store.create_feature_view(name,features)
