from datetime import datetime
from ai_hub.feature_store import FeatureStore,FeatureMetadata

def test_saved_feature_view_survives_reopen(tmp_path):
    store=FeatureStore(str(tmp_path))
    store.metadata["age"]=FeatureMetadata("age","v1","int64","",datetime.now(),"owner")
    view=store.create_feature_view("demographics",["age"])
    reopened=FeatureStore(str(tmp_path))
    assert reopened.feature_views["demographics"].to_dict()==view.to_dict()
    assert reopened.get_lineage("age")["used_in_views"]==["demographics"]
