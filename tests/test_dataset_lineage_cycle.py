import pytest
from ai_hub.dataset_versioning import DatasetRepository,DatasetLineage

def test_cyclic_parent_chain_is_rejected(tmp_path):
    store=DatasetRepository(str(tmp_path))
    a=store.commit([1],"data")
    b=store.commit([2],"data")
    store.versions[a].parent_version=b
    lineage=DatasetLineage(store)
    with pytest.raises(ValueError,match="Cyclic"):
        lineage.get_lineage(a)
    with pytest.raises(ValueError,match="Cyclic"):
        lineage.find_common_ancestor(a,b)
