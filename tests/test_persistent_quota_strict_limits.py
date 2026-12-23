import pytest
from ai_hub.persistent_quota import PersistentRequestQuota

@pytest.mark.parametrize("requests,training,flag",[(1.5,1,True),(True,1,True),(2,True,True),(2,1,"yes")])
def test_invalid_settings_do_not_create_database(tmp_path,requests,training,flag):
    path=tmp_path/"quota.db"
    q=PersistentRequestQuota(str(path),lambda:100.)
    with pytest.raises(ValueError):
        q.check("owner",training=flag,request_limit=requests,training_limit=training)
    assert not path.exists()
    assert q.check("owner",training=True,request_limit=1,training_limit=1) is None
