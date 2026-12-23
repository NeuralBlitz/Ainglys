import pytest
from ai_hub.request_quota import RequestQuota,PrincipalRequestQuotas

@pytest.mark.parametrize("limiter",[RequestQuota,PrincipalRequestQuotas])
@pytest.mark.parametrize("requests,training,flag",[(1.5,1,True),(True,1,True),(2,True,True),(2,1,"yes")])
def test_invalid_quota_types_cannot_consume_budget(limiter,requests,training,flag):
    q=limiter(lambda:100.)
    with pytest.raises(ValueError):
        q.check("owner",training=flag,request_limit=requests,training_limit=training)
    assert q.check("owner",training=True,request_limit=1,training_limit=1) is None
    assert q.check("owner",training=True,request_limit=1,training_limit=1)==60
