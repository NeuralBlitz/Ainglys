import pytest
from ai_hub.config import Config

@pytest.mark.parametrize("raw",[b'{"api":{},"api":{}}',b'{"a":NaN}',b"["*2000+b"]"*2000,b"x"*(1024*1024+1)])
def test_invalid_config_rejected(tmp_path,raw):
    path=tmp_path/"config.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        Config(str(path))

def test_returned_settings_do_not_mutate_config(tmp_path):
    config=Config(str(tmp_path/"config.json"))
    result=config.get("api")
    result["port"]=1234
    assert config.get("api.port")==8000
