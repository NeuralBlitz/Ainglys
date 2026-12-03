import pytest
from ai_hub.config import Config


@pytest.mark.parametrize('key', ['', '.api', 'api.', 'api..port'])
def test_empty_config_path_rejected(tmp_path, key):
    path = tmp_path / 'settings.json'
    config = Config(str(path))
    with pytest.raises(ValueError):
        config.set(key, 3)
    assert not path.exists()
    assert config.get('api.port') == 8000
