from ai_hub.config import Config


def test_config_read_returns_independent_mapping(tmp_path):
    config = Config(str(tmp_path / 'settings.json'))
    config.get('api')['port'] = 9999
    assert config.get('api.port') == 8000
