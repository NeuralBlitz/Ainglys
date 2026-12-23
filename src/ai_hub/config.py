import json
from copy import deepcopy
import tempfile
import os
from pathlib import Path
from typing import Dict, Any

DEFAULT_CONFIG = {
    "api": {"host": "0.0.0.0", "port": 8000, "reload": False},
    "model": {
        "default_input_dim": 128,
        "default_hidden_dim": 256,
        "default_output_dim": 10,
        "default_epochs": 10,
        "models_dir": "models",
    },
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "file": "ai_hub.log",
    },
}


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate configuration field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Configuration numbers must be finite")


def _merge(defaults, overrides):
    result = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


class Config:
    def __init__(self, config_path: str = None):
        self.config_path = config_path or self._get_default_config_path()
        self._config = self._load_config()

    def _get_default_config_path(self) -> str:
        return str(Path.home() / ".ai_hub" / "config.json")

    def _load_config(self) -> Dict[str, Any]:
        if os.path.exists(self.config_path):
            with open(self.config_path, "rb") as f:
                raw = f.read(1024*1024 + 1)
            if len(raw) > 1024*1024:
                raise ValueError("Configuration file too large")
            try:
                loaded = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields,
                                    parse_constant=_reject_constant)
            except (ValueError, RecursionError) as exc:
                raise ValueError("Invalid configuration JSON") from exc
            if not isinstance(loaded, dict):
                raise ValueError("Configuration must be an object")
            return _merge(DEFAULT_CONFIG, loaded)
        return deepcopy(DEFAULT_CONFIG)

    def save(self):
        path = Path(self.config_path)
        payload = json.dumps(self._config, indent=2, allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".config-", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def get(self, key: str, default=None):
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return deepcopy(value)

    def set(self, key: str, value: Any):
        keys = key.split(".")
        original = self._config
        config = deepcopy(original)
        candidate = config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            if not isinstance(config[k], dict):
                raise ValueError("Configuration path crosses a scalar")
            config = config[k]
        config[keys[-1]] = deepcopy(value)
        self._config = candidate
        try:
            self.save()
        except Exception:
            self._config = original
            raise


# Global config instance
config = Config()
