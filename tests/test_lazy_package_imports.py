import subprocess
import sys


def test_ledger_import_does_not_load_torch_or_create_models(tmp_path):
    result = subprocess.run([sys.executable, "-c",
        "import sys; import ai_hub.job_ledger; "
        "assert 'torch' not in sys.modules; assert 'ai_hub.api' not in sys.modules"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "models").exists()


def test_public_lazy_symbols_preserve_compatibility():
    from ai_hub import MLEngine, create_app
    from ai_hub.ml_engine import MLEngine as Engine
    from ai_hub.api import create_app as factory
    assert MLEngine is Engine
    assert create_app is factory
