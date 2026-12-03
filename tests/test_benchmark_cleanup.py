import pytest
from ai_hub import benchmarking as module

def test_memory_profiler_cleans_up_on_failure(monkeypatch):
    calls=[]
    monkeypatch.setattr(module.gc,"collect",lambda:calls.append("collect"))
    monkeypatch.setattr(module.torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError):
        with module.SystemProfiler().profile_memory():
            raise RuntimeError("inference failed")
    assert calls==["collect","collect"]
