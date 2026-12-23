import pytest
from ai_hub.monitoring import ModelMonitor

@pytest.mark.parametrize("kwargs",[{"accuracy":1.1},{"precision":float("nan")},{"latency_ms":-1},{"throughput":float("inf")},{"custom":float("nan")}])
def test_invalid_performance_metrics_not_recorded(kwargs):
    monitor=ModelMonitor(None)
    with pytest.raises(ValueError):
        monitor.log_performance(**kwargs)
    assert monitor.performance_history==[]

def test_zero_and_boundary_values_are_valid():
    monitor=ModelMonitor(None)
    monitor.log_performance(accuracy=1,latency_ms=0,throughput=0)
    assert len(monitor.performance_history)==1
