from ai_hub.monitoring import ModelMonitor

def test_latency_regression_uses_disjoint_windows_and_correct_direction():
    monitor=ModelMonitor(None)
    for value in [1,1,3,3]:
        monitor.log_performance(latency_ms=value)
    report=monitor.check_performance_regression("latency_ms",1)
    assert report.has_drift
    assert report.statistics["baseline_samples"]==report.statistics["recent_samples"]==2

def test_short_history_is_explicitly_untestable():
    monitor=ModelMonitor(None)
    monitor.log_performance(accuracy=.5)
    assert monitor.check_performance_regression().statistics["status"]=="insufficient_data"
