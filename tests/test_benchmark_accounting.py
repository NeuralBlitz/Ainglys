import platform
import pytest
import torch
from ai_hub.benchmarking import SystemProfiler, LatencyBenchmark, ThroughputBenchmark


def test_python_version_is_not_torch_version():
    assert SystemProfiler().get_system_info()["python_version"] == platform.python_version()


def test_latency_rejects_empty_measurement():
    with pytest.raises(ValueError):
        LatencyBenchmark().benchmark(torch.nn.Linear(2,2), torch.ones(1,2), num_iterations=0)


def test_throughput_rejects_mismatched_batch():
    with pytest.raises(ValueError):
        ThroughputBenchmark().benchmark(torch.nn.Linear(2,2), torch.ones(3,2),
                                        duration_seconds=0.01, batch_size=2)


def test_throughput_counts_actual_samples():
    result = ThroughputBenchmark().benchmark(torch.nn.Linear(2,2), torch.ones(1,2),
                                              duration_seconds=0.02, batch_size=3)
    assert result.metadata["total_inferences"] > 0
    assert result.metadata["total_inferences"] % 3 == 0
    assert result.value == pytest.approx(result.metadata["total_inferences"] / result.metadata["duration_seconds"])
