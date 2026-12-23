import json
import pytest
from ai_hub.benchmarking import BenchmarkSuite,BenchmarkResult

def test_invalid_metric_does_not_destroy_existing_report(tmp_path):
    path=tmp_path/"report.json"
    path.write_text('{"previous":true}')
    report=BenchmarkSuite("model",1.,[BenchmarkResult("loss",float("nan"),"score")])
    with pytest.raises(ValueError):
        report.save(str(path))
    assert json.loads(path.read_text())=={"previous":True}

def test_valid_report_serializes_and_leaves_no_temporary_files(tmp_path):
    path=tmp_path/"report.json"
    BenchmarkSuite("model",1.,[BenchmarkResult("latency",.1,"ms")]).save(str(path))
    assert json.loads(path.read_text())["results"][0]["value"]==.1
    assert not list(tmp_path.glob(".benchmark-*"))
