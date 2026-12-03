import pytest
import torch
from ai_hub.serving import ModelServer, ServingConfig, PredictionRequest


def test_batch_groups_requests_by_requested_model_version():
    server = ModelServer(ServingConfig(enable_batching=False, enable_gpu=False))
    for version, value in [("a", 1.), ("b", 2.)]:
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(value)
        server.load_model(model, "m", version)
    results = []
    server._process_batch([
        PredictionRequest("one", {"model_name":"m","version":"a","data":[1.]}, 0, results.append),
        PredictionRequest("two", {"model_name":"m","version":"b","data":[1.]}, 0, results.append),
    ])
    assert [(r.model_version, r.predictions) for r in results] == [("a",[1.]),("b",[2.])]


def test_no_batch_worker_times_out_and_queue_is_bounded(monkeypatch):
    monkeypatch.setattr(ModelServer, "_start_batch_processor", lambda self: setattr(self, "running", True))
    server = ModelServer(ServingConfig(max_pending_requests=1, response_timeout_seconds=0.01))
    with pytest.raises(TimeoutError):
        server.predict([1.])
    with pytest.raises(RuntimeError, match="queue is full"):
        server.predict([1.])
    server.shutdown()
    with pytest.raises(RuntimeError, match="stopped"):
        server.predict([1.])
