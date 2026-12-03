import pytest
import torch
from ai_hub.experiment_tracking import ExperimentTracker


def tracker(tmp_path):
    return ExperimentTracker("research", local_dir=str(tmp_path), use_mlflow=False, use_wandb=False)


def test_successive_runs_have_distinct_durable_records(tmp_path):
    t = tracker(tmp_path)
    first = t.start_run()
    with pytest.raises(RuntimeError):
        t.start_run()
    t.end_run()
    second = t.start_run()
    t.end_run()
    assert first.run_id != second.run_id
    assert (tmp_path / first.run_id / "run.json").is_file()
    assert (tmp_path / second.run_id / "run.json").is_file()


@pytest.mark.parametrize("value", [float("nan"),float("inf"),"invalid",True])
def test_invalid_metric_never_enters_run(tmp_path, value):
    t = tracker(tmp_path)
    t.start_run()
    with pytest.raises(ValueError):
        t.log_metric("loss", value)
    assert t.active_run.metrics == {}


def test_artifact_names_and_active_run_are_validated(tmp_path):
    t = tracker(tmp_path)
    with pytest.raises(RuntimeError):
        t.log_model(torch.nn.Linear(2,2), "model")
    t.start_run()
    with pytest.raises(ValueError):
        t.log_model(torch.nn.Linear(2,2), "../outside")
    with pytest.raises(ValueError):
        ExperimentTracker("../escape", local_dir=str(tmp_path), use_mlflow=False)
