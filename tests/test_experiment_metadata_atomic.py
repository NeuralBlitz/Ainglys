import pytest
from ai_hub import experiment_tracking as module

def test_failed_metadata_publication_leaves_no_partial_json(tmp_path,monkeypatch):
    tracker=module.ExperimentTracker("test",local_dir=str(tmp_path),use_mlflow=False,use_wandb=False)
    run=tracker.start_run()
    tracker.log_metric("loss",0.5)
    def fail(*args):
        raise OSError("simulated")
    with monkeypatch.context() as patch:
        patch.setattr(module.os,"replace",fail)
        with pytest.raises(OSError):
            tracker.end_run()
    assert not (tmp_path/run.run_id/"run.json").exists()
    assert not list((tmp_path/run.run_id).glob(".run-*"))
    assert tracker.active_run is run
    tracker.end_run()
    assert (tmp_path/run.run_id/"run.json").is_file()
