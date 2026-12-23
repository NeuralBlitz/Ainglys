import pytest
from ai_hub.experiment_tracking import ExperimentTracker,ExperimentRun

def test_failed_run_cannot_win_selection(tmp_path):
    tracker=ExperimentTracker("test",use_mlflow=False,local_dir=str(tmp_path))
    tracker.runs=[ExperimentRun("failed","test","now",metrics={"score":[1.]},status="failed"),
                  ExperimentRun("ok","test","now",metrics={"score":[.5]},status="completed")]
    assert tracker.get_best_run("score").run_id=="ok"
    with pytest.raises(ValueError):
        tracker.get_best_run("score","unknown")

def test_comparison_requires_existing_unique_ids(tmp_path):
    tracker=ExperimentTracker("test",use_mlflow=False,local_dir=str(tmp_path))
    tracker.runs=[ExperimentRun("ok","test","now")]
    for ids in (["unknown"],["ok","ok"]):
        with pytest.raises(ValueError):
            tracker.compare_runs(ids)
