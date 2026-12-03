from types import SimpleNamespace
import pytest
from ai_hub.paper_generator import ExperimentToPaper

def test_missing_run_is_not_silently_replaced():
    tracker=SimpleNamespace(get_run_history=lambda:[SimpleNamespace(run_id="actual")])
    with pytest.raises(ValueError,match="not found"):
        ExperimentToPaper(tracker).generate_from_experiment("experiment","missing")
